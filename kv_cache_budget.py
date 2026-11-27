"""Estimate paged KV-cache capacity for a uniform full-attention model."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


MIB = 1024**2
BYTES_PER_ELEMENT = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1}


@dataclass(frozen=True)
class ModelShape:
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int

    def __post_init__(self):
        for field, value in vars(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.query_heads % self.kv_heads:
            raise ValueError("kv_heads must divide query_heads")

    def local_kv_heads(self, tp):
        if self.query_heads % tp:
            raise ValueError("TP size must divide the query head count")
        if max(self.kv_heads, tp) % min(self.kv_heads, tp):
            raise ValueError("KV heads and TP size must divide one another")
        return max(1, self.kv_heads // tp)


def blocks_for(length, block_tokens):
    return (length + block_tokens - 1) // block_tokens


def estimate(shape, *, tp, dtype, block_tokens, budget_mib, lengths, uniform_length):
    local_heads = shape.local_kv_heads(tp)
    bytes_per_token = 2 * shape.layers * local_heads * shape.head_dim * BYTES_PER_ELEMENT[dtype]
    bytes_per_block = block_tokens * bytes_per_token
    budget_bytes = budget_mib * MIB
    capacity_blocks, unused_bytes = divmod(budget_bytes, bytes_per_block)
    requests = [
        {"tokens": length, "blocks": blocks_for(length, block_tokens)}
        for length in lengths
    ]
    demand_blocks = sum(request["blocks"] for request in requests)
    demand_tokens = sum(lengths)
    uniform_blocks = blocks_for(uniform_length, block_tokens)

    return {
        "tensor_parallel_size": tp,
        "kv_dtype": dtype,
        "block_tokens": block_tokens,
        "kv_heads_per_rank": local_heads,
        "kv_head_copies": local_heads * tp // shape.kv_heads,
        "bytes_per_token_per_rank": bytes_per_token,
        "bytes_per_token_all_ranks": bytes_per_token * tp,
        "bytes_per_block_per_rank": bytes_per_block,
        "budget_bytes_per_rank": budget_bytes,
        "budget_remainder_bytes_per_rank": unused_bytes,
        "capacity_blocks": capacity_blocks,
        "capacity_token_slots": capacity_blocks * block_tokens,
        "uniform_request_tokens": uniform_length,
        "uniform_request_blocks": uniform_blocks,
        "max_uniform_requests": capacity_blocks // uniform_blocks,
        "workload": {
            "requests": requests,
            "tokens": demand_tokens,
            "blocks": demand_blocks,
            "tail_padding_tokens": demand_blocks * block_tokens - demand_tokens,
            "allocated_bytes_per_rank": demand_blocks * bytes_per_block,
            "remaining_blocks": capacity_blocks - demand_blocks,
            "fits": demand_blocks <= capacity_blocks,
        },
    }


def print_report(report):
    workload = report["workload"]
    print(f"TP {report['tensor_parallel_size']} | {report['kv_dtype']} | "
          f"{report['kv_heads_per_rank']} KV heads/rank | {report['kv_head_copies']} copies/head")
    print(f"KV payload  {report['bytes_per_token_per_rank']:,} B/token/rank, "
          f"{report['bytes_per_token_all_ranks']:,} B/token across ranks")
    print(f"Capacity    {report['capacity_blocks']:,} blocks / "
          f"{report['capacity_token_slots']:,} slots per rank")
    print(f"Uniform     {report['max_uniform_requests']:,} concurrent requests at "
          f"{report['uniform_request_tokens']:,} tokens each "
          f"({report['uniform_request_blocks']:,} blocks/request)")
    if workload["requests"]:
        fits = "fits" if workload["fits"] else "over budget"
        print(f"Workload    {len(workload['requests']):,} requests, {workload['blocks']:,} blocks, "
              f"{workload['tail_padding_tokens']:,} padding slots | {fits}")
        print(f"            {workload['allocated_bytes_per_rank'] / MIB:,.2f} MiB/rank, "
              f"{workload['remaining_blocks']:+,} blocks remaining")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="JSON file with the model's attention shape")
    parser.add_argument("--tp", type=positive_int, default=1, help="tensor-parallel rank count")
    parser.add_argument("--dtype", choices=BYTES_PER_ELEMENT, default="bf16")
    parser.add_argument("--block-tokens", type=positive_int, default=16)
    parser.add_argument("--budget-mib", type=positive_int, required=True,
                        help="MiB per rank available for KV payload")
    parser.add_argument("--uniform-length", type=positive_int, required=True,
                        help="tokens per request for the capacity estimate")
    parser.add_argument("--lengths", type=positive_int, nargs="+", default=[],
                        help="optional mixed workload, one resident token count per request")
    parser.add_argument("--json", action="store_true", help="output integer counts and bytes as JSON")
    args = parser.parse_args(argv)
    try:
        shape = ModelShape(**json.loads(args.model.read_text(encoding="utf-8-sig")))
        report = estimate(shape, tp=args.tp, dtype=args.dtype, block_tokens=args.block_tokens,
                          budget_mib=args.budget_mib, lengths=args.lengths,
                          uniform_length=args.uniform_length)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
