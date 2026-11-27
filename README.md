# KV Cache Budget

Estimate how many live requests fit in a per-GPU KV-cache budget. Compare tensor parallelism and cache precision, or check whether a mix of short and long conversations fits after rounding each request to whole KV blocks.

Python 3.10 or newer. Runs offline using the standard library.

## Quick start

```sh
python kv_cache_budget.py examples/gqa-32l.json --tp 4 --budget-mib 8192 --uniform-length 8192 --lengths 8192 8193 1024
```

The sample has 32 layers, 32 query heads and 8 KV heads. With TP=4, each rank stores two KV heads in BF16. An 8 GiB KV payload budget per rank holds 32 requests at 8,192 tokens each. In the mixed workload, the 8,193-token request uses an extra block and contributes 15 unused token slots. Pass `--json` for integer counts and byte values.

The model file describes a uniform full-attention model. For common model configs, copy `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads` and `head_dim` into `layers`, `query_heads`, `kv_heads` and `head_dim`. For standard MHA, use the same count for query and KV heads. If the config omits head dimension, check the architecture before using `hidden_size / num_attention_heads`.

## Capacity model

- Bytes per token per rank = `2 × layers × local KV heads × head dimension × bytes per element`. The factor of two accounts for keys and values.
- KV heads shard across TP ranks when the KV head count is divisible by TP. When TP exceeds the KV head count and is divisible by it, each rank receives one KV head and copies the head as needed. See [vLLM head partitioning](https://docs.vllm.ai/en/stable/api/vllm/config/model/#vllm.config.model.ModelConfig.get_num_kv_heads).
- Each request consumes `ceil(resident tokens / block tokens)` blocks. Resident tokens include the prompt and the generation you want to reserve for. The capacity count applies per TP group because each request needs matching block capacity on every rank. See the [PagedAttention paper](https://arxiv.org/abs/2309.06180).

The budget is memory already available for KV payload on each rank after accounting for weights, activations, runtime workspaces and other reservations. The estimate assumes one TP group, uniform full attention and independent sequences. It excludes scale tensors, allocator overhead, prefix sharing, sliding-window layers, pipeline parallelism and MLA. The one-byte `fp8` and `int8` options estimate payload size only.

```sh
python -m unittest discover -s tests -v
```
