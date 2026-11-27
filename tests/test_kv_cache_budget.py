import unittest

from kv_cache_budget import MIB, ModelShape, estimate


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.gqa = ModelShape(layers=32, query_heads=32, kv_heads=8, head_dim=128)

    def plan(self, **overrides):
        options = dict(tp=4, dtype="bf16", block_tokens=16, budget_mib=8,
                       lengths=[17, 16, 1], uniform_length=17)
        return estimate(self.gqa, **(options | overrides))

    def test_rounds_each_request_and_reports_exact_fit(self):
        plan = self.plan(budget_mib=2)
        self.assertEqual(plan["bytes_per_token_per_rank"], 32 * 1024)
        self.assertEqual(plan["capacity_blocks"], 4)
        self.assertEqual(plan["max_uniform_requests"], 2)
        self.assertEqual(plan["workload"]["tail_padding_tokens"], 30)
        self.assertEqual(plan["workload"]["allocated_bytes_per_rank"], 2 * MIB)
        self.assertTrue(plan["workload"]["fits"])
        self.assertFalse(self.plan(budget_mib=1)["workload"]["fits"])

    def test_rank_replication_increases_aggregate_payload(self):
        eight = self.plan(tp=8)
        sixteen = self.plan(tp=16)
        self.assertEqual(eight["bytes_per_token_per_rank"], sixteen["bytes_per_token_per_rank"])
        self.assertEqual(sixteen["bytes_per_token_all_ranks"], 2 * eight["bytes_per_token_all_ranks"])
        self.assertEqual(sixteen["kv_head_copies"], 2)

    def test_precision_and_capacity_remainder(self):
        half = self.plan(dtype="fp8")
        self.assertEqual(half["capacity_blocks"], 2 * self.plan()["capacity_blocks"])
        small = self.plan(tp=1, budget_mib=1)
        self.assertEqual(small["capacity_blocks"], 0)
        self.assertEqual(small["budget_remainder_bytes_per_rank"], MIB)

    def test_rejects_invalid_head_layouts(self):
        with self.assertRaisesRegex(ValueError, "query head count"):
            self.plan(tp=3)
        with self.assertRaisesRegex(ValueError, "divide one another"):
            ModelShape(32, 24, 6, 128).local_kv_heads(4)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            ModelShape(True, 32, 8, 128)


if __name__ == "__main__":
    unittest.main()
