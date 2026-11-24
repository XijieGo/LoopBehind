"""Unit tests for logical KV accounting, roofline invariants, and patch resilience."""
from __future__ import annotations

import math
import unittest

from loop_behind.bench.accounting import compute_roofline, estimate_method_kv
from loop_behind.config import DoryModelSpec, MethodSpec


class TestAccounting(unittest.TestCase):
    def test_lb_kv_equals_loop1_last_loop(self) -> None:
        model = DoryModelSpec()
        l1 = estimate_method_kv(
            model,
            MethodSpec(name="l1", kind="loop", loops=1, kv_policy="last_loop"),
            context=8192,
            batch=32,
        )
        for k in (2, 3, 4):
            lb = estimate_method_kv(
                model,
                MethodSpec(name=f"lb{k}", kind="lb", loops=k, kv_policy="last_loop"),
                context=8192,
                batch=32,
            )
            self.assertEqual(lb.total_kv_bytes, l1.total_kv_bytes)
            self.assertLess(lb.lb_state_mib, 512.0)

    def test_per_loop_and_spec_kv_growth(self) -> None:
        model = DoryModelSpec()
        l1 = estimate_method_kv(
            model,
            MethodSpec(name="l1", kind="loop", loops=1, kv_policy="last_loop"),
            context=8192,
            batch=32,
        )
        l4_per = estimate_method_kv(
            model,
            MethodSpec(name="l4p", kind="loop", loops=4, kv_policy="per_loop"),
            context=8192,
            batch=32,
        )
        spec = estimate_method_kv(
            model,
            MethodSpec(name="spec", kind="spec", loops=4, kv_policy="per_loop"),
            context=8192,
            batch=32,
        )
        self.assertGreater(l4_per.total_kv_bytes, 2.5 * l1.total_kv_bytes)
        self.assertEqual(spec.total_kv_bytes, l4_per.total_kv_bytes + l1.total_kv_bytes)

    def test_lb_roofline_matches_loop1_hbm_traffic(self) -> None:
        model = DoryModelSpec()
        m_l1 = MethodSpec(name="l1", kind="loop", loops=1)
        m_l4 = MethodSpec(name="l4", kind="loop", loops=4)
        m_lb4 = MethodSpec(name="lb4", kind="lb", loops=4, lb_sparse="full_attn")
        r_l1 = compute_roofline(model, m_l1, batch=32, mean_context=8192, step_seconds=0.010)
        r_l4 = compute_roofline(model, m_l4, batch=32, mean_context=8192, step_seconds=0.025)
        r_lb4 = compute_roofline(model, m_lb4, batch=32, mean_context=8192, step_seconds=0.010)
        self.assertTrue(
            math.isclose(r_lb4.weight_bytes_read_per_step, r_l1.weight_bytes_read_per_step)
        )
        self.assertTrue(
            math.isclose(r_lb4.kv_bytes_read_per_step, r_l1.kv_bytes_read_per_step)
        )
        self.assertTrue(math.isclose(r_lb4.model_flops_per_step, r_l4.model_flops_per_step))
        self.assertGreater(r_lb4.mfu_pct, 2.0 * r_l1.mfu_pct)

    def test_normal_prefill_shrinks_lb_state_buffer(self) -> None:
        model = DoryModelSpec()
        wf = estimate_method_kv(
            model,
            MethodSpec(name="lb4_wf", kind="lb", loops=4, lb_prefill_mode="wavefront", lb_prefill_chunk=128),
            context=8192,
            batch=64,
        )
        norm = estimate_method_kv(
            model,
            MethodSpec(name="lb4_norm", kind="lb", loops=4, lb_prefill_mode="normal"),
            context=8192,
            batch=64,
        )
        self.assertEqual(wf.total_kv_bytes, norm.total_kv_bytes)
        self.assertLess(norm.lb_state_mib, 64.0)
        self.assertLess(norm.lb_state_mib * 5.0, wf.lb_state_mib)

    def test_method_validation_rejects_unsafe_combinations(self) -> None:
        with self.assertRaises(ValueError):
            MethodSpec(name="bad_lb", kind="lb", loops=4, kv_policy="per_loop").validate()
        with self.assertRaises(ValueError):
            MethodSpec(name="bad_spec", kind="spec", loops=4, kv_policy="last_loop").validate()
        with self.assertRaises(ValueError):
            MethodSpec(name="bad_k", kind="lb", loops=5, kv_policy="last_loop").validate()


if __name__ == "__main__":
    unittest.main()
