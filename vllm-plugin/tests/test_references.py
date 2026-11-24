"""Unit tests for standalone Loop-Behind and self-speculative PyTorch references."""
from __future__ import annotations

import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from loop_behind.reference.loop_behind_ref import GeneralizedLoopBehindReference
    from loop_behind.spec_self.reference import (
        ReferenceLoopDecoder,
        prefill_decoder,
        self_speculative_decode,
    )


class _TinyDoryModel:
    """Minimal synthetic Dory model for fast CPU unit tests."""

    def __init__(self, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.vocab = 32
        self.D = 16
        self.NH = 4
        self.NKV = 2
        self.HD = 4
        self.FF = 24
        self.WIN = 4
        self.n_in = 2
        self.n_rec = 2
        self.types = [
            "full_attention",
            "mlp",
            "sliding_attention",
            "mlp",
            "full_attention",
            "mlp",
        ]
        self.theta = {"full_attention": 10000.0, "sliding_attention": 10000.0}
        self.emb = torch.randn((self.vocab, self.D), generator=g) * 0.2
        self.lm = torch.randn((self.vocab, self.D), generator=g) * 0.2
        self.lscale = torch.ones(self.vocab)
        self.L = []
        for kind in self.types:
            if kind == "mlp":
                self.L.append(
                    {
                        "kind": "mlp",
                        "gu": torch.randn((2 * self.FF, self.D), generator=g) * 0.2,
                        "down": torch.randn((self.D, self.FF), generator=g) * 0.2,
                        "lr": torch.full((self.D,), 0.25),
                    }
                )
            else:
                qkv_out = (self.NH + 2 * self.NKV) * self.HD
                self.L.append(
                    {
                        "kind": kind,
                        "qkv": torch.randn((qkv_out, self.D), generator=g) * 0.2,
                        "g": torch.randn((self.NH * self.HD, self.D), generator=g) * 0.2,
                        "o": torch.randn((self.D, self.NH * self.HD), generator=g) * 0.2,
                        "sqk2": torch.ones((1, self.NH, self.HD)),
                        "sgate": torch.ones((self.NH * self.HD,)),
                        "lr": torch.full((self.D,), 0.25),
                    }
                )

    def rope(self, length: int, base: float):
        pos = torch.arange(length, dtype=torch.float32)[:, None]
        inv = 1.0 / (base ** (torch.arange(0, self.HD, 2, dtype=torch.float32) / self.HD))
        ang = pos * inv[None, :]
        return torch.cos(ang), torch.sin(ang)

    @staticmethod
    def apply_rope(x, cos, sin):
        x1, x2 = x[..., ::2], x[..., 1::2]
        c, s = cos[:, None, :], sin[:, None, :]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)

    @staticmethod
    def mlp(p: dict, h):
        gu = h @ p["gu"].T
        g, u = gu.chunk(2, dim=-1)
        return (torch.nn.functional.silu(g) * u) @ p["down"].T


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestReferences(unittest.TestCase):
    def test_self_spec_greedy_matches_exact_loop4_baseline(self) -> None:
        for cache_mode in ("per_loop", "last_loop"):
            with self.subTest(cache_mode=cache_mode):
                model = _TinyDoryModel(seed=42)
                prompt = [1, 5, 12, 3, 9, 2]
                max_new = 14

                base = ReferenceLoopDecoder(model, loops=4, cache_mode=cache_mode)
                logits = prefill_decoder(base, prompt)
                expected = [int(logits.argmax().item())]
                for _ in range(max_new - 1):
                    logits = base.advance([expected[-1]])[-1]
                    expected.append(int(logits.argmax().item()))

                res = self_speculative_decode(
                    model,
                    prompt,
                    max_new_tokens=max_new,
                    draft_loops=1,
                    target_loops=4,
                    gamma=4,
                    cache_mode=cache_mode,
                    temperature=0.0,
                )
                self.assertEqual(res["generated"], expected)
                self.assertGreater(res["drafted"], 0)

    def test_last_loop_rejects_parallel_block_advance(self) -> None:
        model = _TinyDoryModel(seed=7)
        dec = ReferenceLoopDecoder(model, loops=4, cache_mode="last_loop")
        with self.assertRaises(ValueError):
            dec.advance([1, 2, 3])

    def test_generalized_loop_behind_reference_runs_and_is_causal(self) -> None:
        for width in (2, 3, 4):
            with self.subTest(width=width):
                model = _TinyDoryModel(seed=13)
                ref = GeneralizedLoopBehindReference(model, width=width)
                seq_a = [1, 4, 7, 2, 9, 11, 3, 8]
                seq_b = seq_a[:5] + [19, 20, 21]
                logits_a = ref.run_sequence(seq_a)
                logits_b = ref.run_sequence(seq_b)
                self.assertEqual(tuple(logits_a.shape), (len(seq_a), model.vocab))
                self.assertTrue(bool(torch.isfinite(logits_a).all()))
                self.assertTrue(bool(torch.allclose(logits_a[:5], logits_b[:5], atol=1e-6)))

    def test_normal_prefill_then_lb_decode_matches_exact_loopk_prompt_and_is_causal(self) -> None:
        for width in (2, 3, 4):
            with self.subTest(width=width):
                model = _TinyDoryModel(seed=29 + width)
                ref = GeneralizedLoopBehindReference(model, width=width)
                prompt = [1, 4, 7, 2]
                gen_a = [9, 11, 3, 8, 5]
                gen_b = [9, 11, 19, 20, 21]
                logits_a = ref.run_normal_prefill_then_lb_decode(prompt, gen_a)
                logits_b = ref.run_normal_prefill_then_lb_decode(prompt, gen_b)
                self.assertEqual(tuple(logits_a.shape), (len(prompt) + len(gen_a), model.vocab))
                self.assertTrue(bool(torch.isfinite(logits_a).all()))
                # Causal across prompt + shared decode prefix (4 + 2 = 6 positions).
                self.assertTrue(bool(torch.allclose(logits_a[:6], logits_b[:6], atol=1e-6)))
                # First token prompt logit matches standard Loop=K parallel prefill exactly.
                # Verify single-token prompt matches ReferenceLoopDecoder(loops=width, last_loop).
                single_dec = ReferenceLoopDecoder(model, loops=width, cache_mode="last_loop")
                exp_first = single_dec.advance([prompt[0]])[0]
                got_first = ref.run_normal_prefill_then_lb_decode([prompt[0]], [gen_a[0]])[0]
                self.assertTrue(bool(torch.allclose(got_first, exp_first, atol=1e-5)))


if __name__ == "__main__":
    unittest.main()
