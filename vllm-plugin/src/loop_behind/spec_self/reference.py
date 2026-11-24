"""Standalone PyTorch reference for Dory self-speculative decoding.

Supports both ``per_loop`` KV (allowing exact causal parallel verification of
draft chunks) and ``last_loop`` KV (requiring serial token-by-token verification),
with in-place growable rollbackable KV caches, greedy and temperature rejection
sampling, bonus tokens, and EOS handling.
"""
from __future__ import annotations

import math
from typing import Any

import torch


def _justnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _slerp(a: torch.Tensor, b: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
    ya, yb = _justnorm(a).float(), _justnorm(b).float()
    return _justnorm(ya + lr.float() * (yb - ya)).to(a.dtype)


class RollbackableKVCache:
    """In-place doubling KV cache with O(1) rollback via length cropping."""

    def __init__(self) -> None:
        self.layers: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.length: int = 0

    def append(
        self, key: tuple[str, int], k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        old = self.layers.get(key)
        if old is None and self.length:
            raise RuntimeError(f"Missing cache entry for {key}")
        needed = self.length + len(k)
        if old is None or old[0].shape[0] < needed:
            capacity = max(needed, 16 if old is None else 2 * old[0].shape[0])
            new_k = k.new_empty((capacity, *k.shape[1:]))
            new_v = v.new_empty((capacity, *v.shape[1:]))
            if old is not None and self.length:
                new_k[: self.length].copy_(old[0][: self.length])
                new_v[: self.length].copy_(old[1][: self.length])
            old = (new_k, new_v)
            self.layers[key] = old
        old[0][self.length : needed].copy_(k)
        old[1][self.length : needed].copy_(v)
        return old[0][:needed], old[1][:needed]

    def crop(self, length: int) -> None:
        if not 0 <= length <= self.length:
            raise ValueError(f"Invalid rollback length {length} (current={self.length})")
        self.length = length

    def allocated_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size() for pair in self.layers.values() for t in pair
        )

    def used_bytes(self) -> int:
        return sum(
            t[: self.length].numel() * t.element_size()
            for pair in self.layers.values()
            for t in pair
        )


class ReferenceLoopDecoder:
    """Single-request Dory reference decoder supporting per_loop & last_loop KV."""

    def __init__(self, model: Any, loops: int, cache_mode: str = "per_loop") -> None:
        if loops < 1 or cache_mode not in ("per_loop", "last_loop"):
            raise ValueError(f"Invalid decoder config: loops={loops}, cache_mode={cache_mode}")
        self.model = model
        self.loops = loops
        self.cache_mode = cache_mode
        self.cache = RollbackableKVCache()

    def _layer(self, i: int, h: torch.Tensor, stage: str, start: int) -> torch.Tensor:
        m = self.model
        p = m.L[i]
        if p["kind"] == "mlp":
            return _slerp(h, m.mlp(p, h), p["lr"])
        n = len(h)
        q, k, v = (h @ p["qkv"].T).split([m.NH * m.HD, m.NKV * m.HD, m.NKV * m.HD], dim=-1)
        gate = h @ p["g"].T
        cos, sin = m.rope(start + n, m.theta[p["kind"]])
        q = m.apply_rope(q.view(n, m.NH, m.HD), cos[start:], sin[start:])
        k = m.apply_rope(k.view(n, m.NKV, m.HD), cos[start:], sin[start:])
        q, k, v = p["sqk2"] * _justnorm(q), _justnorm(k), v.view(n, m.NKV, m.HD)
        k, v = self.cache.append((stage, i), k, v)
        rep = m.NH // m.NKV
        qh = q.permute(1, 0, 2)
        kh = k.permute(1, 0, 2).repeat_interleave(rep, 0)
        vh = v.permute(1, 0, 2).repeat_interleave(rep, 0)
        scores = (qh @ kh.transpose(1, 2)) / math.sqrt(m.HD)
        qi = torch.arange(start, start + n, device=h.device)[:, None]
        kj = torch.arange(start + n, device=h.device)[None, :]
        mask = kj <= qi
        if p["kind"] == "sliding_attention":
            mask &= kj >= qi - (m.WIN - 1)
        scores.masked_fill_(~mask, float("-inf"))
        out = (torch.softmax(scores, dim=-1) @ vh).permute(1, 0, 2).reshape(n, m.NH * m.HD)
        out = _justnorm(out * torch.sigmoid(gate * p["sgate"])) @ p["o"].T
        return _slerp(h, out, p["lr"])

    @torch.no_grad()
    def advance(self, ids: list[int]) -> torch.Tensor:
        if not ids:
            raise ValueError("Empty token batch")
        if self.cache_mode == "last_loop" and len(ids) != 1:
            raise ValueError(
                "last_loop KV cache requires serial token-by-token verification; "
                "parallel draft blocks alter cross-token recurrent KV semantics"
            )
        m, start = self.model, self.cache.length
        h = m.emb[torch.tensor(ids, dtype=torch.long, device=m.emb.device)]
        for i in range(m.n_in):
            h = self._layer(i, h, "pre", start)
        base, state = h, h
        for loop in range(self.loops):
            h = _justnorm(state + base)
            stage = f"loop{loop}" if self.cache_mode == "per_loop" else "last"
            for i in range(m.n_in, m.n_in + m.n_rec):
                h = self._layer(i, h, stage, start)
            state = _justnorm(h)
        h = state
        for i in range(m.n_in + m.n_rec, len(m.types)):
            h = self._layer(i, h, "out", start)
        self.cache.length += len(ids)
        return (h @ m.lm.T) * m.lscale


def prefill_decoder(decoder: ReferenceLoopDecoder, ids: list[int], chunk_size: int = 128) -> torch.Tensor:
    if decoder.cache_mode == "last_loop":
        logits = None
        for tok in ids:
            logits = decoder.advance([tok])[-1]
        assert logits is not None
        return logits
    logits = None
    for i in range(0, len(ids), chunk_size):
        logits = decoder.advance(ids[i : i + chunk_size])[-1]
    assert logits is not None
    return logits


def _probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.softmax(logits.float() / temperature, dim=-1)


def _sample_from(probs: torch.Tensor, generator: torch.Generator | None) -> int:
    return int(torch.multinomial(probs, 1, generator=generator).item())


def self_speculative_decode(
    model: Any,
    prompt: list[int],
    *,
    max_new_tokens: int,
    draft_loops: int = 1,
    target_loops: int = 4,
    gamma: int = 4,
    cache_mode: str = "per_loop",
    temperature: float = 0.0,
    eos_token_id: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Run exact reference self-speculative decoding (Loop=draft_loops -> Loop=target_loops)."""
    if not prompt or max_new_tokens < 0 or gamma < 1 or temperature < 0:
        raise ValueError("Invalid speculative decoding parameters")
    gen = torch.Generator(device=model.emb.device).manual_seed(seed) if temperature > 0 else None

    draft = ReferenceLoopDecoder(model, loops=draft_loops, cache_mode="per_loop")
    target = ReferenceLoopDecoder(model, loops=target_loops, cache_mode=cache_mode)

    prefill_decoder(draft, prompt)
    target_logits = prefill_decoder(target, prompt)

    generated: list[int] = []
    total_drafted = 0
    total_accepted = 0
    verify_steps = 0

    if max_new_tokens == 0:
        return {
            "generated": generated,
            "drafted": 0,
            "accepted": 0,
            "verify_steps": 0,
            "target_kv_used_bytes": target.cache.used_bytes(),
            "draft_kv_used_bytes": draft.cache.used_bytes(),
        }

    first_tok = (
        int(target_logits.argmax().item())
        if temperature == 0.0
        else _sample_from(_probs(target_logits, temperature), gen)
    )
    generated.append(first_tok)
    if eos_token_id is not None and first_tok == eos_token_id:
        return {
            "generated": generated,
            "drafted": 0,
            "accepted": 0,
            "verify_steps": 0,
            "target_kv_used_bytes": target.cache.used_bytes(),
            "draft_kv_used_bytes": draft.cache.used_bytes(),
        }

    last_committed = first_tok
    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        k_draft = min(gamma, remaining)
        committed_len = target.cache.length
        if draft.cache.length != committed_len:
            draft.cache.crop(committed_len)

        draft_tokens: list[int] = []
        draft_probs_list: list[torch.Tensor] = []
        cur = last_committed
        for _ in range(k_draft):
            d_logits = draft.advance([cur])[-1]
            if temperature == 0.0:
                tok = int(d_logits.argmax().item())
                draft_probs_list.append(d_logits)
            else:
                p_d = _probs(d_logits, temperature)
                tok = _sample_from(p_d, gen)
                draft_probs_list.append(p_d)
            draft_tokens.append(tok)
            cur = tok
        total_drafted += len(draft_tokens)

        verify_input = [last_committed] + draft_tokens
        if cache_mode == "per_loop":
            v_logits = target.advance(verify_input)
        else:
            v_logits = torch.stack([target.advance([t])[-1] for t in verify_input], dim=0)
        verify_steps += 1

        accepted_this_step = 0
        rejected = False
        bonus_or_corr: int | None = None

        for i, d_tok in enumerate(draft_tokens):
            t_logits = v_logits[i]
            if temperature == 0.0:
                t_tok = int(t_logits.argmax().item())
                if t_tok == d_tok:
                    accepted_this_step += 1
                    generated.append(d_tok)
                    if eos_token_id is not None and d_tok == eos_token_id:
                        rejected = True
                        break
                else:
                    bonus_or_corr = t_tok
                    rejected = True
                    break
            else:
                p_t = _probs(t_logits, temperature)
                p_d = draft_probs_list[i]
                ratio = (p_t[d_tok] / p_d[d_tok].clamp_min(1e-12)).clamp_max(1.0)
                u = torch.rand((), generator=gen, device=p_t.device)
                if u < ratio:
                    accepted_this_step += 1
                    generated.append(d_tok)
                    if eos_token_id is not None and d_tok == eos_token_id:
                        rejected = True
                        break
                else:
                    residual = (p_t - p_d).clamp_min(0.0)
                    r_sum = residual.sum()
                    bonus_or_corr = (
                        _sample_from(residual / r_sum, gen)
                        if r_sum > 0
                        else _sample_from(p_t, gen)
                    )
                    rejected = True
                    break

        total_accepted += accepted_this_step

        if not rejected and len(generated) < max_new_tokens:
            b_logits = v_logits[len(draft_tokens)]
            bonus_or_corr = (
                int(b_logits.argmax().item())
                if temperature == 0.0
                else _sample_from(_probs(b_logits, temperature), gen)
            )

        if bonus_or_corr is not None and len(generated) < max_new_tokens:
            generated.append(bonus_or_corr)

        new_committed_len = committed_len + 1 + accepted_this_step
        if not rejected and bonus_or_corr is None:
            target.cache.crop(committed_len + accepted_this_step)
            draft.cache.crop(committed_len + accepted_this_step)
            break

        target.cache.crop(new_committed_len)
        draft.cache.crop(min(draft.cache.length, new_committed_len))
        if draft.cache.length < new_committed_len:
            missing_start = draft.cache.length - committed_len
            draft.advance(verify_input[missing_start : 1 + accepted_this_step])

        last_committed = generated[-1]
        if eos_token_id is not None and last_committed == eos_token_id:
            break

    return {
        "generated": generated,
        "drafted": total_drafted,
        "accepted": total_accepted,
        "acceptance_rate": total_accepted / total_drafted if total_drafted else None,
        "verify_steps": verify_steps,
        "target_kv_used_bytes": target.cache.used_bytes(),
        "draft_kv_used_bytes": draft.cache.used_bytes(),
    }
