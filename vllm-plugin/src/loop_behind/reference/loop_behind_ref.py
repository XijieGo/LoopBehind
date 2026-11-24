"""Generalized FP32 reference implementation for Loop-Behind LB-K (K >= 2)."""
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


class GeneralizedLoopBehindReference:
    """Exact token-by-token Loop-Behind LB-K oracle over a ``DoryCPU`` model."""

    def __init__(self, model: Any, width: int) -> None:
        if width < 2:
            raise ValueError(f"Loop-Behind width must be >= 2, got {width}")
        self.model = model
        self.width = width

    def _run_layer(
        self,
        layer_idx: int,
        h: torch.Tensor,
        positions: list[int],
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
        write_mask: list[bool],
    ) -> torch.Tensor:
        m = self.model
        p = m.L[layer_idx]
        if p["kind"] == "mlp":
            return _slerp(h, m.mlp(p, h), p["lr"])

        n = len(positions)
        max_pos = max(positions) + 1
        q, k, v = (h @ p["qkv"].T).split([m.NH * m.HD, m.NKV * m.HD, m.NKV * m.HD], dim=-1)
        gate = h @ p["g"].T
        cos, sin = m.rope(max_pos, m.theta[p["kind"]])
        pos_t = torch.tensor(positions, dtype=torch.long, device=h.device)
        q = m.apply_rope(q.view(n, m.NH, m.HD), cos[pos_t], sin[pos_t])
        k = m.apply_rope(k.view(n, m.NKV, m.HD), cos[pos_t], sin[pos_t])
        q = p["sqk2"] * _justnorm(q)
        k = _justnorm(k)
        v = v.view(n, m.NKV, m.HD)

        k_buf, v_buf = kv_cache[layer_idx]
        for row_i, (pos, do_write) in enumerate(zip(positions, write_mask)):
            if do_write:
                k_buf[pos] = k[row_i]
                v_buf[pos] = v[row_i]

        rep = m.NH // m.NKV
        outs = []
        for row_i, pos in enumerate(positions):
            lo = 0 if p["kind"] != "sliding_attention" else max(0, pos - (m.WIN - 1))
            kh = k_buf[lo : pos + 1].permute(1, 0, 2).repeat_interleave(rep, 0)
            vh = v_buf[lo : pos + 1].permute(1, 0, 2).repeat_interleave(rep, 0)
            qh = q[row_i].unsqueeze(1)
            scores = (qh @ kh.transpose(1, 2)) / math.sqrt(m.HD)
            attn_out = (torch.softmax(scores, dim=-1) @ vh).reshape(m.NH * m.HD)
            outs.append(attn_out)

        out = torch.stack(outs, dim=0)
        out = _justnorm(out * torch.sigmoid(gate * p["sgate"])) @ p["o"].T
        return _slerp(h, out, p["lr"])

    @torch.no_grad()
    def run_sequence(self, token_ids: list[int]) -> torch.Tensor:
        m = self.model
        t_len = len(token_ids)
        device = m.emb.device
        dtype = m.emb.dtype
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for i, p in enumerate(m.L):
            if p["kind"] != "mlp":
                kv_cache[i] = (
                    torch.zeros((t_len, m.NKV, m.HD), dtype=dtype, device=device),
                    torch.zeros((t_len, m.NKV, m.HD), dtype=dtype, device=device),
                )

        saved_entry: dict[int, torch.Tensor] = {}
        saved_base: dict[int, torch.Tensor] = {}
        all_logits: list[torch.Tensor] = []

        for t in range(t_len):
            start_pos = max(0, t - (self.width - 1))
            wf_positions = list(range(start_pos, t + 1))

            h_new = m.emb[torch.tensor([token_ids[t]], dtype=torch.long, device=device)]
            for i in range(m.n_in):
                h_new = self._run_layer(i, h_new, [t], kv_cache, [True])
            input_h_new = h_new[0]

            entries = []
            bases = []
            for pos in wf_positions:
                if pos < t:
                    entries.append(saved_entry[pos])
                    bases.append(saved_base[pos])
                else:
                    entries.append(_justnorm(input_h_new + input_h_new))
                    bases.append(input_h_new)
            h_rec = torch.stack(entries, dim=0)

            write_all = [True] * len(wf_positions)
            for i in range(m.n_in, m.n_in + m.n_rec):
                h_rec = self._run_layer(i, h_rec, wf_positions, kv_cache, write_all)
            state_rec = _justnorm(h_rec)

            for row_i, pos in enumerate(wf_positions):
                age = t - pos + 1
                if age < self.width:
                    saved_entry[pos] = _justnorm(state_rec[row_i] + bases[row_i])
                    saved_base[pos] = bases[row_i]
                else:
                    saved_entry.pop(pos, None)
                    saved_base.pop(pos, None)

            h_out = state_rec[-1:].contiguous()
            for i in range(m.n_in + m.n_rec, len(m.types)):
                h_out = self._run_layer(i, h_out, [t], kv_cache, [True])
            logits_t = (h_out @ m.lm.T) * m.lscale
            all_logits.append(logits_t[0])

        return torch.stack(all_logits, dim=0)

    @torch.no_grad()
    def run_normal_prefill_then_lb_decode(
        self, prompt_ids: list[int], decode_ids: list[int]
    ) -> torch.Tensor:
        """Exact FP32 reference for normal Loop=K prefill followed by LB-K decode.

        Prefills ``prompt_ids`` in a single standard Loop=K (``last_loop``) block
        (matching vLLM's normal prefill), then runs ``decode_ids`` step-by-step
        through the Loop-Behind LB-K wavefront starting with zero pending tokens.
        Returns logits of shape ``[len(prompt_ids) + len(decode_ids), vocab]``.
        """
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        m = self.model
        p_len = len(prompt_ids)
        t_len = p_len + len(decode_ids)
        device = m.emb.device
        dtype = m.emb.dtype

        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for i, p in enumerate(m.L):
            if p["kind"] != "mlp":
                kv_cache[i] = (
                    torch.zeros((t_len, m.NKV, m.HD), dtype=dtype, device=device),
                    torch.zeros((t_len, m.NKV, m.HD), dtype=dtype, device=device),
                )

        # 1. Normal Loop=K (last_loop) prefill over the prompt.
        prompt_pos = list(range(p_len))
        write_prompt = [True] * p_len
        h = m.emb[torch.tensor(prompt_ids, dtype=torch.long, device=device)]
        for i in range(m.n_in):
            h = self._run_layer(i, h, prompt_pos, kv_cache, write_prompt)
        base_p, state_p = h, h
        for _ in range(self.width):
            h = _justnorm(state_p + base_p)
            for i in range(m.n_in, m.n_in + m.n_rec):
                h = self._run_layer(i, h, prompt_pos, kv_cache, write_prompt)
            state_p = _justnorm(h)
        h = state_p
        for i in range(m.n_in + m.n_rec, len(m.types)):
            h = self._run_layer(i, h, prompt_pos, kv_cache, write_prompt)
        all_logits: list[torch.Tensor] = list(((h @ m.lm.T) * m.lscale).unbind(0))

        # 2. Loop-Behind (LB-K) wavefront decode for decode_ids (positions p_len..t_len-1).
        saved_entry: dict[int, torch.Tensor] = {}
        saved_base: dict[int, torch.Tensor] = {}
        for step_idx, tok in enumerate(decode_ids):
            t = p_len + step_idx
            start_pos = max(p_len, t - (self.width - 1))
            wf_positions = list(range(start_pos, t + 1))

            h_new = m.emb[torch.tensor([tok], dtype=torch.long, device=device)]
            for i in range(m.n_in):
                h_new = self._run_layer(i, h_new, [t], kv_cache, [True])
            input_h_new = h_new[0]

            entries = []
            bases = []
            for pos in wf_positions:
                if pos < t:
                    entries.append(saved_entry[pos])
                    bases.append(saved_base[pos])
                else:
                    entries.append(_justnorm(input_h_new + input_h_new))
                    bases.append(input_h_new)
            h_rec = torch.stack(entries, dim=0)

            write_all = [True] * len(wf_positions)
            for i in range(m.n_in, m.n_in + m.n_rec):
                h_rec = self._run_layer(i, h_rec, wf_positions, kv_cache, write_all)
            state_rec = _justnorm(h_rec)

            for row_i, pos in enumerate(wf_positions):
                age = t - pos + 1
                if age < self.width:
                    saved_entry[pos] = _justnorm(state_rec[row_i] + bases[row_i])
                    saved_base[pos] = bases[row_i]
                else:
                    saved_entry.pop(pos, None)
                    saved_base.pop(pos, None)

            h_out = state_rec[-1:].contiguous()
            for i in range(m.n_in + m.n_rec, len(m.types)):
                h_out = self._run_layer(i, h_out, [t], kv_cache, [True])
            all_logits.append(((h_out @ m.lm.T) * m.lscale)[0])

        return torch.stack(all_logits, dim=0)
