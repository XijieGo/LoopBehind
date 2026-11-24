"""Triton fused nGPT kernels and TorchDynamo-opaque Loop-Behind (LB-K) custom ops.

Installed into the isolated vLLM overlay as
``vllm/model_executor/models/dory_lb_ops.py``.
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

EPS = 1e-6


@triton.jit
def _norm_kernel(X, Y, N: tl.constexpr, B: tl.constexpr, EPS_C: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    mask = col < N
    x = tl.load(X + row * N + col, mask, other=0.0).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) + EPS_C)
    tl.store(Y + row * N + col, y, mask)


@triton.jit
def _slerp_kernel(
    A,
    C,
    S,
    Y,
    N: tl.constexpr,
    B: tl.constexpr,
    ALPHA_SCALE: tl.constexpr,
    EPS_C: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    mask = col < N
    av = tl.load(A + row * N + col, mask, other=0.0).to(tl.float32)
    bv = tl.load(C + row * N + col, mask, other=0.0).to(tl.float32)
    scale = tl.load(S + col, mask, other=0.0).to(tl.float32)
    an = (av * tl.rsqrt(tl.sum(av * av, 0) + EPS_C)).to(A.dtype.element_ty).to(tl.float32)
    bn = (bv * tl.rsqrt(tl.sum(bv * bv, 0) + EPS_C)).to(C.dtype.element_ty).to(tl.float32)
    lr = tl.abs(scale * ALPHA_SCALE)
    x = an + lr * (bn - an)
    x = tl.where(mask, x, 0.0)
    out = x * tl.rsqrt(tl.sum(x * x, 0) + EPS_C)
    tl.store(Y + row * N + col, out, mask)


def fused_norm(x: torch.Tensor, eps: float = EPS) -> torch.Tensor | None:
    if not x.is_cuda or not x.is_contiguous():
        return None
    width = x.shape[-1]
    rows = x.numel() // width
    y = torch.empty_like(x)
    _norm_kernel[(rows,)](
        x, y, width, triton.next_power_of_2(width), eps, num_warps=4 if width <= 4096 else 8
    )
    return y


def fused_slerp(
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: torch.Tensor,
    scale: float,
    eps: float = EPS,
) -> torch.Tensor | None:
    if (
        not a.is_cuda
        or not a.is_contiguous()
        or not b.is_contiguous()
        or not alpha.is_contiguous()
        or a.shape != b.shape
        or alpha.numel() != a.shape[-1]
    ):
        return None
    width = a.shape[-1]
    rows = a.numel() // width
    y = torch.empty_like(a)
    _slerp_kernel[(rows,)](
        a,
        b,
        alpha,
        y,
        width,
        triton.next_power_of_2(width),
        scale,
        eps,
        num_warps=4 if width <= 4096 else 8,
    )
    return y


def _fast_norm(x: torch.Tensor) -> torch.Tensor:
    out = fused_norm(x, EPS)
    if out is not None:
        return out
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + EPS)).to(x.dtype)


def register_lb_custom_ops() -> None:
    """Register generalized Loop-Behind (LB-K) opaque custom ops on ``torch.ops.vllm``."""
    import vllm.lb_state as lb_state
    from vllm.utils.torch_utils import direct_register_custom_op

    if not lb_state.enabled:
        return

    if hasattr(torch.ops.vllm, "dory_lb_begin"):
        return

    use_pair_state = lb_state.width >= 3

    def _lb_begin_dense(input_h: torch.Tensor) -> torch.Tensor:
        entry1 = _fast_norm(input_h + input_h)
        if lb_state.entry2 is None:
            return entry1
        n = input_h.shape[0]
        src = lb_state.src_idx[:n]
        pending = lb_state.pending_mask[:n, None]
        saved = lb_state.entry2.index_select(0, src)
        if use_pair_state:
            hidden = input_h.shape[-1]
            saved_next, saved_base = saved.split(hidden, dim=-1)
            entry = torch.where(pending, saved_next, entry1)
            base = torch.where(pending, saved_base, input_h)
            lb_state.step_base[:n].copy_(base)
            return entry
        return torch.where(pending, saved, entry1)

    def _lb_begin_dense_fake(input_h: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(input_h)

    def _lb_finish_dense(h: torch.Tensor, input_h: torch.Tensor) -> torch.Tensor:
        state = _fast_norm(h)
        if lb_state.entry2 is None:
            return state
        n = h.shape[0]
        dst = lb_state.dst_idx[:n]
        if use_pair_state:
            base = lb_state.step_base[:n]
            next_entry = _fast_norm(state + base)
            packed = torch.cat((next_entry, base), dim=-1)
            lb_state.entry2.index_copy_(0, dst, packed)
        else:
            lb_state.entry2.index_copy_(0, dst, _fast_norm(state + input_h))
        return state

    def _lb_finish_dense_fake(h: torch.Tensor, input_h: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(h)

    def _lb_begin_sparse(
        input_h: torch.Tensor,
        new_idx: torch.Tensor,
        ref: torch.Tensor,
    ) -> torch.Tensor:
        n = ref.shape[0]
        hidden = input_h.shape[-1]
        entry1 = _fast_norm(input_h + input_h)
        if lb_state.entry2 is None:
            entry = entry1.new_zeros((n, hidden))
            entry.index_copy_(0, new_idx, entry1)
            if use_pair_state and lb_state.step_base is not None:
                lb_state.step_base[:n].zero_()
                lb_state.step_base[:n].index_copy_(0, new_idx, input_h)
            return entry
        src = lb_state.src_idx[:n]
        saved = lb_state.entry2.index_select(0, src)
        if use_pair_state:
            saved_next, saved_base = saved.split(hidden, dim=-1)
            entry = saved_next.contiguous()
            entry.index_copy_(0, new_idx, entry1)
            base_buf = lb_state.step_base[:n]
            base_buf.copy_(saved_base)
            base_buf.index_copy_(0, new_idx, input_h)
            return entry
        saved.index_copy_(0, new_idx, entry1)
        return saved

    def _lb_begin_sparse_fake(
        input_h: torch.Tensor,
        new_idx: torch.Tensor,
        ref: torch.Tensor,
    ) -> torch.Tensor:
        return input_h.new_empty((ref.shape[0], input_h.shape[1]))

    def _lb_finish_sparse(
        h: torch.Tensor,
        input_h: torch.Tensor,
        new_idx: torch.Tensor,
    ) -> torch.Tensor:
        if lb_state.entry2 is None:
            return _fast_norm(h.index_select(0, new_idx))
        n = h.shape[0]
        dst = lb_state.dst_idx[:n]
        if use_pair_state:
            state = _fast_norm(h)
            base = lb_state.step_base[:n]
            next_entry = _fast_norm(state + base)
            packed = torch.cat((next_entry, base), dim=-1)
            lb_state.entry2.index_copy_(0, dst, packed)
            return state.index_select(0, new_idx)
        state_new = _fast_norm(h.index_select(0, new_idx))
        lb_state.entry2.index_copy_(
            0, dst.index_select(0, new_idx), _fast_norm(state_new + input_h)
        )
        return state_new

    def _lb_finish_sparse_fake(
        h: torch.Tensor,
        input_h: torch.Tensor,
        new_idx: torch.Tensor,
    ) -> torch.Tensor:
        return torch.empty_like(input_h)

    direct_register_custom_op(
        op_name="dory_lb_begin",
        op_func=_lb_begin_dense,
        mutates_args=[],
        fake_impl=_lb_begin_dense_fake,
    )
    direct_register_custom_op(
        op_name="dory_lb_finish",
        op_func=_lb_finish_dense,
        mutates_args=[],
        fake_impl=_lb_finish_dense_fake,
    )
    direct_register_custom_op(
        op_name="dory_lb_begin_sparse",
        op_func=_lb_begin_sparse,
        mutates_args=[],
        fake_impl=_lb_begin_sparse_fake,
    )
    direct_register_custom_op(
        op_name="dory_lb_finish_sparse",
        op_func=_lb_finish_sparse,
        mutates_args=[],
        fake_impl=_lb_finish_sparse_fake,
    )


def env_fused_norms_enabled() -> bool:
    return os.environ.get("LOOP_BEHIND_FUSED_NORMS", "0") == "1"
