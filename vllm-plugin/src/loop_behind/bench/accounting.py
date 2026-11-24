"""Exact logical KV accounting and decode MFU / MBU roofline analytics."""
from __future__ import annotations

from dataclasses import dataclass

from loop_behind.config import DoryModelSpec, HardwareSpec, MethodSpec


@dataclass(frozen=True)
class LogicalKVEstimate:
    """Logical tensor byte counts (excluding vLLM page rounding and allocator pool)."""

    context: int
    batch: int
    total_kv_bytes: int
    target_kv_bytes: int
    draft_kv_bytes: int
    lb_state_bytes: int

    @property
    def total_kv_gib(self) -> float:
        return self.total_kv_bytes / (1024**3)

    @property
    def lb_state_mib(self) -> float:
        return self.lb_state_bytes / (1024**2)


@dataclass(frozen=True)
class RooflineMetrics:
    """Hardware-grounded MFU and MBU derived from measured decode latency."""

    mean_context: float
    step_seconds: float
    tokens_per_step: float
    throughput_tok_s: float
    model_flops_per_step: float
    weight_bytes_read_per_step: float
    kv_bytes_read_per_step: float
    lb_state_bytes_per_step: float
    total_hbm_bytes_per_step: float
    mfu_pct: float
    mbu_pct: float
    arithmetic_intensity: float


def logical_kv_bytes(
    model: DoryModelSpec,
    *,
    loops: int,
    per_loop: bool,
    hybrid_swa: bool,
    context: int,
    batch: int,
) -> int:
    """Compute exact logical K+V bytes for a Dory decoder at (context, batch)."""
    mult = loops if per_loop else 1
    unit = 2 * model.num_key_value_heads * model.head_dim * model.dtype_bytes * batch
    full_layers = model.full_pre + mult * model.full_rec + model.full_coda
    swa_layers = model.swa_pre + mult * model.swa_rec + model.swa_coda
    swa_len = min(context, model.sliding_window) if hybrid_swa else context
    return unit * (full_layers * context + swa_layers * swa_len)


def estimate_method_kv(
    model: DoryModelSpec,
    method: MethodSpec,
    *,
    context: int,
    batch: int,
    max_num_batched_tokens: int = 2048,
) -> LogicalKVEstimate:
    """Estimate logical KV and auxiliary Loop-Behind state bytes for a method."""
    if method.kind == "spec":
        target = logical_kv_bytes(
            model,
            loops=method.loops,
            per_loop=True,
            hybrid_swa=method.hybrid_cache,
            context=context,
            batch=batch,
        )
        draft = logical_kv_bytes(
            model,
            loops=1,
            per_loop=True,
            hybrid_swa=method.hybrid_cache,
            context=context,
            batch=batch,
        )
        return LogicalKVEstimate(
            context=context,
            batch=batch,
            total_kv_bytes=target + draft,
            target_kv_bytes=target,
            draft_kv_bytes=draft,
            lb_state_bytes=0,
        )

    kv = logical_kv_bytes(
        model,
        loops=method.loops,
        per_loop=(method.kv_policy == "per_loop"),
        hybrid_swa=True,
        context=context,
        batch=batch,
    )
    lb_bytes = 0
    if method.kind == "lb":
        eff_chunk = 1 if method.lb_prefill_mode == "normal" else max(1, method.lb_prefill_chunk)
        max_held = (method.loops - 1) * max(1, batch) * eff_chunk
        if eff_chunk <= 1:
            cap = max(max_num_batched_tokens + 256, max_held + max_num_batched_tokens + 256)
        else:
            cap = max(2 * max_num_batched_tokens + 2048, max_held + max_num_batched_tokens + 256)
        width_mult = 1 if method.loops == 2 else 2
        lb_bytes = (2 * cap + 1) * width_mult * model.hidden_size * model.dtype_bytes
    return LogicalKVEstimate(
        context=context,
        batch=batch,
        total_kv_bytes=kv,
        target_kv_bytes=kv,
        draft_kv_bytes=0,
        lb_state_bytes=lb_bytes,
    )


def compute_roofline(
    model: DoryModelSpec,
    method: MethodSpec,
    *,
    batch: int,
    mean_context: float,
    step_seconds: float,
    tokens_per_step: float | None = None,
    hardware: HardwareSpec = HardwareSpec(),
) -> RooflineMetrics:
    """Compute decode MFU, MBU, and arithmetic intensity from measured step latency.

    Conventions:
    - Model FLOPs count useful model work for target loop depth K (LB-K and
      ordinary Loop=K are credited the exact same model FLOPs per output token;
      wasted pending-row prelude/coda compute in dense LB is NOT credited).
    - Weight reads: ordinary Loop=K reads the recurrent block K times; LB-K
      reads the recurrent block once per step regardless of K.
    - KV reads:
      - Ordinary Loop=K executes attention (pre + K*rec + coda) times.
      - LB-K with native causal multi-query FA3 shares one KV read across all K
        wavefront rows in the recurrent block (1*rec KV reads).
      - Spec-self (d draft steps + 1 verify step): reads d passes of L1
        weights/KV plus 1 pass of target Loop=K weights/KV per verify step.
    """
    if step_seconds <= 0:
        raise ValueError("step_seconds must be positive")
    c_full = float(mean_context)
    c_swa = min(c_full, float(model.sliding_window))
    kv_per_tok_layer = 2 * model.num_key_value_heads * model.head_dim * model.dtype_bytes
    q_attn_flops_per_key = 4 * model.num_attention_heads * model.head_dim
    k = method.loops

    if tokens_per_step is None:
        tokens_per_step = float(batch)

    if method.kind == "loop":
        lin_pairs_comp = model.pre_pairs + k * model.rec_pairs + model.coda_pairs
        lin_pairs_read = lin_pairs_comp
        full_comp = model.full_pre + k * model.full_rec + model.full_coda
        swa_comp = model.swa_pre + k * model.swa_rec + model.swa_coda
        full_kv_read, swa_kv_read = full_comp, swa_comp
        model_flops = batch * (
            2 * (lin_pairs_comp * model.pair_params + model.lm_head_params)
            + q_attn_flops_per_key * (full_comp * c_full + swa_comp * c_swa)
        )
        weight_bytes = model.dtype_bytes * (
            lin_pairs_read * model.pair_params + model.lm_head_params
        )
        kv_bytes = batch * kv_per_tok_layer * (full_kv_read * c_full + swa_kv_read * c_swa)
        lb_io_bytes = 0.0
    elif method.kind == "lb":
        # Useful model FLOPs match ordinary Loop=K per output token.
        lin_pairs_comp = model.pre_pairs + k * model.rec_pairs + model.coda_pairs
        full_comp = model.full_pre + k * model.full_rec + model.full_coda
        swa_comp = model.swa_pre + k * model.swa_rec + model.swa_coda
        model_flops = batch * (
            2 * (lin_pairs_comp * model.pair_params + model.lm_head_params)
            + q_attn_flops_per_key * (full_comp * c_full + swa_comp * c_swa)
        )
        # Recurrent weights and KV are each read ONCE per step (same as Loop=1).
        lin_pairs_read = model.pre_pairs + model.rec_pairs + model.coda_pairs
        weight_bytes = model.dtype_bytes * (
            lin_pairs_read * model.pair_params + model.lm_head_params
        )
        full_kv_read = model.full_pre + model.full_rec + model.full_coda
        swa_kv_read = model.swa_pre + model.swa_rec + model.swa_coda
        kv_bytes = batch * kv_per_tok_layer * (full_kv_read * c_full + swa_kv_read * c_swa)
        # Compact ENTRY2 state read (k-1 rows) + write (k-1 rows) per request.
        width_mult = 1 if k == 2 else 2
        lb_io_bytes = float(
            2 * (k - 1) * batch * width_mult * model.hidden_size * model.dtype_bytes
        )
    else:
        # Spec-self: d draft L1 passes + 1 verify Loop=K pass per engine step.
        d = method.num_spec_tokens
        lin_l1 = model.pre_pairs + model.rec_pairs + model.coda_pairs
        lin_lk = model.pre_pairs + k * model.rec_pairs + model.coda_pairs
        full_l1 = model.full_pre + model.full_rec + model.full_coda
        swa_l1 = model.swa_pre + model.swa_rec + model.swa_coda
        full_lk = model.full_pre + k * model.full_rec + model.full_coda
        swa_lk = model.swa_pre + k * model.swa_rec + model.swa_coda
        model_flops = tokens_per_step * (
            2 * (lin_lk * model.pair_params + model.lm_head_params)
            + q_attn_flops_per_key * (full_lk * c_full + swa_lk * c_swa)
        )
        weight_bytes = model.dtype_bytes * (
            d * (lin_l1 * model.pair_params + model.lm_head_params)
            + (lin_lk * model.pair_params + model.lm_head_params)
        )
        kv_bytes = batch * kv_per_tok_layer * (
            (d * full_l1 + full_lk) * c_full + (d * swa_l1 + swa_lk) * c_swa
        )
        lb_io_bytes = 0.0

    total_bytes = float(weight_bytes + kv_bytes + lb_io_bytes)
    throughput = tokens_per_step / step_seconds
    mfu = 100.0 * model_flops / step_seconds / (hardware.peak_bf16_tflops * 1e12)
    mbu = 100.0 * total_bytes / step_seconds / (hardware.peak_hbm_tb_s * 1e12)
    ai = model_flops / total_bytes if total_bytes > 0 else 0.0
    return RooflineMetrics(
        mean_context=c_full,
        step_seconds=step_seconds,
        tokens_per_step=tokens_per_step,
        throughput_tok_s=throughput,
        model_flops_per_step=float(model_flops),
        weight_bytes_read_per_step=float(weight_bytes),
        kv_bytes_read_per_step=float(kv_bytes),
        lb_state_bytes_per_step=lb_io_bytes,
        total_hbm_bytes_per_step=total_bytes,
        mfu_pct=mfu,
        mbu_pct=mbu,
        arithmetic_intensity=ai,
    )
