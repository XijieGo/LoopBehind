"""Unified process-local runtime state for Generalized Loop-Behind (LB-K).

Installed into the isolated vLLM overlay as ``vllm/lb_state.py``.
Supports loop widths K in {2, 3, 4} via ``LOOP_BEHIND_MODE``:
  - ``""`` / unset: disabled
  - ``"lb2"``: LB-2 (K=2)
  - ``"lb3"``: LB-3 (K=3)
  - ``"lb4"``: LB-4 (K=4)

Prefill modes via ``LOOP_BEHIND_PREFILL_MODE``:
  - ``"normal"`` (default): standard Loop=K prefill (full token budget, exact
    Loop=K prompt KV & first-token logits, ~10x smaller state buffer), switching
    automatically to Loop-Behind (LB-K) wavefront execution during decode.
  - ``"wavefront"``: chunked or token-by-token Loop-Behind wavefront prefill.

Sparse prelude/coda modes via ``LOOP_BEHIND_SPARSE_MODE``:
  - ``"none"``: all K*B rows traverse prelude/coda (pending KV writes masked to -1)
  - ``"rows"``: only new rows run prelude/coda projections & MLP; zero-padded attn
  - ``"full_attn"``: only new rows run prelude/coda projections, MLP, AND FlashAttention
    via dedicated q_len=1 prelude/coda attention metadata (zero padding, zero wasted attn)
"""
from __future__ import annotations

import os
from typing import Any

_MODE_TO_WIDTH: dict[str, int] = {
    "lb2": 2,
    "lb3": 3,
    "lb4": 4,
    # Legacy aliases
    "lite": 2,
    "lite2": 2,
    "lite3": 3,
    "lite4": 4,
}

mode: str = (
    os.environ.get("LOOP_BEHIND_MODE") or os.environ.get("DORY_LB_MODE") or ""
).strip().lower()
width: int = _MODE_TO_WIDTH.get(mode, 0)
enabled: bool = width >= 2

# Compact double-buffered ENTRY2 pool is always enabled for unified LB-K.
compact: bool = os.environ.get("LOOP_BEHIND_COMPACT", "1" if enabled else "0") == "1"

# Prefill execution mode: "normal" (standard Loop=K prefill, LB-K decode) or "wavefront".
_raw_prefill_mode = os.environ.get(
    "LOOP_BEHIND_PREFILL_MODE", "normal" if enabled else "wavefront"
).strip().lower()
if _raw_prefill_mode not in ("normal", "wavefront"):
    raise ValueError(
        f"Invalid LOOP_BEHIND_PREFILL_MODE={_raw_prefill_mode!r}; expected 'normal' or 'wavefront'"
    )
prefill_mode: str = _raw_prefill_mode if enabled else "wavefront"
normal_prefill: bool = enabled and prefill_mode == "normal"

# Sparse prelude/coda mode.
_raw_sparse = os.environ.get(
    "LOOP_BEHIND_SPARSE_MODE", "full_attn" if enabled else "none"
).strip().lower()
if _raw_sparse not in ("none", "rows", "full_attn"):
    raise ValueError(f"Invalid LOOP_BEHIND_SPARSE_MODE={_raw_sparse!r}")
sparse_mode: str = _raw_sparse if enabled else "none"
sparse: bool = sparse_mode in ("rows", "full_attn")
sparse_full_attn: bool = sparse_mode == "full_attn"

# Max newly admitted prompt tokens per request per step during wavefront prefill.
prefill_chunk: int = int(os.environ.get("LOOP_BEHIND_PREFILL_CHUNK", "128" if enabled else "1"))
if enabled and prefill_chunk < 1:
    raise ValueError(f"LOOP_BEHIND_PREFILL_CHUNK must be >= 1, got {prefill_chunk}")

allow_async: bool = os.environ.get("LOOP_BEHIND_ALLOW_ASYNC", "0") == "1"
fixed_maxseq: bool = os.environ.get("LOOP_BEHIND_FIXED_MAXSEQ", "1" if enabled else "0") == "1"

# Per-step runtime switches (updated by GPUModelRunner / DoryBackbone outside Dynamo).
step_active: bool = enabled       # False during normal-loop prefill steps; True on LB decode & dummy runs
in_normal_prefill: bool = False   # True only inside eager DoryBackbone.forward_normal_loop

# Persistent GPU tensors populated by GPUModelRunner during init and input prep.
pending_mask: Any = None        # bool[max_num_tokens]
entry2: Any = None              # dtype[2 * cap + 1, hidden * (1 if width==2 else 2)]
step_base: Any = None           # dtype[max_num_tokens, hidden] scratch for K >= 3
src_idx: Any = None             # int64[max_num_tokens] compact read indices
dst_idx: Any = None             # int64[max_num_tokens] compact write indices
new_idx: Any = None             # int64[max_num_tokens] indices of new rows (non-uniform)
new_stride_idx: Any = None      # int64[max_num_tokens] [K-1, 2K-1, 3K-1, ...] (uniform decode)
zero_idx: Any = None            # int64[1] = [0] (dummy fallback when n < K)
num_new: int | None = None      # count of new rows in current non-uniform step
slot_layer_name: str | None = None


class CompactLoopBehindBookkeeper:
    """Double-buffered fixed-size state bookkeeper for generalized LB-K (K >= 2).

    Maintains a two-bank buffer ``entry2[2 * cap + 1]`` where row ``sink = 2 * cap``
    is a harmless discard slot. Works identically for any K >= 2 and any prefill
    chunk size >= 1.
    """

    def __init__(
        self,
        max_num_tokens: int,
        width_k: int,
        max_num_reqs: int = 1,
        prefill_chunk_k: int = 1,
    ) -> None:
        if max_num_tokens < 1 or width_k < 2:
            raise ValueError(f"Invalid bookkeeper args: M={max_num_tokens}, K={width_k}")
        self.width = width_k
        max_held = (width_k - 1) * max(1, max_num_reqs) * max(1, prefill_chunk_k)
        if prefill_chunk_k <= 1:
            # Decode-only (or strict token-by-token) LB holds at most (K-1)*B rows.
            self.cap = max(max_num_tokens + 256, max_held + max_num_tokens + 256)
        else:
            self.cap = max(2 * max_num_tokens + 2048, max_held + max_num_tokens + 256)
        self.sink = 2 * self.cap
        self.loc: dict[str, tuple[int, int, int]] = {}  # rid -> (bank, offset, count)
        self.parity = 0
        self.prev_total = max_num_tokens

    def step(
        self,
        *,
        req_ids: list[str],
        stages_by_req: dict[str, tuple[int, ...]],
        num_sched: Any,
        cu_num_tokens: Any,
        req_indices: Any,
        query_pos: Any,
        finished_req_ids: set[str] | list[str],
        src_out: Any,
        dst_out: Any,
    ) -> tuple[int, list[tuple[int, int, int]]]:
        """Compute per-row read/write indices and carry slices for one step."""
        import numpy as np

        cap, sink = self.cap, self.sink
        for rid in finished_req_ids:
            self.loc.pop(rid, None)

        w = self.parity
        r = 1 - w
        num_reqs = len(req_ids)
        total = int(cu_num_tokens[num_reqs - 1]) if num_reqs > 0 else 0
        starts = cu_num_tokens[:num_reqs] - num_sched[:num_reqs]

        pending = np.empty(num_reqs, dtype=np.int64)
        final_stage = np.empty(num_reqs, dtype=np.int64)
        prev_off = np.zeros(num_reqs, dtype=np.int64)

        for i, rid in enumerate(req_ids):
            st = stages_by_req[rid]
            if len(st) != self.width - 1:
                raise RuntimeError(f"LB-{self.width} stage tuple mismatch for {rid}: {st}")
            p = int(sum(st))
            pending[i] = p
            final_stage[i] = int(st[0])
            if p > 0:
                got = self.loc.get(rid)
                if got is None or got[0] != r or got[2] != p:
                    raise RuntimeError(
                        f"LB-{self.width} compact ENTRY2 mismatch for {rid}: "
                        f"got={got}, expected bank={r}, pending={p}"
                    )
                prev_off[i] = got[1]

        if total > 0:
            qpos = query_pos[:total]
            ridx = req_indices[:total]
            rows = np.arange(total, dtype=np.int64)
            is_pend = qpos < pending[ridx]
            is_final = qpos < final_stage[ridx]
            src_out[:total] = np.where(is_pend, r * cap + prev_off[ridx] + qpos, sink)
            dst_out[:total] = np.where(is_final, sink, w * cap + rows)

        hi = max(self.prev_total, total)
        if hi > total:
            src_out[total:hi] = sink
            dst_out[total:hi] = sink
        self.prev_total = total

        new_loc: dict[str, tuple[int, int, int]] = {}
        for i, rid in enumerate(req_ids):
            surviving = int(num_sched[i]) - int(final_stage[i])
            if surviving < 0:
                raise RuntimeError(f"LB-{self.width} negative surviving rows for {rid}")
            if surviving > 0:
                new_loc[rid] = (w, int(starts[i]) + int(final_stage[i]), surviving)

        scheduled = set(req_ids)
        carries: list[tuple[int, int, int]] = []
        off = total
        for rid, (bank, offset, count) in self.loc.items():
            if rid in scheduled:
                continue
            if bank != r:
                raise RuntimeError(f"LB-{self.width} lost unscheduled entry for {rid}")
            carries.append((r * cap + offset, w * cap + off, count))
            new_loc[rid] = (w, off, count)
            off += count

        if off > cap:
            raise RuntimeError(f"LB-{self.width} compact ENTRY2 overflow: {off} > {cap}")

        self.loc = new_loc
        self.parity = r
        return hi, carries
