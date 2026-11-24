"""Unified, strictly controlled single-GPU decode benchmark runner.

Supports orthogonal evaluation of:
  - Ordinary Loop=1..4 with ``last_loop`` or ``per_loop`` KV policy
  - Generalized Loop-Behind LB-2 / LB-3 / LB-4 with ``none`` / ``rows`` /
    ``full_attn`` sparse prelude/coda, compact double-buffered state, and
    chunked or strict token-by-token wavefront prefill
  - Self-Speculative Decoding (Loop=1 draft / Loop=K verify) with weight
    sharing and multi-group hybrid KV cache proposer

Every method runs on the exact same cached stock-vLLM overlay, model weights,
token corpus, prefill synchronization barrier, steady-state decode window,
CUDA graph audit, physical KV page accounting, and MFU/MBU roofline analysis.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

from loop_behind.bench.accounting import compute_roofline, estimate_method_kv
from loop_behind.config import BenchConfig, DoryModelSpec


def _query_gpu_state(gpu: int) -> tuple[str, int, int, bool]:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    mem_mib, util_pct = [int(x.strip()) for x in raw.split(",")]
    contended = mem_mib > 512 or util_pct > 0
    return raw, mem_mib, util_pct, contended


def run_benchmark(cfg: BenchConfig) -> dict[str, Any]:
    """Execute one controlled single-GPU benchmark and write its immutable JSON report."""
    cfg.method.validate()
    if cfg.output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {cfg.output_path}")
    if cfg.corpus_path is not None and not cfg.corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {cfg.corpus_path}")
    if min(cfg.context, cfg.batch, cfg.warmup, cfg.steps) < 1:
        raise ValueError("context, batch, warmup, and steps must all be >= 1")

    gpu_raw, mem_mib, util_pct, contended = _query_gpu_state(cfg.gpu)
    if contended and not cfg.allow_contended:
        raise RuntimeError(
            f"GPU {cfg.gpu} is not idle ({mem_mib} MiB, {util_pct}% util); "
            "pass allow_contended=True only for non-benchmark debugging"
        )

    m = cfg.method
    is_lb = m.kind == "lb"
    is_spec = m.kind == "spec"
    width = m.loops if is_lb else 1

    if cfg.max_num_batched_tokens is not None:
        token_budget = cfg.max_num_batched_tokens
    elif is_lb:
        token_budget = max(width * cfg.batch, width * m.lb_prefill_chunk, 2048)
    else:
        token_budget = max(cfg.batch, min(2048, cfg.context * cfg.batch))

    env_updates = {
        "CUDA_VISIBLE_DEVICES": str(cfg.gpu),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "LOOP_BEHIND_MODE": f"lb{m.loops}" if is_lb else "",
        "LOOP_BEHIND_PREFILL_MODE": m.lb_prefill_mode if is_lb else "wavefront",
        "LOOP_BEHIND_COMPACT": "1" if is_lb else "0",
        "LOOP_BEHIND_SPARSE_MODE": m.lb_sparse if is_lb else "none",
        "LOOP_BEHIND_PREFILL_CHUNK": str(m.lb_prefill_chunk) if is_lb else "1",
        "LOOP_BEHIND_ALLOW_ASYNC": "1" if (is_lb and m.async_scheduling) else "0",
        "LOOP_BEHIND_FUSED_NORMS": "1" if m.fused_norms else "0",
        "LOOP_BEHIND_FIXED_MAXSEQ": "0" if is_spec else "1",
        "VLLM_PLUGINS": "",
        "VLLM_BATCH_INVARIANT": "1" if m.batch_invariant else "0",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_NO_USAGE_STATS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if cfg.model_path.exists():
        env_updates["HF_HUB_OFFLINE"] = "1"
        env_updates["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.update(env_updates)

    if cfg.overlay_runtime is not None:
        overlay_runtime = cfg.overlay_runtime.resolve()
    else:
        from loop_behind.overlay.builder import ensure_cached_overlay

        overlay_runtime = ensure_cached_overlay()

    runtime_str = str(overlay_runtime)
    if runtime_str not in sys.path:
        sys.path.insert(0, runtime_str)

    import numpy as np
    import torch
    from vllm import LLM, SamplingParams
    import vllm.lb_state as lb_state
    from vllm.model_executor.models import dory
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher

    # Verify we loaded the exact unified overlay.
    dory_source = Path(dory.__file__).resolve()
    expected_dory = (overlay_runtime / "vllm/model_executor/models/dory.py").resolve()
    if dory_source != expected_dory:
        raise RuntimeError(f"Loaded wrong dory.py: {dory_source} != {expected_dory}")

    shared_weights: dict[str, Any] = {}
    proposer_cls = None
    if is_spec:
        if m.share_weights:
            from loop_behind.spec_self.weight_sharing import install_weight_sharing

            shared_weights = install_weight_sharing()
        from loop_behind.spec_self.hybrid_proposer import install_hybrid_dory_proposer

        proposer_cls = install_hybrid_dory_proposer()

    dispatch_events: list[str] = []
    schedule_events: list[dict[str, int]] = []
    draft_events: list[dict[str, Any]] = []

    original_dispatch = CudagraphDispatcher.dispatch

    def _record_dispatch(self, *pos, **kw):
        res = original_dispatch(self, *pos, **kw)
        dispatch_events.append(str(res[0]))
        return res

    CudagraphDispatcher.dispatch = _record_dispatch

    prefill_barrier: dict[str, Any] = {
        "enabled": cfg.prefill_barrier,
        "released_at": None,
        "held_events": 0,
    }
    original_schedule = Scheduler.schedule

    def _record_schedule(self, *pos, **kw):
        if prefill_barrier["enabled"]:
            ready = len(self.running) == cfg.batch and all(
                (r.num_computed_tokens + getattr(r, "lb_pending", 0)) >= r.num_prompt_tokens
                for r in self.running
            )
            if ready:
                for r in self.running:
                    r.next_decode_eligible_step = 0
                prefill_barrier["enabled"] = False
                prefill_barrier["released_at"] = self.current_step
                print(
                    f"[{m.name}] prefill barrier released at scheduler step {self.current_step}",
                    flush=True,
                )
            else:
                for r in self.running:
                    if (
                        r.num_computed_tokens + getattr(r, "lb_pending", 0)
                    ) >= r.num_prompt_tokens:
                        r.next_decode_eligible_step = self.current_step + 2
                        prefill_barrier["held_events"] += 1
        res = original_schedule(self, *pos, **kw)
        draft = res.scheduled_spec_decode_tokens
        schedule_events.append(
            {"requests": len(draft), "tokens": sum(len(v) for v in draft.values())}
        )
        return res

    Scheduler.schedule = _record_schedule

    if is_spec:
        from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

        target_proposer = proposer_cls or SpecDecodeBaseProposer
        original_propose = target_proposer.propose

        def _record_propose(self, *pos, **kw):
            out = original_propose(self, *pos, **kw)
            entry: dict[str, Any] = {"shape": list(out.shape)}
            if cfg.trace_drafts:
                entry["token_ids"] = out.detach().cpu().tolist()
            draft_events.append(entry)
            return out

        target_proposer.propose = _record_propose

    spec_opts: dict[str, Any] = {"disable_hybrid_kv_cache_manager": not m.hybrid_cache}
    if is_spec:
        draft_path = cfg.draft_model_path
        if draft_path is None:
            from loop_behind.overlay.builder import default_cache_root
            from loop_behind.overlay.draft_setup import ensure_loop1_draft_model

            tag_h = hashlib.sha256(str(cfg.model_path.resolve()).encode()).hexdigest()[:12]
            draft_path = ensure_loop1_draft_model(
                cfg.model_path, default_cache_root() / f"draft_loop1_{tag_h}"
            )
        spec_opts["speculative_config"] = {
            "model": str(draft_path),
            "num_speculative_tokens": m.num_spec_tokens,
            "method": "draft_model",
        }

    if is_spec:
        capture_sizes = sorted({cfg.batch, (1 + m.num_spec_tokens) * cfg.batch})
    else:
        capture_sizes = [width * cfg.batch]

    max_output_tokens = (
        cfg.warmup + (1 + m.num_spec_tokens) * cfg.steps + 512
        if is_spec
        else cfg.warmup + cfg.steps + 480
    )

    compilation_config: dict[str, Any] = {
        "mode": m.compile_mode,
        "cudagraph_mode": m.graph_mode,
        "cudagraph_capture_sizes": capture_sizes,
    }

    init_t0 = time.perf_counter()
    llm = LLM(
        model=str(cfg.model_path),
        dtype="bfloat16",
        hf_overrides={
            "n_recurrent_loops": m.loops,
            "recurrent_kv_cache_mode": m.kv_policy,
        },
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        async_scheduling=m.async_scheduling,
        max_model_len=cfg.context + max_output_tokens + 64,
        max_num_seqs=cfg.batch,
        max_num_batched_tokens=token_budget,
        long_prefill_token_threshold=0,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        disable_log_stats=True,
        logprobs_mode="raw_logprobs",
        enforce_eager=(m.compile_mode == 0 and m.graph_mode == "NONE"),
        compilation_config=compilation_config,
        **spec_opts,
    )
    init_seconds = time.perf_counter() - init_t0

    engine = llm.llm_engine
    sp = SamplingParams(
        temperature=0,
        max_tokens=max_output_tokens,
        ignore_eos=True,
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
        logprobs=cfg.logprobs or None,
    )

    corpus = None
    if cfg.corpus_path is not None:
        corpus = np.load(cfg.corpus_path, mmap_mode="r")
        if corpus.ndim != 1 or len(corpus) < cfg.batch * cfg.context:
            raise ValueError(
                f"Corpus {cfg.corpus_path} has {len(corpus)} tokens; need >= {cfg.batch * cfg.context}"
            )

    for i in range(cfg.batch):
        if corpus is not None:
            prompt = corpus[i * cfg.context : (i + 1) * cfg.context].astype("int64").tolist()
        else:
            prompt = [1] + [2 + (i + j) % 250 for j in range(cfg.context - 1)]
        engine.add_request(str(i), {"prompt_token_ids": prompt}, sp)

    counts = {str(i): 0 for i in range(cfg.batch)}
    generated: dict[str, list[int]] = {str(i): [] for i in range(cfg.batch)}
    generated_logprobs: dict[str, list[Any]] = {str(i): [] for i in range(cfg.batch)}

    iterations = 0
    prefill_t0 = time.perf_counter()
    prefill_seconds: float | None = None
    latencies: list[float] = []
    output_counts: list[int] = []
    step_dispatch: list[list[str]] = []
    context_counts: list[list[int]] = []
    step_schedule: list[list[dict[str, int]]] = []
    step_draft: list[list[dict[str, Any]]] = []
    measure_start_unix: float | None = None
    measure_end_unix: float | None = None

    barrier_limit = max(4096, cfg.context * 2) if (is_lb and m.lb_prefill_chunk == 1) else 4096
    gc_was_enabled = gc.isenabled()
    gc_disabled_for_window = False

    try:
        while len(latencies) < cfg.steps:
            before = counts.copy()
            dispatch_events.clear()
            schedule_events.clear()
            draft_events.clear()

            if not gc_disabled_for_window and min(before.values()) >= cfg.warmup:
                gc.collect()
                gc.disable()
                gc_disabled_for_window = True

            if not m.async_scheduling:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            outputs = engine.step()
            if not m.async_scheduling:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            iterations += 1

            if iterations % 512 == 0:
                core = engine.engine_core.engine_core
                print(
                    f"[{m.name}] step={iterations} out={min(counts.values())}..{max(counts.values())} "
                    f"running={len(core.scheduler.running)} waiting={len(core.scheduler.waiting)} "
                    f"free_blocks={core.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()}",
                    flush=True,
                )
            if prefill_barrier["enabled"] and iterations > barrier_limit:
                raise RuntimeError(
                    f"Prefill barrier did not release within {barrier_limit} steps "
                    "(likely insufficient KV capacity)"
                )

            for out in outputs:
                if out.finished:
                    raise RuntimeError(
                        f"Request {out.request_id} ended early: {out.outputs[0].finish_reason}; "
                        f"counts={min(counts.values())}..{max(counts.values())}"
                    )
                if out.outputs:
                    ids = list(out.outputs[0].token_ids)
                    counts[out.request_id] += len(ids)
                    generated[out.request_id].extend(ids)
                    if cfg.logprobs and out.outputs[0].logprobs is not None:
                        generated_logprobs[out.request_id].extend(
                            [
                                {
                                    str(k): {"logprob": float(v.logprob), "rank": v.rank}
                                    for k, v in row.items()
                                }
                                for row in out.outputs[0].logprobs
                            ]
                        )

            if prefill_seconds is None and min(counts.values()) >= 1:
                prefill_seconds = time.perf_counter() - prefill_t0

            if min(before.values()) >= cfg.warmup:
                if measure_start_unix is None:
                    measure_start_unix = time.time() - elapsed
                increments = [counts[k] - before[k] for k in counts]
                if (not is_spec and increments != [1] * cfg.batch) or (
                    is_spec and min(increments) < 1
                ):
                    raise RuntimeError(f"Non-steady decode step detected: increments={increments}")
                latencies.append(elapsed)
                output_counts.append(sum(increments))
                step_dispatch.append(list(dispatch_events))
                step_schedule.append(list(schedule_events))
                step_draft.append(list(draft_events))
                context_counts.append([cfg.context + before[k] for k in sorted(before)])
                measure_end_unix = time.time()
    finally:
        if gc_disabled_for_window and gc_was_enabled:
            gc.enable()

    torch.cuda.synchronize()

    if is_spec and not any(step_draft):
        raise RuntimeError("No draft model invocation occurred in measured window; run invalid")

    # Physical KV pool & page usage accounting.
    core = engine.engine_core.engine_core
    runner = core.model_executor.driver_worker.worker.model_runner
    storages: dict[int, int] = {}
    for tensor in runner.kv_caches:
        if isinstance(tensor, torch.Tensor):
            st = tensor.untyped_storage()
            storages[st.data_ptr()] = st.nbytes()
    pool = core.scheduler.kv_cache_manager.block_pool
    pool_bytes = sum(storages.values())
    num_blocks = runner.kv_cache_config.num_blocks
    free_blocks = pool.get_num_free_blocks()
    page_bytes = pool_bytes // num_blocks if num_blocks and pool_bytes % num_blocks == 0 else None
    used_page_bytes = (num_blocks - free_blocks) * page_bytes if page_bytes is not None else None
    lb_entry_bytes = (
        lb_state.entry2.numel() * lb_state.entry2.element_size()
        if lb_state.entry2 is not None
        else 0
    )
    lb_step_base_bytes = (
        lb_state.step_base.numel() * lb_state.step_base.element_size()
        if lb_state.step_base is not None
        else 0
    )

    model_spec = (
        DoryModelSpec.from_config_json(cfg.model_path / "config.json")
        if (cfg.model_path / "config.json").exists()
        else DoryModelSpec()
    )
    logical_kv = estimate_method_kv(
        model_spec,
        m,
        context=cfg.context,
        batch=cfg.batch,
        max_num_batched_tokens=token_budget,
    )
    mean_ctx = statistics.mean(c for row in context_counts for c in row)
    mean_step_s = statistics.mean(latencies)
    median_step_s = statistics.median(latencies)
    mean_toks_per_step = sum(output_counts) / len(output_counts)
    roofline = compute_roofline(
        model_spec,
        m,
        batch=cfg.batch,
        mean_context=mean_ctx,
        step_seconds=mean_step_s,
        tokens_per_step=mean_toks_per_step,
        hardware=cfg.hardware,
    )

    primary_dispatches = [ev[0] if ev else "MISSING" for ev in step_dispatch]
    full_graph_steps = sum("FULL" in d for d in primary_dispatches)

    report: dict[str, Any] = {
        "schema_version": "loop-behind-v1",
        "method": m.to_dict(),
        "context": cfg.context,
        "batch": cfg.batch,
        "warmup_steps": cfg.warmup,
        "measured_steps": len(latencies),
        "max_num_batched_tokens": token_budget,
        "gpu_memory_utilization": cfg.gpu_memory_utilization,
        "initial_gpu_state": gpu_raw,
        "contended_gpu": contended,
        "init_seconds": init_seconds,
        "prefill_seconds": prefill_seconds,
        "measure_start_unix": measure_start_unix,
        "measure_end_unix": measure_end_unix,
        "prefill_barrier": prefill_barrier,
        "shared_weights": shared_weights,
        "median_step_ms": median_step_s * 1000.0,
        "mean_step_ms": mean_step_s * 1000.0,
        "p95_step_ms": sorted(latencies)[int(0.95 * (len(latencies) - 1))] * 1000.0,
        "output_tokens_per_second": sum(output_counts) / sum(latencies),
        "mean_tokens_per_step": mean_toks_per_step,
        "mean_context": mean_ctx,
        "full_graph_steps": full_graph_steps,
        "full_graph_ratio": full_graph_steps / len(latencies),
        "roofline": {
            "mfu_pct": roofline.mfu_pct,
            "mbu_pct": roofline.mbu_pct,
            "arithmetic_intensity": roofline.arithmetic_intensity,
            "weight_bytes_per_step": roofline.weight_bytes_read_per_step,
            "kv_bytes_per_step": roofline.kv_bytes_read_per_step,
            "total_hbm_bytes_per_step": roofline.total_hbm_bytes_per_step,
            "hardware": cfg.hardware.name,
        },
        "memory": {
            "torch_allocated_bytes": torch.cuda.memory_allocated(),
            "torch_reserved_bytes": torch.cuda.memory_reserved(),
            "kv_pool_allocated_bytes": pool_bytes,
            "kv_pool_num_blocks": num_blocks,
            "kv_pool_free_blocks_at_end": free_blocks,
            "kv_pool_page_bytes": page_bytes,
            "kv_pool_used_page_bytes": used_page_bytes,
            "kv_cache_groups": len(runner.kv_cache_config.kv_cache_groups),
            "logical_kv_bytes": logical_kv.total_kv_bytes,
            "lb_entry_bytes": lb_entry_bytes,
            "lb_step_base_bytes": lb_step_base_bytes,
        },
        "provenance": {
            "model_path": str(cfg.model_path),
            "corpus_path": str(cfg.corpus_path) if cfg.corpus_path is not None else None,
            "dory_source": str(dory_source),
            "dory_sha256": hashlib.sha256(dory_source.read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "step_seconds": latencies,
        "step_dispatch": step_dispatch,
        "step_contexts": context_counts,
        "step_output_tokens": output_counts,
        "step_schedule": step_schedule,
        "step_draft": step_draft,
        "generated_token_ids": generated,
        "generated_raw_logprobs": generated_logprobs if cfg.logprobs else None,
    }

    if is_spec:
        scheduled = sum(e["tokens"] for batch_ev in step_schedule for e in batch_ev)
        accepted = sum(output_counts) - cfg.batch * len(output_counts)
        report["spec_stats"] = {
            "scheduled_draft_tokens": scheduled,
            "accepted_draft_tokens": accepted,
            "draft_acceptance_rate": accepted / scheduled if scheduled else None,
        }

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg.output_path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
