"""Unified CLI entrypoint for ``loop-behind``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

from loop_behind.bench.accounting import estimate_method_kv
from loop_behind.bench.report import generate_report
from loop_behind.bench.runner import run_benchmark
from loop_behind.bench.suite import run_suite
from loop_behind.config import BenchConfig, DoryModelSpec, MethodSpec
from loop_behind.overlay.builder import (
    build_unified_overlay,
    check_vllm_compatibility,
    default_cache_root,
    ensure_cached_overlay,
)
from loop_behind.overlay.draft_setup import (
    ensure_cached_loop1_draft_model,
    ensure_loop1_draft_model,
)


def _cmd_doctor(args: argparse.Namespace) -> int:
    rep = check_vllm_compatibility(args.base_vllm)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"vLLM version : {rep.get('vllm_version')}")
        print(f"vLLM path    : {rep.get('base_vllm_dir') or 'NOT FOUND'}")
        if "error" in rep:
            print(f"Error        : {rep['error']}")
        print("Loop-Behind (LB-K) overlay checks:")
        for rel, info in rep.get("checks", {}).items():
            status = info["status"]
            detail = f" — {info['error']}" if "error" in info else ""
            print(f"  [{status}] {rel}{detail}")
        print("Self-Speculative (spec-self) checks:")
        for rel, info in rep.get("spec_self_checks", {}).items():
            status = info["status"]
            detail = f" — {info['error']}" if "error" in info else ""
            print(f"  [{status}] {rel}{detail}")
        lb_tag = "COMPATIBLE" if rep.get("lb_ok") else "INCOMPATIBLE"
        sp_tag = "COMPATIBLE" if rep.get("spec_self_ok") else "INCOMPATIBLE"
        print(f"Overall      : LB-K={lb_tag}, spec-self={sp_tag}")
    return 0 if rep["ok"] else 1


def _cmd_overlay_path(args: argparse.Namespace) -> int:
    runtime = ensure_cached_overlay(base_vllm_dir=args.base_vllm)
    print(runtime)
    return 0


def _cmd_clean_cache(_args: argparse.Namespace) -> int:
    root = default_cache_root()
    if root.exists():
        shutil.rmtree(root)
        print(f"Removed cache directory: {root}")
    else:
        print(f"Cache directory does not exist: {root}")
    return 0


def _cmd_build_overlay(args: argparse.Namespace) -> int:
    runtime = build_unified_overlay(
        base_vllm_dir=args.base_vllm,
        dest_dir=args.dest,
        force=args.force,
    )
    print(f"Built unified Loop-Behind (LB-K) overlay runtime: {runtime}")
    return 0


def _cmd_prepare_draft(args: argparse.Namespace) -> int:
    if args.dest is not None:
        dest = ensure_loop1_draft_model(args.model, args.dest)
    else:
        dest = ensure_cached_loop1_draft_model(args.model)
    print(dest)
    return 0


def _cmd_kv_account(args: argparse.Namespace) -> int:
    model = (
        DoryModelSpec.from_config_json(args.model / "config.json")
        if args.model is not None
        else DoryModelSpec()
    )
    rows = []
    specs = (
        [
            MethodSpec(name=f"l{k}_last", kind="loop", loops=k, kv_policy="last_loop")
            for k in (1, 2, 3, 4)
        ]
        + [
            MethodSpec(name=f"l{k}_per", kind="loop", loops=k, kv_policy="per_loop")
            for k in (2, 3, 4)
        ]
        + [
            MethodSpec(name=f"lb{k}", kind="lb", loops=k, kv_policy="last_loop")
            for k in (2, 3, 4)
        ]
        + [MethodSpec(name="spec_l1_l4", kind="spec", loops=4, kv_policy="per_loop")]
    )
    for sp in specs:
        est = estimate_method_kv(model, sp, context=args.context, batch=args.batch)
        rows.append(
            {
                "method": sp.name,
                "logical_kv_gib": round(est.total_kv_gib, 3),
                "target_kv_gib": round(est.target_kv_bytes / 1024**3, 3),
                "draft_kv_gib": round(est.draft_kv_bytes / 1024**3, 3),
                "lb_state_mib": round(est.lb_state_mib, 2),
            }
        )
    print(json.dumps({"context": args.context, "batch": args.batch, "estimates": rows}, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    if args.method_json is not None:
        m = MethodSpec(**json.loads(args.method_json.read_text(encoding="utf-8")))
    else:
        m = MethodSpec(
            name=args.name or f"{args.kind}{args.loops}_{args.kv_policy}",
            kind=args.kind,
            loops=args.loops,
            kv_policy=args.kv_policy,
            compile_mode=args.compile_mode,
            graph_mode=args.graph_mode,
            fused_norms=args.fused_norms,
            async_scheduling=args.async_scheduling,
            batch_invariant=args.batch_invariant,
            lb_sparse=args.lb_sparse,
            lb_prefill_mode=args.lb_prefill_mode,
            lb_prefill_chunk=args.lb_prefill_chunk,
            num_spec_tokens=args.num_spec_tokens,
            share_weights=not args.no_share_weights,
            hybrid_cache=True,
        )
    cfg = BenchConfig(
        method=m,
        model_path=args.model,
        overlay_runtime=args.overlay_runtime,
        draft_model_path=args.draft_model,
        corpus_path=args.corpus,
        output_path=args.output,
        gpu=args.gpu,
        context=args.context,
        batch=args.batch,
        warmup=args.warmup,
        steps=args.steps,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_batched_tokens=args.max_num_batched_tokens,
        prefill_barrier=not args.no_prefill_barrier,
        allow_contended=args.allow_contended,
        logprobs=args.logprobs,
        trace_drafts=args.trace_drafts,
    )
    report = run_benchmark(cfg)
    summary = {
        k: v
        for k, v in report.items()
        if k
        not in (
            "step_seconds",
            "step_dispatch",
            "step_contexts",
            "step_output_tokens",
            "step_schedule",
            "step_draft",
            "generated_token_ids",
            "generated_raw_logprobs",
        )
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def _cmd_suite(args: argparse.Namespace) -> int:
    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    run_dir = run_suite(
        suite_config_path=args.config,
        model_path=args.model,
        overlay_runtime=args.overlay_runtime,
        draft_model_path=args.draft_model,
        corpus_path=args.corpus,
        run_dir=args.run_dir,
        gpus=gpus,
        repeats=args.repeats,
        max_minutes=args.max_minutes,
        per_run_timeout_s=args.timeout,
        resume=args.resume,
        allow_contended=args.allow_contended,
    )
    md = generate_report(
        [run_dir],
        markdown_out=run_dir / "REPORT.md",
        csv_out=run_dir / "summary.csv",
    )
    print(md)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    md = generate_report(
        args.run_dirs,
        markdown_out=args.markdown_out,
        csv_out=args.csv_out,
    )
    print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="loop-behind",
        description="Loop-Behind (LB-K) Wavefront Execution & Self-Speculative Decoding for vLLM",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # doctor
    doc = sub.add_parser("doctor", help="Check compatibility with the installed vLLM version")
    doc.add_argument("--base-vllm", type=Path, default=None)
    doc.add_argument("--json", action="store_true", help="Emit JSON compatibility report")
    doc.set_defaults(func=_cmd_doctor)

    # overlay-path
    op = sub.add_parser(
        "overlay-path",
        help="Ensure the cached stock-vLLM overlay exists and print its PYTHONPATH directory",
    )
    op.add_argument("--base-vllm", type=Path, default=None)
    op.set_defaults(func=_cmd_overlay_path)

    # clean-cache
    cc = sub.add_parser("clean-cache", help="Remove ~/.cache/loop-behind cached overlays")
    cc.set_defaults(func=_cmd_clean_cache)

    # build-overlay
    b = sub.add_parser("build-overlay", help="Build an isolated Loop-Behind overlay at --dest")
    b.add_argument("--base-vllm", type=Path, default=None)
    b.add_argument("--dest", type=Path, required=True)
    b.add_argument("--force", action="store_true")
    b.set_defaults(func=_cmd_build_overlay)

    # prepare-draft
    d = sub.add_parser(
        "prepare-draft",
        help="Prepare Loop=1 symlink draft directory for spec-self and print its path",
    )
    d.add_argument("--model", type=str, required=True, help="Local model directory or HF Hub repo ID")
    d.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Optional target directory (auto-cached in ~/.cache/loop-behind/ if omitted)",
    )
    d.set_defaults(func=_cmd_prepare_draft)

    # kv-account
    k = sub.add_parser("kv-account", help="Print logical KV and Loop-Behind state estimates")
    k.add_argument("--model", type=Path, default=None)
    k.add_argument("--context", type=int, required=True)
    k.add_argument("--batch", type=int, required=True)
    k.set_defaults(func=_cmd_kv_account)

    # bench
    r = sub.add_parser("bench", help="Run a single controlled GPU decode benchmark")
    r.add_argument("--method-json", type=Path, default=None)
    r.add_argument("--name", type=str, default=None)
    r.add_argument("--kind", choices=("loop", "lb", "spec"), default="loop")
    r.add_argument("--loops", type=int, default=1)
    r.add_argument("--kv-policy", choices=("last_loop", "per_loop"), default="last_loop")
    r.add_argument("--compile-mode", type=int, default=3)
    r.add_argument(
        "--graph-mode",
        choices=("NONE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"),
        default="FULL_DECODE_ONLY",
    )
    r.add_argument("--fused-norms", action="store_true")
    r.add_argument("--async-scheduling", action="store_true")
    r.add_argument("--batch-invariant", action="store_true")
    r.add_argument("--lb-sparse", choices=("none", "rows", "full_attn"), default="full_attn")
    r.add_argument("--lb-prefill-mode", choices=("normal", "wavefront"), default="normal")
    r.add_argument("--lb-prefill-chunk", type=int, default=128)
    r.add_argument("--num-spec-tokens", type=int, default=4)
    r.add_argument("--no-share-weights", action="store_true")
    r.add_argument("--model", type=Path, required=True)
    r.add_argument("--overlay-runtime", type=Path, default=None)
    r.add_argument("--draft-model", type=Path, default=None)
    r.add_argument("--corpus", type=Path, default=None)
    r.add_argument("--gpu", type=int, required=True)
    r.add_argument("--context", type=int, default=8192)
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--warmup", type=int, default=12)
    r.add_argument("--steps", type=int, default=120)
    r.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    r.add_argument("--max-num-batched-tokens", type=int, default=None)
    r.add_argument("--no-prefill-barrier", action="store_true")
    r.add_argument("--allow-contended", action="store_true")
    r.add_argument("--logprobs", type=int, default=0)
    r.add_argument("--trace-drafts", action="store_true")
    r.add_argument("--output", type=Path, required=True)
    r.set_defaults(func=_cmd_bench)

    # suite
    s = sub.add_parser("suite", help="Run a multi-GPU benchmark suite from JSON config")
    s.add_argument("--config", type=Path, required=True)
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--overlay-runtime", type=Path, default=None)
    s.add_argument("--draft-model", type=Path, default=None)
    s.add_argument("--corpus", type=Path, default=None)
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("--gpus", type=str, default="0,1,2,3")
    s.add_argument("--repeats", type=int, default=None)
    s.add_argument("--max-minutes", type=float, default=45.0)
    s.add_argument("--timeout", type=float, default=480.0)
    s.add_argument("--resume", action="store_true")
    s.add_argument("--allow-contended", action="store_true")
    s.set_defaults(func=_cmd_suite)

    # report
    rep = sub.add_parser("report", help="Generate Markdown and CSV tables from run directories")
    rep.add_argument("run_dirs", type=Path, nargs="+")
    rep.add_argument("--markdown-out", type=Path, default=None)
    rep.add_argument("--csv-out", type=Path, default=None)
    rep.set_defaults(func=_cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
