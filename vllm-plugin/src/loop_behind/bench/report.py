"""Publication-grade Markdown and CSV report generator with fairness auditing."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
from typing import Any

_VALID_SCHEMAS = ("loop-behind-v1", "dory-wavefront-v1")


def _normalize_record(obj: dict[str, Any]) -> dict[str, Any]:
    """Normalize legacy schema keys cleanly so old and new runs aggregate together."""
    m = dict(obj["method"])
    if m.get("kind") == "wb":
        m["kind"] = "lb"
    if "lb_sparse" not in m:
        m["lb_sparse"] = m.get("wb_sparse", "none")
    mem = dict(obj["memory"])
    if "lb_entry_bytes" not in mem:
        mem["lb_entry_bytes"] = mem.get("wb_entry_bytes", 0)
    out = dict(obj)
    out["method"] = m
    out["memory"] = mem
    return out


def _load_reports(run_dirs: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for d in run_dirs:
        for p in sorted(d.glob("*.json")):
            if p.name in ("suite_config.json", "pending.json") or p.name.startswith("."):
                continue
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if obj.get("schema_version") in _VALID_SCHEMAS:
                rec = _normalize_record(obj)
                rec["_file"] = str(p)
                records.append(rec)
    return records


def generate_report(
    run_dirs: list[Path],
    *,
    markdown_out: Path | None = None,
    csv_out: Path | None = None,
) -> str:
    """Aggregate benchmark JSON artifacts into a fairness-audited Markdown report & CSV."""
    records = _load_reports(run_dirs)
    if not records:
        raise RuntimeError(f"No loop-behind benchmark JSON reports found in {run_dirs}")

    by_scenario: dict[tuple[int, int], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rec in records:
        key = (int(rec["context"]), int(rec["batch"]))
        by_scenario[key][rec["method"]["name"]].append(rec)

    lines: list[str] = [
        "# Loop-Behind Unified Benchmark Report",
        "",
        f"Source directories: {', '.join(f'`{d}`' for d in run_dirs)}",
        "",
    ]
    csv_rows: list[dict[str, Any]] = []

    for (ctx, batch) in sorted(by_scenario):
        methods_map = by_scenario[(ctx, batch)]
        lines.append(f"## Scenario: Context = {ctx}, Batch = {batch}")
        lines.append("")

        warnings: list[str] = []
        compile_modes = {
            r["method"]["compile_mode"] for rs in methods_map.values() for r in rs
        }
        async_modes = {
            r["method"]["async_scheduling"] for rs in methods_map.values() for r in rs
        }
        contended_any = [
            r["method"]["name"]
            for rs in methods_map.values()
            for r in rs
            if r.get("contended_gpu")
        ]
        non_full_graph = [
            f"{r['method']['name']} ({r['full_graph_ratio']:.0%})"
            for rs in methods_map.values()
            for r in rs
            if r.get("full_graph_ratio", 0.0) < 1.0
        ]
        if len(compile_modes) > 1:
            warnings.append(
                f"**Compile mode mismatch**: methods span `compile_mode`={sorted(compile_modes)}."
            )
        if len(async_modes) > 1:
            warnings.append(
                f"**Async scheduling mismatch**: methods span `async_scheduling`={sorted(async_modes)}."
            )
        if contended_any:
            warnings.append(
                f"**Contended GPU detected** (exclude from final claims): {sorted(set(contended_any))}."
            )
        if non_full_graph:
            warnings.append(
                f"**Non-100% FULL CUDA graph steps**: {', '.join(sorted(set(non_full_graph)))}."
            )
        if warnings:
            lines.append("> **Fairness Audit Notes**")
            for w in warnings:
                lines.append(f"> - {w}")
            lines.append("")
        else:
            lines.append(
                "> **Fairness Audit: PASS** — All methods share identical `compile_mode`, "
                "`async_scheduling`, exclusive GPU start, and 100% FULL CUDA graph steady-state decode."
            )
            lines.append("")

        ref_med_by_async: dict[bool, float] = {}
        ref_kv_bytes: float | None = None
        for mname, rs in methods_map.items():
            m = rs[0]["method"]
            if m["kind"] == "loop" and m["loops"] == 1 and m["kv_policy"] == "last_loop":
                ref_med_by_async[bool(m["async_scheduling"])] = statistics.mean(
                    r["mean_tokens_per_step"] / (r["median_step_ms"] / 1000.0) for r in rs
                )
                if ref_kv_bytes is None:
                    kv_vals = [
                        r["memory"]["kv_pool_used_page_bytes"]
                        for r in rs
                        if r["memory"]["kv_pool_used_page_bytes"] is not None
                    ]
                    ref_kv_bytes = statistics.mean(kv_vals) if kv_vals else None
        fallback_ref_med = next(iter(ref_med_by_async.values()), None)

        lines.extend(
            [
                "| Method | Stack (`compile/graph/async/sparse`) | N | Med Tok/s | Mean Tok/s (mean±sd) | "
                "Rel Time (med) ↓ | Step ms | Used KV (GiB) | Rel KV ↓ | MFU% | MBU% | Prefill s | Notes |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )

        kind_order = {"loop": 0, "lb": 1, "spec": 2}
        ordered_names = sorted(
            methods_map.keys(),
            key=lambda n: (
                kind_order.get(methods_map[n][0]["method"]["kind"], 9),
                methods_map[n][0]["method"]["loops"],
                methods_map[n][0]["method"]["kv_policy"],
                n,
            ),
        )

        for mname in ordered_names:
            rs = methods_map[mname]
            m = rs[0]["method"]
            tps_list = [r["output_tokens_per_second"] for r in rs]
            med_tps_list = [
                r["mean_tokens_per_step"] / (r["median_step_ms"] / 1000.0) for r in rs
            ]
            tps_mean = statistics.mean(tps_list)
            tps_sd = statistics.stdev(tps_list) if len(tps_list) > 1 else 0.0
            med_tps_mean = statistics.mean(med_tps_list)
            step_ms = statistics.mean(r["median_step_ms"] for r in rs)
            kv_list = [
                r["memory"]["kv_pool_used_page_bytes"]
                for r in rs
                if r["memory"]["kv_pool_used_page_bytes"] is not None
            ]
            kv_gib = (statistics.mean(kv_list) / (1024**3)) if kv_list else float("nan")
            mfu = statistics.mean(r["roofline"]["mfu_pct"] for r in rs)
            mbu = statistics.mean(r["roofline"]["mbu_pct"] for r in rs)
            prefill_vals = [
                r["prefill_seconds"] for r in rs if r.get("prefill_seconds") is not None
            ]
            prefill_s = statistics.mean(prefill_vals) if prefill_vals else float("nan")

            ref_med = ref_med_by_async.get(bool(m["async_scheduling"]), fallback_ref_med)
            rel_time = (ref_med / med_tps_mean) if ref_med else float("nan")
            rel_kv = (
                (statistics.mean(kv_list) / ref_kv_bytes)
                if (ref_kv_bytes and kv_list)
                else float("nan")
            )

            stack = (
                f"c{m['compile_mode']}/"
                f"{'F+P' if m['graph_mode']=='FULL_AND_PIECEWISE' else ('F' if m['graph_mode']=='FULL_DECODE_ONLY' else 'E')}/"
                f"{'async' if m['async_scheduling'] else 'sync'}/"
                f"{m['lb_sparse'] if m['kind']=='lb' else m['kv_policy']}"
            )
            notes_parts: list[str] = []
            if m["kind"] == "spec":
                acc_vals = [
                    r["spec_stats"]["draft_acceptance_rate"]
                    for r in rs
                    if r.get("spec_stats", {}).get("draft_acceptance_rate") is not None
                ]
                if acc_vals:
                    notes_parts.append(f"acc={statistics.mean(acc_vals)*100:.1f}%")
            if m["kind"] == "lb":
                pf_mode = m.get("lb_prefill_mode", "wavefront")
                ent_mib = statistics.mean(r["memory"]["lb_entry_bytes"] for r in rs) / (1024**2)
                notes_parts.append(f"pf={pf_mode}, state={ent_mib:.0f}MiB")
            notes = ", ".join(notes_parts) if notes_parts else "-"

            tps_str = f"{tps_mean:.1f} ± {tps_sd:.1f}" if len(rs) > 1 else f"{tps_mean:.1f}"
            rel_t_str = f"{rel_time:.3f}×" if ref_med else "-"
            rel_k_str = f"{rel_kv:.2f}×" if (ref_kv_bytes and kv_list) else "-"
            pf_str = f"{prefill_s:.1f}" if prefill_vals else "-"

            lines.append(
                f"| `{mname}` | `{stack}` | {len(rs)} | {med_tps_mean:.1f} | {tps_str} | {rel_t_str} | "
                f"{step_ms:.2f} | {kv_gib:.2f} | {rel_k_str} | {mfu:.1f}% | {mbu:.1f}% | "
                f"{pf_str} | {notes} |"
            )

            csv_rows.append(
                {
                    "context": ctx,
                    "batch": batch,
                    "method": mname,
                    "kind": m["kind"],
                    "loops": m["loops"],
                    "kv_policy": m["kv_policy"],
                    "compile_mode": m["compile_mode"],
                    "graph_mode": m["graph_mode"],
                    "async_scheduling": m["async_scheduling"],
                    "lb_sparse": m["lb_sparse"],
                    "repeats": len(rs),
                    "med_tok_s": round(med_tps_mean, 3),
                    "tok_s_mean": round(tps_mean, 3),
                    "tok_s_sd": round(tps_sd, 3),
                    "rel_time_vs_l1": round(rel_time, 4) if ref_med else "",
                    "median_step_ms": round(step_ms, 3),
                    "used_kv_gib": round(kv_gib, 4) if kv_list else "",
                    "rel_kv_vs_l1": round(rel_kv, 4) if (ref_kv_bytes and kv_list) else "",
                    "mfu_pct": round(mfu, 2),
                    "mbu_pct": round(mbu, 2),
                    "prefill_s": round(prefill_s, 2) if prefill_vals else "",
                    "notes": notes,
                }
            )
        lines.append("")

    md_text = "\n".join(lines).rstrip() + "\n"
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(md_text, encoding="utf-8")
    if csv_out is not None and csv_rows:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
    return md_text
