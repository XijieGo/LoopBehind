"""Multi-GPU reproducible benchmark suite orchestrator.

Schedules isolated single-GPU benchmark subprocesses across available GPUs with:
  - Automatic cached stock-vLLM overlay resolution
  - Locked per-(method, batch) Inductor compile cache reuse (fast + race-free)
  - Optional CPU core affinity pinning via ``taskset`` when available
  - Hard per-run and suite-wide timeouts with process-group cleanup
  - Structured append-only ``events.jsonl`` audit trail & resume support
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from loop_behind.config import MethodSpec


def load_suite_spec(path: Path) -> dict[str, Any]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if "methods" not in spec or "scenarios" not in spec:
        raise ValueError(f"Suite config {path} must define 'methods' and 'scenarios'")
    for m in spec["methods"]:
        MethodSpec(**m).validate()
    return spec


def run_suite(
    *,
    suite_config_path: Path,
    model_path: Path,
    overlay_runtime: Path | None,
    draft_model_path: Path | None,
    corpus_path: Path | None,
    run_dir: Path,
    gpus: list[int],
    repeats: int | None = None,
    max_minutes: float = 45.0,
    per_run_timeout_s: float = 480.0,
    resume: bool = False,
    allow_contended: bool = False,
    python_exe: Path | None = None,
) -> Path:
    """Execute a benchmark suite across ``gpus`` and return ``run_dir``."""
    spec = load_suite_spec(suite_config_path)
    if corpus_path is not None and not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
    num_repeats = repeats if repeats is not None else int(spec.get("repeats", 2))
    py = str(python_exe or Path(sys.executable))

    if overlay_runtime is None:
        from loop_behind.overlay.builder import ensure_cached_overlay

        overlay_runtime = ensure_cached_overlay()

    if run_dir.exists() and not resume:
        raise FileExistsError(
            f"Run directory already exists: {run_dir} (pass --resume to continue)"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "suite_config.json").write_text(
        json.dumps(spec, indent=2) + "\n", encoding="utf-8"
    )

    deadline = time.time() + max_minutes * 60.0
    tasks: queue.Queue[dict[str, Any]] = queue.Queue()

    for rep in range(1, num_repeats + 1):
        for sc in spec["scenarios"]:
            ctx = int(sc["context"])
            batch = int(sc["batch"])
            warmup = int(sc.get("warmup", 12))
            default_steps = int(sc.get("steps", 120))
            spec_steps = int(sc.get("spec_steps", max(24, default_steps // 4)))
            default_mem = float(sc.get("gpu_memory_utilization", 0.90))
            spec_mem = float(sc.get("spec_gpu_memory_utilization", 0.96))

            for m_dict in spec["methods"]:
                m = MethodSpec(**m_dict)
                tag = f"c{ctx}_b{batch}_{m.name}_r{rep}"
                out_json = run_dir / f"{tag}.json"
                if resume and out_json.exists():
                    continue
                tasks.put(
                    {
                        "tag": tag,
                        "method": m_dict,
                        "context": ctx,
                        "batch": batch,
                        "warmup": warmup,
                        "steps": spec_steps if m.kind == "spec" else default_steps,
                        "mem": spec_mem if m.kind == "spec" else default_mem,
                        "out_json": out_json,
                    }
                )

    lock = threading.Lock()
    events_path = run_dir / "events.jsonl"

    def _log(event: dict[str, Any]) -> None:
        event["time"] = datetime.datetime.now().astimezone().isoformat()
        with lock, events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
            f.flush()

    planned = tasks.qsize()
    _log(
        {
            "event": "start_suite",
            "gpus": gpus,
            "planned_runs": planned,
            "deadline": datetime.datetime.fromtimestamp(deadline).astimezone().isoformat(),
        }
    )

    src_root = str(Path(__file__).resolve().parents[2])
    has_taskset = shutil.which("taskset") is not None
    total_cpus = os.cpu_count() or 16
    cpus_per_gpu = max(4, min(16, total_cpus // max(1, len(gpus))))
    cache_locks: dict[str, threading.Lock] = {}
    cache_locks_guard = threading.Lock()

    def _get_cache_lock(cache_key: str) -> threading.Lock:
        with cache_locks_guard:
            lk = cache_locks.get(cache_key)
            if lk is None:
                lk = threading.Lock()
                cache_locks[cache_key] = lk
            return lk

    def _worker(worker_idx: int, gpu: int) -> None:
        cpu_lo = (worker_idx * cpus_per_gpu) % total_cpus
        cpu_hi = min(total_cpus - 1, cpu_lo + cpus_per_gpu - 1)
        while time.time() < deadline - 30.0:
            try:
                job = tasks.get_nowait()
            except queue.Empty:
                return

            tag = job["tag"]
            m_dict = job["method"]
            out_json: Path = job["out_json"]
            method_json_path = run_dir / f".method_{tag}.json"
            method_json_path.write_text(json.dumps(m_dict, indent=2) + "\n", encoding="utf-8")

            cmd: list[str] = []
            if has_taskset:
                cmd.extend(["taskset", "-c", f"{cpu_lo}-{cpu_hi}"])
            cmd.extend(
                [
                    py,
                    "-B",
                    "-m",
                    "loop_behind.cli",
                    "bench",
                    "--method-json",
                    str(method_json_path),
                    "--model",
                    str(model_path),
                    "--overlay-runtime",
                    str(overlay_runtime),
                    "--gpu",
                    str(gpu),
                    "--context",
                    str(job["context"]),
                    "--batch",
                    str(job["batch"]),
                    "--warmup",
                    str(job["warmup"]),
                    "--steps",
                    str(job["steps"]),
                    "--gpu-memory-utilization",
                    str(job["mem"]),
                    "--output",
                    str(out_json),
                ]
            )
            if corpus_path is not None:
                cmd.extend(["--corpus", str(corpus_path)])
            if draft_model_path is not None:
                cmd.extend(["--draft-model", str(draft_model_path)])
            if allow_contended:
                cmd.append("--allow-contended")

            cache_key = f"b{job['batch']}_{m_dict['name']}"
            env = os.environ.copy()
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{src_root}:{prev_pp}" if prev_pp else src_root
            env["VLLM_CACHE_ROOT"] = str(run_dir / f"cache_{cache_key}")
            env["OMP_NUM_THREADS"] = "4"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["TORCHINDUCTOR_COMPILE_THREADS"] = "4"

            with _get_cache_lock(cache_key):
                time.sleep(2.5)
                remaining = deadline - time.time()
                if remaining < 45.0:
                    _log({"tag": tag, "gpu": gpu, "event": "skipped_deadline"})
                    tasks.task_done()
                    return

                limit = min(per_run_timeout_s, remaining - 10.0)
                _log({"tag": tag, "gpu": gpu, "event": "start", "limit_seconds": round(limit, 1)})
                t0 = time.monotonic()
                with (run_dir / f"{tag}.log").open("w", encoding="utf-8") as log_f:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=True,
                    )
                    try:
                        rc = proc.wait(timeout=limit)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        rc = 124
                elapsed = time.monotonic() - t0
                (run_dir / f"{tag}.status").write_text(f"{rc}\n", encoding="utf-8")
                _log(
                    {
                        "tag": tag,
                        "gpu": gpu,
                        "event": "end",
                        "returncode": rc,
                        "elapsed_seconds": round(elapsed, 2),
                        "result_exists": out_json.exists(),
                    }
                )
            tasks.task_done()

    threads = [
        threading.Thread(target=_worker, args=(idx, g), daemon=False)
        for idx, g in enumerate(gpus)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    pending_tags: list[str] = []
    while True:
        try:
            pending_tags.append(tasks.get_nowait()["tag"])
        except queue.Empty:
            break
    (run_dir / "pending.json").write_text(
        json.dumps(pending_tags, indent=2) + "\n", encoding="utf-8"
    )
    _log({"event": "finish_suite", "pending": len(pending_tags)})
    return run_dir
