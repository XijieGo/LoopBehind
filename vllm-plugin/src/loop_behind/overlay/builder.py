"""Deterministic, multi-version vLLM overlay builder and compatibility doctor.

Auto-detects the installed stock ``vllm`` package (without importing it first)
and builds a tiny isolated symlink overlay in ``~/.cache/loop-behind/``. Never
modifies ``site-packages/vllm``.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
from typing import Any

from loop_behind.overlay import patches

_PATCH_TARGETS = (
    ("v1/core/sched/output.py", patches.patch_output_py),
    ("v1/core/sched/scheduler.py", patches.patch_scheduler_py),
    ("v1/cudagraph_dispatcher.py", patches.patch_cudagraph_dispatcher_py),
    ("v1/worker/gpu_model_runner.py", patches.patch_gpu_model_runner_py),
    ("model_executor/models/dory.py", patches.patch_dory_py),
)

_SPEC_SELF_CHECKS = (
    ("v1/spec_decode/draft_model.py", "class DraftModelProposer"),
    ("v1/spec_decode/llm_base_proposer.py", "class SpecDecodeBaseProposer"),
    ("v1/spec_decode/step3p5.py", "class Step3p5MTPProposer"),
    ("v1/spec_decode/utils.py", "def compute_new_slot_mapping"),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detect_installed_vllm() -> Path:
    """Locate the installed ``vllm`` package directory without importing it."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "Could not locate an installed `vllm` package. "
            "Install vLLM (>= 0.26.0 with Dory support) or pass --base-vllm."
        )
    vllm_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
    if not (vllm_dir / "model_executor/models/dory.py").exists():
        raise RuntimeError(
            f"Installed vLLM at {vllm_dir} does not contain model_executor/models/dory.py"
        )
    return vllm_dir


def default_cache_root() -> Path:
    env = os.environ.get("LOOP_BEHIND_CACHE")
    if env:
        return Path(env).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return (base / "loop-behind").resolve()


def check_vllm_compatibility(base_vllm_dir: Path | None = None) -> dict[str, Any]:
    """Dry-run all Loop-Behind patches and Spec-Self hooks against stock vLLM."""
    report: dict[str, Any] = {
        "ok": False,
        "lb_ok": False,
        "spec_self_ok": False,
        "vllm_version": None,
        "base_vllm_dir": None,
        "checks": {},
        "spec_self_checks": {},
    }
    try:
        report["vllm_version"] = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        report["vllm_version"] = "unknown"

    try:
        base = (
            base_vllm_dir.resolve() if base_vllm_dir is not None else detect_installed_vllm()
        )
    except Exception as exc:
        report["error"] = str(exc)
        return report

    report["base_vllm_dir"] = str(base)
    lb_ok = True
    for rel, fn in _PATCH_TARGETS:
        target = base / rel
        if not target.exists():
            report["checks"][rel] = {"status": "FAIL", "error": f"File missing: {target}"}
            lb_ok = False
            continue
        try:
            transformed = fn(target.read_text(encoding="utf-8"))
            compile(transformed, rel, "exec")
            report["checks"][rel] = {"status": "PASS"}
        except Exception as exc:
            report["checks"][rel] = {"status": "FAIL", "error": str(exc)}
            lb_ok = False

    spec_ok = True
    for rel, symbol in _SPEC_SELF_CHECKS:
        target = base / rel
        if not target.exists():
            report["spec_self_checks"][rel] = {"status": "FAIL", "error": f"File missing: {target}"}
            spec_ok = False
            continue
        text = target.read_text(encoding="utf-8")
        if symbol not in text:
            report["spec_self_checks"][rel] = {
                "status": "FAIL",
                "error": f"Expected symbol {symbol!r} not found",
            }
            spec_ok = False
        else:
            report["spec_self_checks"][rel] = {"status": "PASS"}

    report["lb_ok"] = lb_ok
    report["spec_self_ok"] = spec_ok
    report["ok"] = lb_ok and spec_ok
    return report


def _overlay_fingerprint(base_vllm_dir: Path) -> str:
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for local_file in ("lb_state.py", "lb_ops.py", "patches.py", "builder.py"):
        h.update((pkg_dir / local_file).read_bytes())
    for rel, _ in _PATCH_TARGETS:
        h.update((base_vllm_dir / rel).read_bytes())
    return h.hexdigest()[:16]


def ensure_cached_overlay(
    *,
    base_vllm_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Return ``runtime/`` for an up-to-date cached overlay, building it if absent."""
    base = base_vllm_dir.resolve() if base_vllm_dir is not None else detect_installed_vllm()
    fp = _overlay_fingerprint(base)
    root = cache_dir.resolve() if cache_dir is not None else default_cache_root()
    dest = root / f"overlay_{fp}"
    runtime = dest / "runtime"
    if (dest / "manifest.json").exists() and (runtime / "vllm/lb_state.py").exists():
        return runtime
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f".overlay_{fp}_{os.getpid()}"
    try:
        build_unified_overlay(base_vllm_dir=base, dest_dir=tmp, force=True)
        try:
            tmp.rename(dest)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
        if not (runtime / "vllm/lb_state.py").exists():
            raise RuntimeError(f"Cached overlay symlink verification failed at {runtime}")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return runtime


def build_unified_overlay(
    *,
    base_vllm_dir: Path | None = None,
    dest_dir: Path,
    force: bool = False,
) -> Path:
    """Build the unified Loop-Behind (LB-K) vLLM overlay at ``dest_dir``."""
    base_vllm_dir = (
        base_vllm_dir.resolve() if base_vllm_dir is not None else detect_installed_vllm()
    )
    dest_dir = dest_dir.resolve()
    if not (base_vllm_dir / "__init__.py").exists():
        raise FileNotFoundError(f"Base vLLM package not found at {base_vllm_dir}")

    if dest_dir.exists():
        if not force:
            raise FileExistsError(
                f"Overlay directory already exists: {dest_dir} (pass force=True to rebuild)"
            )
        shutil.rmtree(dest_dir)

    pkg_dir = Path(__file__).resolve().parent
    payload: dict[str, str] = {
        "lb_state.py": (pkg_dir / "lb_state.py").read_text(encoding="utf-8"),
        "model_executor/models/dory_lb_ops.py": (pkg_dir / "lb_ops.py").read_text(
            encoding="utf-8"
        ),
    }
    base_hashes: dict[str, str] = {}

    for rel, fn in _PATCH_TARGETS:
        raw_bytes = (base_vllm_dir / rel).read_bytes()
        base_hashes[rel] = _sha256_bytes(raw_bytes)
        payload[rel] = fn(raw_bytes.decode("utf-8"))

    for rel, code in payload.items():
        compile(code, rel, "exec")

    overrides_root = dest_dir / "overrides" / "vllm"
    runtime_root = dest_dir / "runtime"
    runtime_vllm = runtime_root / "vllm"

    try:
        for rel, code in payload.items():
            out_path = overrides_root / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(code, encoding="utf-8")

        def _mirror_tree(src_dir: Path, dst_dir: Path, prefix: str = "") -> None:
            dst_dir.mkdir(parents=True, exist_ok=False)
            seen: set[str] = set()
            for child in src_dir.iterdir():
                rel_name = f"{prefix}/{child.name}".lstrip("/")
                out_child = dst_dir / child.name
                seen.add(rel_name)
                if rel_name in payload:
                    # Relative symlink keeps the overlay directory atomic-rename-safe.
                    rel_target = os.path.relpath(overrides_root / rel_name, dst_dir)
                    out_child.symlink_to(rel_target)
                elif (
                    child.is_dir()
                    and not child.is_symlink()
                    and any(k.startswith(rel_name + "/") for k in payload)
                ):
                    _mirror_tree(child, out_child, rel_name)
                else:
                    out_child.symlink_to(
                        child.resolve(), target_is_directory=child.is_dir()
                    )
            for key in payload:
                parent_prefix = key.rpartition("/")[0]
                if parent_prefix == prefix and key not in seen:
                    fname = key.rpartition("/")[2]
                    rel_target = os.path.relpath(overrides_root / key, dst_dir)
                    (dst_dir / fname).symlink_to(rel_target)

        runtime_root.mkdir(parents=True, exist_ok=True)
        _mirror_tree(base_vllm_dir, runtime_vllm)

        for rel in payload:
            if (runtime_vllm / rel).resolve() != (overrides_root / rel).resolve():
                raise RuntimeError(f"Overlay symlink verification failed for {rel}")

        manifest = {
            "base_vllm_dir": str(base_vllm_dir),
            "base_sha256": base_hashes,
            "override_sha256": {
                rel: _sha256_bytes(code.encode("utf-8")) for rel, code in payload.items()
            },
        }
        (dest_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except BaseException:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise

    return runtime_root
