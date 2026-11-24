"""Loop-Behind (LB-K) & Self-Speculative Decoding (Spec-Self) for Looped Transformers on vLLM.

One-command install::

    pip install loop-behind

Option A — Loop-Behind (LB-2 / LB-3 / LB-4)::

    import loop_behind
    loop_behind.activate(mode="lb4", prefill_mode="normal", sparse="full_attn", allow_async=True)

    from vllm import LLM
    llm = LLM(
        model="/path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
        dtype="bfloat16",
        hf_overrides={"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "last_loop"},
        enable_prefix_caching=False,
        async_scheduling=True,
        long_prefill_token_threshold=0,
    )

Option B — Self-Speculative Decoding (Loop=1 draft -> Loop=4 verify)::

    import loop_behind
    spec_kwargs = loop_behind.activate_spec_self(
        model="/path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
        target_loops=4,
        num_spec_tokens=4,
        share_weights=True,
    )

    from vllm import LLM
    llm = LLM(model="/path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", dtype="bfloat16", **spec_kwargs)
"""
from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import sys
from typing import Any

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "activate",
    "activate_spec_self",
    "install_spec_self",
    "overlay_path",
    "spec_self_llm_kwargs",
]

_MODE_MAP = {
    "off": "",
    "none": "",
    "lb2": "lb2",
    "lb3": "lb3",
    "lb4": "lb4",
    "spec": "spec_self",
    "spec-self": "spec_self",
    "spec_self": "spec_self",
    # Legacy aliases for smooth migration.
    "wb2": "lb2",
    "wb3": "lb3",
    "wb4": "lb4",
    "lite": "lb2",
    "lite2": "lb2",
    "lite3": "lb3",
    "lite4": "lb4",
}


def overlay_path(*, base_vllm: str | Path | None = None) -> Path:
    """Return the cached isolated vLLM overlay ``runtime/`` path (auto-building if needed)."""
    from loop_behind.overlay.builder import ensure_cached_overlay

    return ensure_cached_overlay(
        base_vllm_dir=Path(base_vllm) if base_vllm is not None else None
    )


def _maybe_disable_flashinfer_sampler_without_nvcc() -> None:
    """Avoid FlashInfer JIT crash on GPU pods that ship CUDA runtime without nvcc."""
    if "VLLM_USE_FLASHINFER_SAMPLER" in os.environ:
        return
    cuda_home = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda")
    if shutil.which("nvcc") is None and not (cuda_home / "bin" / "nvcc").exists():
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"


def activate(
    *,
    mode: str = "lb4",
    prefill_mode: str = "normal",
    sparse: str = "full_attn",
    prefill_chunk: int = 128,
    allow_async: bool = True,
    fused_norms: bool = False,
    share_weights: bool = True,
    base_vllm: str | Path | None = None,
    overlay_runtime: str | Path | None = None,
) -> Path | None:
    """Activate Loop-Behind (``lb2``/``lb3``/``lb4``) or Self-Speculative (``spec-self``) mode.

    For Loop-Behind modes (``lb2``/``lb3``/``lb4``), call **before** ``import vllm``.
    Automatically detects the installed ``vllm`` package and caches a lightweight
    symlink overlay under ``~/.cache/loop-behind/`` without modifying ``site-packages``.

    For ``mode="spec-self"``, configures zero-copy target/draft weight sharing and
    Dory's multi-group hybrid SWA+Full KV proposer (installed immediately when
    ``vllm`` is available, and also registered via ``vllm.general_plugins`` for
    ``vllm serve`` and worker subprocesses). Use :func:`activate_spec_self` to
    also auto-prepare the Loop=1 draft checkpoint and receive ready-to-pass
    ``LLM(...)`` keyword arguments.
    """
    mapped = _MODE_MAP.get(mode.lower())
    if mapped is None:
        raise ValueError(
            f"Unknown mode={mode!r}; expected one of lb2, lb3, lb4, spec-self, off"
        )

    _maybe_disable_flashinfer_sampler_without_nvcc()

    if mapped == "spec_self":
        os.environ.update(
            LOOP_BEHIND_MODE="spec_self",
            LOOP_BEHIND_SHARE_WEIGHTS="1" if share_weights else "0",
            VLLM_USE_V2_MODEL_RUNNER="0",
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
        )
        vllm_spec = importlib.util.find_spec("vllm")
        if vllm_spec is not None and vllm_spec.origin is not None:
            install_spec_self(share_weights=share_weights)
        return None

    if "vllm" in sys.modules:
        raise RuntimeError(
            "loop_behind.activate(mode='lb*') must be called before importing `vllm`"
        )
    if prefill_mode not in ("normal", "wavefront"):
        raise ValueError(
            f"Unknown prefill_mode={prefill_mode!r}; expected 'normal' or 'wavefront'"
        )
    if sparse not in ("none", "rows", "full_attn"):
        raise ValueError(f"Unknown sparse={sparse!r}; expected none, rows, or full_attn")

    runtime = (
        Path(overlay_runtime).resolve()
        if overlay_runtime is not None
        else overlay_path(base_vllm=base_vllm)
    )
    os.environ.update(
        LOOP_BEHIND_MODE=mapped,
        LOOP_BEHIND_PREFILL_MODE=prefill_mode if mapped else "wavefront",
        LOOP_BEHIND_COMPACT="1" if mapped else "0",
        LOOP_BEHIND_SPARSE_MODE=sparse if mapped else "none",
        LOOP_BEHIND_PREFILL_CHUNK=str(prefill_chunk),
        LOOP_BEHIND_ALLOW_ASYNC="1" if allow_async else "0",
        LOOP_BEHIND_FUSED_NORMS="1" if fused_norms else "0",
        LOOP_BEHIND_FIXED_MAXSEQ="1" if mapped else "0",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
    )
    runtime_str = str(runtime)
    if runtime_str not in sys.path:
        sys.path.insert(0, runtime_str)
    importlib.invalidate_caches()
    return runtime


def install_spec_self(*, share_weights: bool = True) -> dict[str, Any]:
    """Install Dory multi-group hybrid KV proposer and optional zero-copy weight sharing."""
    from loop_behind.spec_self.hybrid_proposer import install_hybrid_dory_proposer
    from loop_behind.spec_self.weight_sharing import install_weight_sharing

    shared = install_weight_sharing() if share_weights else {}
    install_hybrid_dory_proposer()
    return shared


def spec_self_llm_kwargs(
    model: str | Path,
    *,
    target_loops: int = 4,
    num_spec_tokens: int = 4,
    draft_model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build ready-to-pass ``vllm.LLM`` kwargs for Dory Self-Speculative Decoding.

    Auto-prepares a zero-copy Loop=1 symlink draft directory under
    ``~/.cache/loop-behind/`` unless ``draft_model_dir`` is provided.
    """
    from loop_behind.overlay.draft_setup import (
        ensure_cached_loop1_draft_model,
        ensure_loop1_draft_model,
    )

    if target_loops < 2:
        raise ValueError(f"target_loops must be >= 2, got {target_loops}")
    if num_spec_tokens < 1:
        raise ValueError(f"num_spec_tokens must be >= 1, got {num_spec_tokens}")

    draft_path = (
        ensure_loop1_draft_model(model, Path(draft_model_dir))
        if draft_model_dir is not None
        else ensure_cached_loop1_draft_model(model)
    )
    return {
        "hf_overrides": {
            "n_recurrent_loops": target_loops,
            "recurrent_kv_cache_mode": "per_loop",
        },
        "speculative_config": {
            "model": str(draft_path),
            "num_speculative_tokens": num_spec_tokens,
            "method": "draft_model",
        },
        "disable_hybrid_kv_cache_manager": False,
        "enable_prefix_caching": False,
    }


def activate_spec_self(
    model: str | Path,
    *,
    target_loops: int = 4,
    num_spec_tokens: int = 4,
    share_weights: bool = True,
    draft_model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """One-call setup for Dory Self-Speculative Decoding (``Loop=1`` draft -> ``Loop=K`` verify).

    Installs zero-copy weight sharing (aliasing all 399 parameters between target
    and draft) plus Dory's multi-group hybrid SWA+Full KV proposer, prepares the
    Loop=1 symlink draft directory, and returns ready-to-pass ``vllm.LLM`` kwargs.
    """
    activate(mode="spec-self", share_weights=share_weights)
    return spec_self_llm_kwargs(
        model,
        target_loops=target_loops,
        num_spec_tokens=num_spec_tokens,
        draft_model_dir=draft_model_dir,
    )
