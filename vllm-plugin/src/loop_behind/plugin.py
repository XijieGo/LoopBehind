"""Polite vLLM general plugin for ``loop-behind``.

Registered via ``[project.entry-points."vllm.general_plugins"]`` so that
``vllm serve`` and standalone Python scripts can enable Self-Speculative
Decoding (``LOOP_BEHIND_MODE=spec_self``) with zero boilerplate.

When ``LOOP_BEHIND_MODE`` is unset or ``off``, this plugin is a complete no-op
and never alters unrelated vLLM models or workflows.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("loop_behind.plugin")

_SPEC_ALIASES = frozenset({"spec", "spec-self", "spec_self"})
_LB_ALIASES = frozenset({"lb2", "lb3", "lb4", "wb2", "wb3", "wb4", "lite", "lite2", "lite3", "lite4"})


def register() -> None:
    """vLLM general-plugin entrypoint invoked automatically on ``import vllm``."""
    raw = (os.environ.get("LOOP_BEHIND_MODE") or "").strip().lower()
    if not raw or raw in ("off", "none"):
        return

    if raw in _SPEC_ALIASES:
        share_weights = os.environ.get("LOOP_BEHIND_SHARE_WEIGHTS", "1") != "0"
        from loop_behind.spec_self.hybrid_proposer import install_hybrid_dory_proposer
        from loop_behind.spec_self.weight_sharing import install_weight_sharing

        if share_weights:
            install_weight_sharing()
        install_hybrid_dory_proposer()
        logger.info(
            "loop-behind plugin activated self-speculative mode (share_weights=%s)",
            share_weights,
        )
        return

    if raw in _LB_ALIASES:
        try:
            import vllm.lb_state as lb_state  # type: ignore[import-not-found]
        except ImportError:
            logger.warning(
                "LOOP_BEHIND_MODE=%s is set, but the Loop-Behind vLLM overlay is not on "
                "PYTHONPATH. Call `loop_behind.activate(mode=%r)` before importing vllm, or "
                "prepend `PYTHONPATH=$(loop-behind overlay-path):$PYTHONPATH` for `vllm serve`.",
                raw,
                raw,
            )
            return
        logger.info(
            "loop-behind overlay active: mode=%s width=%d prefill=%s sparse=%s",
            lb_state.mode,
            lb_state.width,
            lb_state.prefill_mode,
            lb_state.sparse_mode,
        )
