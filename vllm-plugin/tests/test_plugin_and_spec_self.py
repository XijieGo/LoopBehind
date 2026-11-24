"""Unit tests for vLLM plugin registration, spec-self API, and draft setup."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

import loop_behind
from loop_behind import plugin
from loop_behind.overlay.draft_setup import ensure_loop1_draft_model


class TestPluginAndSpecSelf(unittest.TestCase):
    def test_plugin_is_noop_when_env_unset_or_off(self) -> None:
        prev = os.environ.pop("LOOP_BEHIND_MODE", None)
        try:
            # Must not raise or import vllm when unset or off.
            plugin.register()
            os.environ["LOOP_BEHIND_MODE"] = "off"
            plugin.register()
            os.environ["LOOP_BEHIND_MODE"] = "none"
            plugin.register()
        finally:
            if prev is not None:
                os.environ["LOOP_BEHIND_MODE"] = prev
            else:
                os.environ.pop("LOOP_BEHIND_MODE", None)

    def test_activate_spec_self_builds_loop1_draft_and_kwargs(self) -> None:
        prev_mode = os.environ.get("LOOP_BEHIND_MODE")
        prev_share = os.environ.get("LOOP_BEHIND_SHARE_WEIGHTS")
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                model_dir = root / "dory_mock"
                model_dir.mkdir()
                (model_dir / "weights.safetensors").write_bytes(b"fake-weights")
                (model_dir / "config.json").write_text(
                    json.dumps(
                        {
                            "model_type": "dory",
                            "n_recurrent_loops": 4,
                            "recurrent_kv_cache_mode": "last_loop",
                        }
                    ),
                    encoding="utf-8",
                )
                draft_dir = root / "draft_l1"
                kwargs = loop_behind.activate_spec_self(
                    model_dir,
                    target_loops=4,
                    num_spec_tokens=4,
                    share_weights=True,
                    draft_model_dir=draft_dir,
                )
                self.assertEqual(os.environ.get("LOOP_BEHIND_MODE"), "spec_self")
                self.assertEqual(os.environ.get("LOOP_BEHIND_SHARE_WEIGHTS"), "1")
                self.assertEqual(
                    kwargs["hf_overrides"],
                    {"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "per_loop"},
                )
                self.assertEqual(kwargs["speculative_config"]["method"], "draft_model")
                self.assertEqual(kwargs["speculative_config"]["num_speculative_tokens"], 4)
                self.assertFalse(kwargs["disable_hybrid_kv_cache_manager"])

                draft_cfg = json.loads((draft_dir / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(draft_cfg["n_recurrent_loops"], 1)
                self.assertEqual(draft_cfg["recurrent_kv_cache_mode"], "per_loop")
                self.assertTrue((draft_dir / "weights.safetensors").is_symlink())
                # Idempotent refresh does not fail.
                ensure_loop1_draft_model(model_dir, draft_dir)
        finally:
            if prev_mode is None:
                os.environ.pop("LOOP_BEHIND_MODE", None)
            else:
                os.environ["LOOP_BEHIND_MODE"] = prev_mode
            if prev_share is None:
                os.environ.pop("LOOP_BEHIND_SHARE_WEIGHTS", None)
            else:
                os.environ["LOOP_BEHIND_SHARE_WEIGHTS"] = prev_share


if __name__ == "__main__":
    unittest.main()
