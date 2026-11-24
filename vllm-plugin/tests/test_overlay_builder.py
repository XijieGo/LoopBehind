"""Tests for relocatable overlay symlink construction and patch helpers."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from loop_behind.overlay.patches import _sub_once


class TestOverlayPatches(unittest.TestCase):
    def test_sub_once_literal_preserves_regex_backslashes(self) -> None:
        src = "def foo():\n    return 1\n"
        repl = '    m = re.search(r"\\.layers\\.(\\d+)\\.", name)\n'
        out = _sub_once(src, r"^    return 1\n", repl, label="test_literal", expand=False)
        self.assertIn(r'r"\.layers\.(\d+)\."', out)
        compile(out, "test_literal.py", "exec")

    def test_sub_once_rejects_missing_or_duplicate_anchor(self) -> None:
        with self.assertRaises(RuntimeError):
            _sub_once("a = 1\n", r"b = 2", "b = 3", label="missing")
        with self.assertRaises(RuntimeError):
            _sub_once("a = 1\na = 1\n", r"^a = 1$", "a = 2", label="duplicate")

    def test_relative_symlink_survives_directory_rename(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tmp = root / ".tmp_overlay"
            ov = tmp / "overrides" / "vllm"
            rt = tmp / "runtime" / "vllm"
            ov.mkdir(parents=True)
            rt.mkdir(parents=True)
            (ov / "lb_state.py").write_text("width = 4\n", encoding="utf-8")
            (rt / "lb_state.py").symlink_to(os.path.relpath(ov / "lb_state.py", rt))

            dest = root / "overlay_final"
            tmp.rename(dest)
            linked = dest / "runtime" / "vllm" / "lb_state.py"
            self.assertTrue(linked.exists())
            self.assertEqual(linked.read_text(encoding="utf-8"), "width = 4\n")


if __name__ == "__main__":
    unittest.main()
