"""Create an isolated Loop=1 draft checkpoint directory symlinking Dory weights."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _resolve_model_dir(model: str | Path) -> Path:
    p = Path(model)
    if p.is_dir():
        return p.resolve()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise FileNotFoundError(
            f"Model directory {model!r} does not exist locally and huggingface_hub is not installed"
        ) from exc
    return Path(snapshot_download(str(model))).resolve()


def ensure_loop1_draft_model(model_path: str | Path, dest_dir: Path) -> Path:
    """Create or refresh a zero-copy Loop=1 symlink draft directory for ``model_path``."""
    resolved_model = _resolve_model_dir(model_path)
    dest_dir = dest_dir.resolve()
    config_out = dest_dir / "config.json"

    dest_dir.mkdir(parents=True, exist_ok=True)
    for item in resolved_model.iterdir():
        if item.name == "config.json":
            continue
        link = dest_dir / item.name
        if link.is_symlink():
            if link.resolve() == item.resolve():
                continue
            link.unlink()
        elif link.exists():
            continue
        link.symlink_to(item.resolve(), target_is_directory=item.is_dir())

    cfg = json.loads((resolved_model / "config.json").read_text(encoding="utf-8"))
    cfg["n_recurrent_loops"] = 1
    cfg["recurrent_kv_cache_mode"] = "per_loop"
    desired = json.dumps(cfg, indent=2) + "\n"
    if not config_out.exists() or config_out.read_text(encoding="utf-8") != desired:
        config_out.write_text(desired, encoding="utf-8")
    return dest_dir


def ensure_cached_loop1_draft_model(
    model_path: str | Path, *, cache_dir: Path | None = None
) -> Path:
    """Auto-prepare and cache a Loop=1 draft symlink directory under ``~/.cache/loop-behind/``."""
    from loop_behind.overlay.builder import default_cache_root

    resolved_model = _resolve_model_dir(model_path)
    tag = hashlib.sha256(str(resolved_model).encode("utf-8")).hexdigest()[:12]
    root = cache_dir.resolve() if cache_dir is not None else default_cache_root()
    return ensure_loop1_draft_model(resolved_model, root / f"draft_loop1_{tag}")
