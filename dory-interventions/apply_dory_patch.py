"""Add Dory support to the pinned vLLM installation."""

import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


def main() -> None:
    commit = "ffd46bfab"
    try:
        dist = distribution("vllm")
    except PackageNotFoundError:
        raise SystemExit("Install the vLLM wheel listed in README.md first.") from None
    version_file = Path(dist.locate_file("vllm/_version.py"))
    if (
        dist.version != "0.26.0"
        or not version_file.is_file()
        or commit not in version_file.read_text()
    ):
        raise SystemExit(f"This patch requires vLLM 0.26.0 from {commit}; see README.md.")
    if shutil.which("patch") is None:
        raise SystemExit("Install the patch command first.")

    patch = Path(__file__).with_name("dory-support.patch").resolve()
    args = ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch)]
    site = Path(dist.locate_file(""))
    if (site / "vllm/model_executor/models/dory.py").is_file():
        applied = subprocess.run(
            [*args, "--force", "--reverse", "--dry-run"], cwd=site, capture_output=True
        )
        if applied.returncode == 0:
            print("Dory support is already installed.")
            return
    check = subprocess.run([*args, "--forward", "--dry-run"], cwd=site)
    if check.returncode:
        raise SystemExit("The Dory patch did not apply. Use a clean installation of the pinned wheel.")
    subprocess.run([*args, "--forward"], cwd=site, check=True)


if __name__ == "__main__":
    main()
