#!/usr/bin/env python3
"""Re-copy ForceEdit's PAB modules into forceedit_nodes/vendor/forceedit.

Usage: python scripts/sync_vendor.py /path/to/ForceEdit
"""
import shutil
import subprocess
import sys
from pathlib import Path

FILES = ("config.py", "pab.py", "image_ops.py")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1]).resolve()
    dst = Path(__file__).resolve().parent.parent / "forceedit_nodes" / "vendor" / "forceedit"
    for name in FILES:
        shutil.copy2(src / "forceedit" / name, dst / name)
    commit = subprocess.run(
        ["git", "-C", str(src), "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    (dst / "VENDORED_FROM").write_text(commit + "\n")
    print(f"Copied {', '.join(FILES)} from {src} @ {commit}")


if __name__ == "__main__":
    main()
