"""Make the node pack importable as `forceedit_nodes`, and ComfyUI too when it can be found.

ComfyUI-dependent tests look for ComfyUI at $COMFYUI_PATH, or two levels up when this repo sits in
ComfyUI/custom_nodes, and are skipped when it isn't there.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

_candidates = [os.environ.get("COMFYUI_PATH"), str(REPO.parent.parent)]
COMFYUI = next((p for p in _candidates if p and (Path(p) / "comfy_api").is_dir()), None)
if COMFYUI:
    sys.path.insert(1, COMFYUI)
