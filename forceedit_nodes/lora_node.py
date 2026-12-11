"""ForceEdit DSF LoRA loader: ComfyUI's LoRA key mapping, a module-name fallback for diffusers/PEFT LoRAs, and a
mapping report."""
from __future__ import annotations

import logging
import os
import re

import comfy.lora
import comfy.lora_convert
import comfy.utils
import folder_paths
from comfy_api.latest import io

_LORA_MODULE = re.compile(r"^(.+?)\.(?:lora_A|lora_down|lora\.down)\.weight$")
DEFAULT_WEIGHT_NAME = "pytorch_lora_weights.safetensors"


def lora_modules(sd) -> set[str]:
    return {m.group(1) for k in sd if (m := _LORA_MODULE.match(k))}


# Wrappers training scripts put around module names: diffusers' `transformer.`, PEFT's `base_model.model.`.
_WRAPPER_PREFIXES = ("transformer.base_model.model.", "base_model.model.", "transformer.", "diffusion_model.")
# Diffusers block names whose ComfyUI (BFL) counterparts differ, as in flux-3-image-klein.
_BLOCK_RENAMES = (("single_transformer_blocks.", "single_blocks."), ("mode_blocks.", "content_mode_blocks."))


def comfy_module_names(sd) -> dict:
    """Rename LoRA keys to ComfyUI's `diffusion_model.` module names.

    Strips training wrappers, and applies the renames ComfyUI's loaders make: SenseNova's generation
    expert (`language_model.model.` + `*_mot_gen`, see comfy/checkpoint_convert.py) becomes plain names.
    """
    out = {}
    for key, value in sd.items():
        name = next((key[len(p):] for p in _WRAPPER_PREFIXES if key.startswith(p)), key)
        name = name.removeprefix("language_model.model.").removeprefix("fm_modules.").replace("_mot_gen", "")
        for diffusers, comfy_name in _BLOCK_RENAMES:
            if name.startswith(diffusers):
                name = comfy_name + name[len(diffusers):]
        out[f"diffusion_model.{name}"] = value
    return out


def fused_attention_keys(model_sd) -> dict:
    """LoRA keys for attention projections ComfyUI stores fused (as Fibo 2.0 does).

    A `<p>.qkv` weight takes `<p>.to_q/to_k/to_v` (or `<p>.attn.to_q/...` where the block owns the fused
    weight, as flux-3 does) as row slices, a `<p>.to_kv` weight takes `to_k/to_v`, and `<p>.out` /
    `<p>.to_out` / `<p>.attn_out` take the matching `to_out.0`; the same `(key, (dim, offset, size))` form
    ComfyUI's own FLUX mapping uses. Keys are in `comfy_module_names` form.
    """
    key_map = {}
    for k, w in model_sd.items():
        if not (k.startswith("diffusion_model.") and k.endswith(".weight")):
            continue
        path, _, name = k[:-len(".weight")].rpartition(".")
        if name == "qkv":
            d = w.shape[0] // 3
            for i, proj in enumerate(("to_q", "to_k", "to_v")):
                key_map[f"{path}.{proj}"] = (k, (0, i * d, d))
                key_map[f"{path}.attn.{proj}"] = (k, (0, i * d, d))
        elif name == "to_kv":
            d = w.shape[0] // 2
            for i, proj in enumerate(("to_k", "to_v")):
                key_map[f"{path}.{proj}"] = (k, (0, i * d, d))
        elif name in ("out", "to_out"):
            key_map[f"{path}.to_out.0"] = k
        elif name == "attn_out":
            key_map[f"{path}.attn.to_out.0"] = k
    return key_map


def map_lora(model, sd):
    """Patches for `model` from a LoRA state dict: ComfyUI's own key mapping, or failing that the LoRA's
    module names normalized to ComfyUI's (`comfy_module_names`), whichever maps more."""
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    for lora_key, target in fused_attention_keys(model.model.state_dict()).items():
        key_map.setdefault(lora_key, target)
    total = len(lora_modules(sd))
    best = None
    for candidate in (sd, comfy_module_names(sd)):
        patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(candidate), key_map, log_missing=False)
        if best is None or len(patches) > len(best):
            best = patches
        if len(patches) >= total:
            break
    return best, total


def download_lora(source: str) -> str:
    """`owner/repo[/subfolder]` on Hugging Face -> local path under models/loras/forceedit/."""
    from huggingface_hub import hf_hub_download

    parts = source.strip().strip("/").split("/")
    if len(parts) < 2:
        raise ValueError(f"Expected owner/repo[/subfolder], got '{source}'.")
    repo_id, subfolder = "/".join(parts[:2]), "/".join(parts[2:]) or None
    local_dir = os.path.join(folder_paths.get_folder_paths("loras")[0], "forceedit", *parts[:2])
    return hf_hub_download(repo_id, DEFAULT_WEIGHT_NAME, subfolder=subfolder, local_dir=local_dir)


class ForceEditLoraLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ForceEditLoraLoader",
            display_name="ForceEdit DSF LoRA Loader",
            category="ForceEdit",
            description=(
                "Apply a ForceEdit Debiased Self-Forcing LoRA. Pick a file from models/loras, or give a Hugging Face "
                "source such as ming0531/ForceEdit/flux2_klein_9b to download it there once. Logs how many LoRA "
                "modules mapped onto the model."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=["none"] + folder_paths.get_filename_list("loras"), default="none"),
                io.String.Input("hf_source", default="", tooltip="owner/repo[/subfolder]; overrides lora_name when set."),
                io.Float.Input("strength", default=0.75, min=-10.0, max=10.0, step=0.01,
                               tooltip="ForceEdit's default fuse scale is 0.75."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, lora_name, hf_source, strength) -> io.NodeOutput:
        if hf_source.strip():
            path = download_lora(hf_source)
        elif lora_name != "none":
            path = folder_paths.get_full_path_or_raise("loras", lora_name)
        else:
            raise ValueError("Choose a lora_name or set hf_source.")
        patches, total = map_lora(model, comfy.utils.load_torch_file(path, safe_load=True))
        if len(patches) < total:
            logging.warning("ForceEdit LoRA: %d of %d modules in %s did not map onto this model.",
                            total - len(patches), total, os.path.basename(path))
        else:
            logging.info("ForceEdit LoRA: all %d modules of %s mapped.", total, os.path.basename(path))
        patched = model.clone()
        patched.add_patches(patches, strength)
        return io.NodeOutput(patched)
