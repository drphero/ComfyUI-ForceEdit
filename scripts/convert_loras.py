"""Convert ForceEdit's DSF LoRAs (diffusers/PEFT key names) into LoRA files ComfyUI's stock loader reads.

The output has one `diffusion_model.<layer>.lora_A.weight` / `.lora_B.weight` pair per ComfyUI layer, so
"LoraLoaderModelOnly" applies it with no custom node. Where ComfyUI fuses projections the LoRA trained
separately (to_q/to_k/to_v into one qkv weight), the pieces are stacked into one LoRA of higher rank: A is
their A matrices concatenated and B is block-diagonal, so B @ A is exactly the original updates, each at its
own rows. Scales from `.alpha` keys are folded into B; the weights are otherwise unchanged (no strength is
baked in), so the recommended strength is the one ForceEdit gives.

Runs on CPU in a ComfyUI environment without model weights: each backbone's layer layout comes from its
checkpoint's safetensors header (a local file in ComfyUI's model folders, else read from Hugging Face).
Every conversion is checked: the weight updates ComfyUI's stock loader computes from the converted file must
equal those from the original LoRA as ComfyUI-ForceEdit's loader mapped it.

    python scripts/convert_loras.py --comfyui /path/to/ComfyUI --out ./forceedit-comfyui [backbone ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass

SOURCE_REPO = "ming0531/ForceEdit"
SOURCE_FILE = "pytorch_lora_weights.safetensors"


@dataclass(frozen=True)
class Backbone:
    subfolder: str  # in SOURCE_REPO
    base_model: str
    strength: float  # ForceEdit's recommended LoRA scale
    checkpoints: tuple  # (filename, repo, path in repo) tried in order; local files by filename first

    @property
    def output_name(self) -> str:
        return f"forceedit_{self.subfolder}.safetensors"


_SENSENOVA = (("sensenova_u1.6_8b_mot_int8_convrot.safetensors", "Comfy-Org/SenseNova-U1",
               "checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors"),)
BACKBONES = {b.subfolder: b for b in (
    Backbone("flux2_klein_4b", "black-forest-labs/FLUX.2-klein-4B", 0.75, (
        ("flux-2-klein-4b-fp8.safetensors", "black-forest-labs/FLUX.2-klein-4b-fp8", "flux-2-klein-4b-fp8.safetensors"),
        ("flux-2-klein-4b.safetensors", "Comfy-Org/flux2-klein", "split_files/diffusion_models/flux-2-klein-4b.safetensors"))),
    Backbone("flux2_klein_9b", "black-forest-labs/FLUX.2-klein-9B", 0.75, (
        ("flux-2-klein-9b-fp8.safetensors", "black-forest-labs/FLUX.2-klein-9b-fp8", "flux-2-klein-9b-fp8.safetensors"),
        # Same architecture as the distilled 9B, and not gated.
        ("flux-2-klein-base-9b_int8_convrot.safetensors", "Comfy-Org/UltraTex",
         "diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors"))),
    Backbone("flux1_kontext_dev", "black-forest-labs/FLUX.1-Kontext-dev", 1.0, (
        ("flux1-dev-kontext_fp8_scaled.safetensors", "Comfy-Org/flux1-kontext-dev_ComfyUI",
         "split_files/diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors"),)),
    Backbone("flux3_image_klein", "black-forest-labs/flux-3-image-klein", 1.0, (
        ("flux3-image-klein-int8-convrot.safetensors", "black-forest-labs/flux-3-image-klein-comfy",
         "diffusion_models/flux3-image-klein-int8-convrot.safetensors"),)),
    Backbone("fibo_20_edit_turbo", "briaai/Fibo-2.0-edit-turbo", 1.0, (
        ("fibo2_edit_turbo_int8_convrot.safetensors", "Comfy-Org/Fibo-2.0",
         "diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors"),)),
    Backbone("qwen_image_edit_2511", "Qwen/Qwen-Image-Edit-2511", 0.75, (
        ("qwen_image_edit_2511_fp8mixed.safetensors", "Comfy-Org/Qwen-Image-Edit_ComfyUI",
         "split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors"),)),
    Backbone("qwen_image_21_turbo", "Qwen/Qwen-Image-2.1-Turbo", 1.0, (
        ("qwen_image_2.1_turbo_int8_convrot.safetensors", "Comfy-Org/Qwen-Image-2.1",
         "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors"),)),
    Backbone("joyai_image_edit", "jdopensource/JoyAI-Image-Edit-Diffusers", 1.0, (
        ("joyai_image_edit_int8_convrot.safetensors", "Comfy-Org/JoyAI-Image-Edit",
         "diffusion_models/joyai_image_edit_int8_convrot.safetensors"),)),
    # U1.5 shares U1.6's architecture; ComfyUI loads both as SenseNovaU15.
    Backbone("sensenova_u15_8b", "sensenova/SenseNova-U1.5-8B-MoT", 1.0, _SENSENOVA),
    Backbone("sensenova_u16_8b", "sensenova/SenseNova-U1.6-8B-MoT", 1.0, _SENSENOVA),
)}

# --- LoRA key mapping (as ComfyUI-ForceEdit's loader did it) ---------------------------------------------------

_LORA_MODULE = re.compile(r"^(.+?)\.(?:lora_A|lora_down|lora\.down)\.weight$")
# Wrappers training scripts put around module names: diffusers' `transformer.`, PEFT's `base_model.model.`.
_WRAPPER_PREFIXES = ("transformer.base_model.model.", "base_model.model.", "transformer.", "diffusion_model.")
# Diffusers block names whose ComfyUI (BFL) counterparts differ, as in flux-3-image-klein.
_BLOCK_RENAMES = (("single_transformer_blocks.", "single_blocks."), ("mode_blocks.", "content_mode_blocks."))


def lora_modules(sd) -> set[str]:
    return {m.group(1) for k in sd if (m := _LORA_MODULE.match(k))}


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
    """Patches for `model` (a ComfyUI BaseModel) from a LoRA state dict: ComfyUI's own key mapping, or failing
    that the LoRA's module names normalized to ComfyUI's (`comfy_module_names`), whichever maps more."""
    import comfy.lora
    import comfy.lora_convert

    key_map = comfy.lora.model_lora_keys_unet(model, {})
    for lora_key, target in fused_attention_keys(model.state_dict()).items():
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


def stock_patches(model, sd):
    """Patches exactly as ComfyUI's LoraLoaderModelOnly computes them (comfy.sd.load_lora_for_models)."""
    import comfy.lora
    import comfy.lora_convert

    key_map = comfy.lora.model_lora_keys_unet(model, {})
    return comfy.lora.load_lora(comfy.lora_convert.convert_lora(sd), key_map, log_missing=False)


# --- Conversion -----------------------------------------------------------------------------------------------

def _split_target(target):
    if isinstance(target, str):
        return target, None
    if len(target) != 2:
        raise ValueError(f"Patch target {target!r} carries a function; not convertible.")
    return target[0], target[1]


def _up_down(adapter):
    import torch

    if type(adapter).__name__ != "LoRAAdapter":
        raise ValueError(f"Only plain LoRA patches convert, got {type(adapter).__name__}.")
    up, down, alpha, mid, dora_scale, reshape = adapter.weights
    if mid is not None or dora_scale is not None or reshape is not None:
        raise ValueError("LoCon mid weights, DoRA and reshapes are not supported.")
    up, down = up.float(), down.float()
    scale = 1.0 if alpha is None else float(alpha) / down.shape[0]
    return up * scale, down


def fuse_patches(patches, model_sd, dtype=None):
    """One lora_A/lora_B pair per target weight: row-slice patches on the same weight are stacked into one
    LoRA whose B is block-diagonal, which gives the same B @ A as the pieces."""
    import torch

    by_weight = {}
    for target, adapter in patches.items():
        key, offset = _split_target(target)
        by_weight.setdefault(key, []).append((offset, *_up_down(adapter)))
    out = {}
    for key, pieces in sorted(by_weight.items()):
        out_rows = model_sd[key].shape[0]
        if len(pieces) == 1 and pieces[0][0] is None:
            _, up, down = pieces[0]
        else:
            if any(offset is None or offset[0] != 0 for offset, _, _ in pieces):
                raise ValueError(f"{key}: a whole-weight patch mixed with slices, or slices off dim 0.")
            rank = sum(down.shape[0] for _, _, down in pieces)
            up = torch.zeros(out_rows, rank)
            downs, col = [], 0
            for (_, start, size), piece_up, piece_down in sorted(pieces, key=lambda p: p[0][1]):
                r = piece_down.shape[0]
                up[start:start + size, col:col + r] = piece_up
                downs.append(piece_down)
                col += r
            down = torch.cat(downs)
        name = key[:-len(".weight")]
        out[f"{name}.lora_B.weight"] = up.to(dtype or torch.bfloat16).contiguous()
        out[f"{name}.lora_A.weight"] = down.to(dtype or torch.bfloat16).contiguous()
    return out


def _by_weight(patches):
    grouped = {}
    for target, adapter in patches.items():
        key, offset = _split_target(target)
        grouped.setdefault(key, []).append((1.0, adapter, 1.0, offset, None))
    return grouped


def compare(original, converted, model_sd):
    """Largest difference between the two LoRAs' weight updates (at strength 1, computed by ComfyUI's own
    calculate_weight, one weight at a time), relative to the largest update."""
    import torch
    import comfy.lora

    a, b = _by_weight(original), _by_weight(converted)
    if set(a) != set(b):
        raise AssertionError(f"Converted LoRA touches different weights: only original {sorted(set(a) - set(b))[:5]}, "
                             f"only converted {sorted(set(b) - set(a))[:5]}")
    worst = peak = 0.0
    for key in a:
        shape = model_sd[key].shape
        da = comfy.lora.calculate_weight(a[key], torch.zeros(shape), key)
        db = comfy.lora.calculate_weight(b[key], torch.zeros(shape), key)
        worst = max(worst, (da - db).abs().max().item())
        peak = max(peak, da.abs().max().item())
    return worst / peak


# --- Backbone layouts from checkpoint headers ------------------------------------------------------------------

_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "I8": "int8", "U8": "uint8",
           "I16": "int16", "I32": "int32", "I64": "int64", "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
           "BOOL": "bool"}
# Quantization side tensors; the model is rebuilt unquantized, which keeps every layer's name and shape.
_QUANT_SUFFIXES = (".comfy_quant", ".weight_scale", ".weight_scale_2", ".input_scale", ".scale_weight",
                   ".scale_input")


def _local_checkpoint(filename):
    import folder_paths

    for folder in ("diffusion_models", "checkpoints"):
        path = folder_paths.get_full_path(folder, filename)
        if path:
            return path
    return None


def checkpoint_header(backbone: Backbone):
    """({tensor name: (shape, safetensors dtype)}, where it came from) for the first checkpoint found."""
    from huggingface_hub import HfApi

    errors = []
    for filename, repo, repo_path in backbone.checkpoints:
        path = _local_checkpoint(filename)
        if path:
            from safetensors import safe_open

            with safe_open(path, "pt") as f:
                return {k: (tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype()) for k in f.keys()}, path
        try:
            tensors = HfApi().parse_safetensors_file_metadata(repo, repo_path).tensors
        except Exception as e:  # gated or missing: try the next source
            errors.append(f"{repo}/{repo_path}: {e.__class__.__name__}: {str(e).splitlines()[0][:200]}")
            continue
        return {k: (tuple(t.shape), t.dtype) for k, t in tensors.items()}, f"hf://{repo}/{repo_path}"
    raise RuntimeError(f"No checkpoint header for {backbone.subfolder}: " + "; ".join(errors))


def model_from_header(header):
    """The ComfyUI BaseModel for a checkpoint, built on the meta device from its header (no weights loaded),
    following comfy.sd's checkpoint conversion and diffusion-model detection."""
    import torch
    import comfy.checkpoint_convert
    import comfy.utils
    from comfy import model_detection

    sd = {}
    for k, (shape, dtype) in header.items():
        if k.endswith(_QUANT_SUFFIXES) or k.endswith("scaled_fp8"):
            continue
        dt = getattr(torch, _DTYPES.get(dtype, "bfloat16"))
        sd[k] = torch.empty(shape, dtype=torch.bfloat16 if not dt.is_floating_point or dt.itemsize == 1 else dt,
                            device="meta")
    sd = comfy.checkpoint_convert.convert_checkpoint(sd)
    prefix = model_detection.unet_prefix_from_state_dict(sd)
    stripped = comfy.utils.state_dict_prefix_replace(sd, {prefix: ""}, filter_keys=True)
    sd = stripped or sd
    config = model_detection.model_config_from_unet(sd, "")
    if config is None:
        raise RuntimeError("ComfyUI did not recognize this checkpoint's architecture.")
    config.set_inference_dtype(torch.bfloat16, None)
    return config.get_model(sd, "", device="meta")


# --- Main -----------------------------------------------------------------------------------------------------

def source_revision(revision):
    from huggingface_hub import HfApi

    return HfApi().model_info(SOURCE_REPO, revision=revision).sha


def convert(backbone: Backbone, revision: str, out_dir: str) -> dict:
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file

    header, header_source = checkpoint_header(backbone)
    model = model_from_header(header)
    model_sd = model.state_dict()
    path = hf_hub_download(SOURCE_REPO, SOURCE_FILE, subfolder=backbone.subfolder, revision=revision)
    original_sd = load_file(path)

    original, total = map_lora(model, original_sd)
    if len(original) < total:
        raise RuntimeError(f"{backbone.subfolder}: only {len(original)} of {total} LoRA modules map onto "
                           f"{type(model).__name__}.")
    converted_sd = fuse_patches(original, model_sd)
    converted = stock_patches(model, converted_sd)
    if len(converted) != len(converted_sd) // 2:
        raise RuntimeError(f"{backbone.subfolder}: ComfyUI's loader mapped {len(converted)} of "
                           f"{len(converted_sd) // 2} converted layers.")
    error = compare(original, converted, model_sd)
    if error > 1e-2:
        raise AssertionError(f"{backbone.subfolder}: converted updates differ by {error:.2e} of the peak update.")

    metadata = {
        "forceedit.source": f"https://huggingface.co/{SOURCE_REPO}/blob/{revision}/{backbone.subfolder}/{SOURCE_FILE}",
        "forceedit.source_revision": revision,
        "forceedit.base_model": backbone.base_model,
        "forceedit.comfyui_model": type(model).__name__,
        "forceedit.recommended_strength": str(backbone.strength),
        "forceedit.converted_by": "ComfyUI-ForceEdit scripts/convert_loras.py",
    }
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, backbone.output_name)
    save_file(converted_sd, out_path, metadata=metadata)
    ranks = sorted({v.shape[0] for k, v in converted_sd.items() if k.endswith("lora_A.weight")})
    return {
        "backbone": backbone.subfolder, "file": backbone.output_name, "comfyui_model": type(model).__name__,
        "layout_from": header_source, "lora_modules": total, "comfyui_layers": len(converted_sd) // 2,
        "ranks": ranks, "relative_error": error, "bytes": os.path.getsize(out_path),
        "original_dtype": str(next(iter(original_sd.values())).dtype).removeprefix("torch."),
        "strength": backbone.strength,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("backbones", nargs="*", help=f"default: all of {', '.join(BACKBONES)}")
    parser.add_argument("--comfyui", required=True, help="ComfyUI checkout (its model folders are searched too)")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--revision", default="main", help=f"{SOURCE_REPO} revision to convert")
    args = parser.parse_args(argv)

    sys.path.insert(0, os.path.abspath(args.comfyui))
    os.chdir(args.comfyui)
    names = args.backbones or list(BACKBONES)
    unknown = [n for n in names if n not in BACKBONES]
    if unknown:
        parser.error(f"unknown backbone(s): {', '.join(unknown)}")
    revision = source_revision(args.revision)
    print(f"{SOURCE_REPO} @ {revision}")
    results, failed = [], []
    for name in names:
        try:
            result = convert(BACKBONES[name], revision, args.out)
        except Exception as e:
            failed.append(name)
            print(f"{name}: FAILED: {e.__class__.__name__}: {e}", file=sys.stderr)
            continue
        results.append(result)
        print(json.dumps(result), flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "conversion_report.json"), "w") as f:
        json.dump({"source": SOURCE_REPO, "revision": revision, "results": results}, f, indent=2)
    if failed:
        sys.exit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
