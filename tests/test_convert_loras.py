"""scripts/convert_loras.py: key mapping onto ComfyUI layers, and stacking split projections into one LoRA."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from conftest import COMFYUI

pytestmark = pytest.mark.skipif(COMFYUI is None, reason="set COMFYUI_PATH to a ComfyUI checkout")

if COMFYUI:
    import comfy.lora

    _spec = importlib.util.spec_from_file_location(
        "convert_loras", Path(__file__).resolve().parent.parent / "scripts" / "convert_loras.py")
    convert_loras = sys.modules["convert_loras"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(convert_loras)


class StubModel:
    """Stands in for a ComfyUI BaseModel: a state dict and a model_config ComfyUI's key mapping can read."""

    def __init__(self, model_sd):
        self._sd = model_sd
        self.model_config = type("Config", (), {"unet_config": {}})()

    def state_dict(self):
        return self._sd


def generic_keys(model_sd):
    return lambda model, key_map: {k[:-len(".weight")]: k for k in model_sd}


def lora_pair(sd, module, rank, in_dim, out_dim):
    sd[f"{module}.lora_A.weight"] = torch.randn(rank, in_dim)
    sd[f"{module}.lora_B.weight"] = torch.randn(out_dim, rank)


def test_lora_falls_back_to_the_diffusers_transformer_prefix(monkeypatch):
    model_sd = {"diffusion_model.blocks.0.attn.weight": torch.zeros(16, 16)}
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet", generic_keys(model_sd))
    sd = {}
    lora_pair(sd, "transformer.blocks.0.attn", 4, 16, 16)
    patches, total = convert_loras.map_lora(StubModel(model_sd), sd)
    assert total == 1 and list(patches) == ["diffusion_model.blocks.0.attn.weight"]
    assert "transformer.blocks.0.attn.lora_A.weight" in sd, "caller's state dict untouched"


def test_lora_maps_split_projections_onto_fused_attention_weights(monkeypatch):
    """Fibo 2.0 in ComfyUI fuses q/k/v (and the perceiver's k/v); a diffusers LoRA must land on row slices."""
    d = 8
    model_sd = {
        "diffusion_model.layers.0.attention.qkv.weight": torch.zeros(3 * d, d),
        "diffusion_model.layers.0.attention.out.weight": torch.zeros(d, d),
        "diffusion_model.perceiver.layers.0.self_attention.to_kv.weight": torch.zeros(2 * d, d),
        "diffusion_model.perceiver.layers.0.self_attention.to_q.weight": torch.zeros(d, d),
        "diffusion_model.x_embedder.weight": torch.zeros(d, d),  # top-level weights have no parent module
    }
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet", generic_keys(model_sd))
    sd = {}
    for mod in ("layers.0.attention.to_q", "layers.0.attention.to_k", "layers.0.attention.to_v",
                "layers.0.attention.to_out.0", "perceiver.layers.0.self_attention.to_q",
                "perceiver.layers.0.self_attention.to_k", "perceiver.layers.0.self_attention.to_v"):
        lora_pair(sd, f"transformer.{mod}", 2, d, d)
    patches, total = convert_loras.map_lora(StubModel(model_sd), sd)
    assert total == 7 and len(patches) == 7
    qkv = "diffusion_model.layers.0.attention.qkv.weight"
    kv = "diffusion_model.perceiver.layers.0.self_attention.to_kv.weight"
    assert {(qkv, (0, 0, d)), (qkv, (0, d, d)), (qkv, (0, 2 * d, d)), (kv, (0, 0, d)), (kv, (0, d, d))} <= set(patches)
    assert "diffusion_model.layers.0.attention.out.weight" in patches


def test_lora_names_from_peft_and_sensenova_training_map_onto_comfy_modules(monkeypatch):
    model_sd = {
        "diffusion_model.double_blocks.0.attn.img_attn_qkv.weight": torch.zeros(24, 8),  # JoyAI, unfused name
        "diffusion_model.layers.0.self_attn.q_proj.weight": torch.zeros(8, 8),  # SenseNova generation expert
        "diffusion_model.layers.0.mlp.gate_proj.weight": torch.zeros(8, 8),
    }
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet", generic_keys(model_sd))
    sd = {}
    for mod, out in (("transformer.base_model.model.double_blocks.0.attn.img_attn_qkv", 24),
                     ("layers.0.self_attn.q_proj_mot_gen", 8), ("layers.0.mlp_mot_gen.gate_proj", 8)):
        lora_pair(sd, mod, 2, 8, out)
    patches, total = convert_loras.map_lora(StubModel(model_sd), sd)
    assert total == 3 and set(patches) == set(model_sd)


def test_lora_maps_diffusers_flux3_names_onto_bfl_blocks(monkeypatch):
    d = 8
    model_sd = {
        "diffusion_model.content_mode_blocks.image.0.qkv.weight": torch.zeros(3 * d, d),
        "diffusion_model.content_mode_blocks.image.0.attn_out.weight": torch.zeros(d, d),
        "diffusion_model.single_blocks.0.qkv.weight": torch.zeros(3 * d, d),
        "diffusion_model.txt_mode_blocks.0.attn_out.weight": torch.zeros(d, d),
    }
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet", generic_keys(model_sd))
    sd = {}
    for mod in ("mode_blocks.image.0.attn.to_q", "mode_blocks.image.0.attn.to_k", "mode_blocks.image.0.attn.to_v",
                "mode_blocks.image.0.attn.to_out.0", "single_transformer_blocks.0.attn.to_v",
                "txt_mode_blocks.0.attn.to_out.0"):
        lora_pair(sd, f"transformer.{mod}", 2, d, d)
    patches, total = convert_loras.map_lora(StubModel(model_sd), sd)
    qkv = "diffusion_model.content_mode_blocks.image.0.qkv.weight"
    assert total == 6 and len(patches) == 6
    assert {(qkv, (0, 0, d)), (qkv, (0, d, d)), (qkv, (0, 2 * d, d)),
            ("diffusion_model.single_blocks.0.qkv.weight", (0, 2 * d, d))} <= set(patches)
    assert "diffusion_model.txt_mode_blocks.0.attn_out.weight" in patches, "txt_mode_blocks is not a mode_blocks rename"


def test_stacked_lora_gives_the_same_updates_through_comfys_stock_loader(monkeypatch):
    """Slices of a fused weight (including a partial one, as a q-only LoRA on qkv) become one LoRA with a
    block-diagonal B; ComfyUI's unpatched key mapping must load it, and the updates must match exactly."""
    d = 8
    model_sd = {
        "diffusion_model.blocks.0.qkv.weight": torch.zeros(3 * d, d),
        "diffusion_model.blocks.0.out.weight": torch.zeros(d, d),
        "diffusion_model.single.0.qkv.weight": torch.zeros(3 * d, d),
    }
    model = StubModel(model_sd)
    sd = {}
    for proj in ("to_q", "to_k", "to_v"):
        lora_pair(sd, f"transformer.blocks.0.{proj}", 4, d, d)
    lora_pair(sd, "transformer.blocks.0.to_out.0", 4, d, d)
    lora_pair(sd, "transformer.single.0.to_v", 4, d, d)
    sd["transformer.blocks.0.to_out.0.alpha"] = torch.tensor(2.0)  # scale 2/4, folded into B
    with monkeypatch.context() as m:
        m.setattr(comfy.lora, "model_lora_keys_unet", generic_keys(model_sd))
        original, total = convert_loras.map_lora(model, sd)
    assert len(original) == total == 5

    converted_sd = convert_loras.fuse_patches(original, model_sd, dtype=torch.float32)
    assert converted_sd["diffusion_model.blocks.0.qkv.lora_A.weight"].shape == (12, d)
    assert converted_sd["diffusion_model.blocks.0.qkv.lora_B.weight"].shape == (3 * d, 12)
    assert converted_sd["diffusion_model.single.0.qkv.lora_B.weight"][:2 * d].abs().sum() == 0

    converted = convert_loras.stock_patches(model, converted_sd)  # real model_lora_keys_unet
    assert set(converted) == set(model_sd)
    assert convert_loras.compare(original, converted, model_sd) < 1e-6


def test_every_backbone_has_a_layout_source_and_strength():
    for name, backbone in convert_loras.BACKBONES.items():
        assert backbone.checkpoints and 0 < backbone.strength <= 1
        assert backbone.output_name == f"forceedit_{name}.safetensors"
