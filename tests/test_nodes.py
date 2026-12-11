"""Node-level tests against a real ComfyUI checkout (skipped without one), using stub models."""
import json
import re
from pathlib import Path

import pytest
import torch

from conftest import COMFYUI

pytestmark = pytest.mark.skipif(COMFYUI is None, reason="set COMFYUI_PATH to a ComfyUI checkout")

if COMFYUI:
    import comfy.lora
    import nodes

    from forceedit_nodes import chain_node, lora_node, pab_nodes
    from forceedit_nodes.chain_node import ForceEditMultiTurnSampler, parse_instructions
    from forceedit_nodes.pab_nodes import set_reference_latent

from test_state import AffineFormat, fake_vae, local_edit, source

ALL_NODES = [
    "ForceEditPABInit", "ForceEditPABBlend", "ForceEditSetReferenceLatent", "ForceEditPABCommit",
    "ForceEditPABPreview", "ForceEditMultiTurnSampler", "ForceEditLoraLoader",
]


def test_every_node_schema_builds():
    for name in ALL_NODES:
        module = chain_node if name == "ForceEditMultiTurnSampler" else lora_node if name == "ForceEditLoraLoader" else pab_nodes
        schema = getattr(module, name).define_schema()
        schema.finalize()  # gives unnamed outputs their ids, as ComfyUI does at load
        schema.validate()
        assert schema.node_id == name


def test_set_reference_latent_swaps_one_entry():
    a, b, blended = torch.zeros(1, 4, 2, 2), torch.ones(1, 4, 2, 2), torch.full((1, 4, 2, 2), 7.0)
    cond = [[torch.zeros(1, 3, 8), {"reference_latents": [a, b], "guidance": 2.5}]]
    out = set_reference_latent(cond, blended, index=1)
    assert out[0][1]["reference_latents"][0] is a and out[0][1]["reference_latents"][1] is blended
    assert cond[0][1]["reference_latents"][1] is b, "input conditioning untouched"
    with pytest.raises(ValueError):
        set_reference_latent(cond, blended, index=2)


def test_parse_instructions_reads_lines_and_forceedit_chain_json():
    assert parse_instructions("Add a hat.\n\n  Make it red. \n") == ["Add a hat.", "Make it red."]
    example = [{"chain_id": "c", "turns": [{"instruction": "one"}, {"instruction": "two"}]}]
    assert parse_instructions(json.dumps(example)) == ["one", "two"]
    assert parse_instructions(json.dumps({"turns": [{"instruction": "x"}]})) == ["x"]


class StubVAE:
    def __init__(self):
        self._encode, self._decode = fake_vae()

    def encode(self, image):
        return self._encode(image)

    def decode(self, samples):
        return self._decode(samples)


class StubClip:
    def tokenize(self, text, **kwargs):
        return text

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 4, 8), {"text": tokens}]]


def stub_model(config_name="Flux"):
    config = type(config_name, (), {})()
    fmt = AffineFormat(6)

    class Inner:
        model_config = config

        def state_dict(self):
            return {}

    class Patcher:
        model = Inner()

        def get_model_object(self, name):
            assert name == "latent_format"
            return fmt

    return Patcher()


def test_multi_turn_sampler_runs_the_chain(monkeypatch):
    vae = StubVAE()
    seen = []

    def fake_sample(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, size):
        # "Edit": take the reference image and paint the turn's square, like an editor would.
        ref = positive[0][1]["reference_latents"][-1]
        seen.append((seed, positive[0][1]["text"], ref))
        image = vae.decode(ref)
        k = len(seen)
        image[:, 8 * k:8 * k + 8, 8:16] = torch.tensor([0.9, 0.1, 0.1])
        return vae.encode(image)

    monkeypatch.setattr(chain_node, "sample_turn", fake_sample)
    out = ForceEditMultiTurnSampler.execute(
        model=stub_model(), clip=StubClip(), vae=vae, image=source(), instructions="paint one\npaint two\npaint three",
        seed=5, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple", guidance=2.5, megapixels=0.0,
        output="all turns", lambda_anchor=0.9, detector="lab", passing="pixel", adaptive_lambda=False,
        soft_mask=False, de_thresh=8.5, dilate_px=24, feather_px=21, global_area_thresh=0.55, global_med_de_thresh=14.0,
    )
    images, state = out.result
    assert images.shape == (4, 64, 64, 3)
    assert [s for s, _, _ in seen] == [5, 5 + 1009, 5 + 2018]
    assert [t for _, t, _ in seen] == ["paint one", "paint two", "paint three"]
    assert state.turn_idx == 3 and state.reset_turns == []
    # Every turn's square survives into the final frame.
    for k in (1, 2, 3):
        assert images[-1, 8 * k + 2:8 * k + 6, 10:14, 0].mean() > 0.8


def test_pab_nodes_wire_together():
    vae, model = StubVAE(), stub_model("Flux2")
    params = dict(lambda_anchor=0.9, detector="latent", passing="latent", adaptive_lambda=True, soft_mask=False,
                  de_thresh=8.5, dilate_px=24, feather_px=21, global_area_thresh=0.55, global_med_de_thresh=14.0)
    pab, image, latent = pab_nodes.ForceEditPABInit.execute(model=model, image=source(), vae=vae, megapixels=0.0,
                                                           **params).result
    assert pab.family.name == "flux2" and latent["samples"].shape == (1, 6, 8, 8)
    ref_latent, ref_image = pab_nodes.ForceEditPABBlend.execute(pab=pab).result
    edited = local_edit(image)
    pab2, out, mask, was_reset = pab_nodes.ForceEditPABCommit.execute(
        pab=pab, image=edited, latent={"samples": vae.encode(edited)}, vae=vae).result
    assert pab2.turn_idx == 1 and pab.turn_idx == 0 and not was_reset
    assert mask.shape == (1, 64, 64)
    preview = pab_nodes.ForceEditPABPreview.execute(image=out, edit_mask=mask, opacity=0.5).result[0]
    assert preview.shape == out.shape


def test_lora_falls_back_to_the_diffusers_transformer_prefix(monkeypatch):
    target = {"diffusion_model.blocks.0.attn": "diffusion_model.blocks.0.attn.weight"}
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet", lambda model, key_map: dict(target))
    sd = {
        "transformer.blocks.0.attn.lora_A.weight": torch.randn(4, 16),
        "transformer.blocks.0.attn.lora_B.weight": torch.randn(16, 4),
    }
    patches, total = lora_node.map_lora(stub_model(), sd)
    assert total == 1 and list(patches) == ["diffusion_model.blocks.0.attn.weight"]
    assert "transformer.blocks.0.attn.lora_A.weight" in sd, "caller's state dict untouched"


def _comfy_node_ids():
    ids = set(nodes.NODE_CLASS_MAPPINGS)
    for path in (Path(COMFYUI) / "comfy_extras").glob("*.py"):
        source = path.read_text()
        ids |= set(re.findall(r'node_id="([A-Za-z0-9_]+)"', source))  # V3 nodes
        ids |= set(re.findall(r'^\s*"([A-Za-z0-9_]+)"\s*:\s*[A-Za-z0-9_]+,?\s*$', source, re.M))  # V1 mappings
    return ids


WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}


def test_example_workflows_are_wired_to_real_nodes():
    """They must be UI-format workflows (the templates menu can't open API-format files), wired consistently,
    with our nodes' slots and widget values matching their schemas."""
    known = _comfy_node_ids()
    ours = {name: (chain_node if name == "ForceEditMultiTurnSampler" else lora_node if name == "ForceEditLoraLoader"
                   else pab_nodes) for name in ALL_NODES}
    paths = sorted((Path(__file__).parent.parent / "example_workflows").glob("*.json"))
    assert paths
    for path in paths:
        wf = json.loads(path.read_text())
        assert isinstance(wf.get("nodes"), list) and isinstance(wf.get("links"), list), f"{path.name}: not UI format"
        nodes = {n["id"]: n for n in wf["nodes"]}
        for n in nodes.values():
            assert n["type"] in known or n["type"] in ours, f"{path.name}#{n['id']}: unknown node {n['type']}"
        for link_id, src, src_slot, dst, dst_slot, kind in wf["links"]:
            assert nodes[dst]["inputs"][dst_slot]["link"] == link_id, f"{path.name}: link {link_id} not on its input"
            assert link_id in nodes[src]["outputs"][src_slot]["links"], f"{path.name}: link {link_id} not on its output"
            assert nodes[src]["outputs"][src_slot]["type"] == kind, f"{path.name}: link {link_id} type mismatch"
        for n in nodes.values():
            if n["type"] not in ours:
                continue
            schema = getattr(ours[n["type"]], n["type"]).define_schema()
            widgets = [i for i in schema.inputs if i.get_io_type() in WIDGET_TYPES]
            slots = [i.id for i in schema.inputs if i.get_io_type() not in WIDGET_TYPES]
            expected_values = len(widgets) + sum(bool(getattr(i, "control_after_generate", False)) for i in widgets)
            assert [s["name"] for s in n["inputs"]] == slots, f"{path.name}#{n['id']}: slots"
            assert len(n["outputs"]) == len(schema.outputs), f"{path.name}#{n['id']}: outputs"
            assert len(n["widgets_values"]) == expected_values, f"{path.name}#{n['id']}: widget values"


def test_every_backbone_has_a_chain_and_a_per_turn_workflow():
    stems = {p.stem for p in (Path(__file__).parent.parent / "example_workflows").glob("*.json")}
    chains = {s[:-len("_chain")] for s in stems if s.endswith("_chain")}
    per_turn = {s[:-len("_per_turn")] for s in stems if s.endswith("_per_turn")}
    assert len(chains) == 8 and chains == per_turn
    for backbone in per_turn:
        wf = json.loads((Path(__file__).parent.parent / "example_workflows" / f"{backbone}_per_turn.json").read_text())
        commits = [n for n in wf["nodes"] if n["type"] == "ForceEditPABCommit"]
        assert len(wf["groups"]) == len(commits) >= 2, f"{backbone}: one titled group per turn"


class ExplodingVAE:
    def encode(self, image):
        raise AssertionError("the encoder must not VAE-encode the blended image")


@pytest.mark.parametrize("family", ["qwen_image", "joyimage"])
def test_dual_encoders_take_the_blended_latent_via_reference_latent(family):
    from forceedit_nodes.encoders import encode_turn
    from forceedit_nodes.families import FAMILIES

    ref_latent, ref_image = torch.randn(1, 16, 1, 8, 8), source()
    pos, neg = encode_turn(FAMILIES[family], StubClip(), ExplodingVAE(), "edit", ref_latent, ref_image, 2.5)
    for cond in (pos, neg):
        refs = cond[0][1]["reference_latents"]
        assert len(refs) == 1 and refs[0] is ref_latent
    if family == "qwen_image":
        assert pos[0][1]["reference_latents_method"] == "index_timestep_zero"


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
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet",
                        lambda model, key_map: {k[:-len(".weight")]: k for k in model_sd})
    model = stub_model()
    model.model.state_dict = lambda: model_sd
    sd = {}
    for mod in ("layers.0.attention.to_q", "layers.0.attention.to_k", "layers.0.attention.to_v",
                "layers.0.attention.to_out.0", "perceiver.layers.0.self_attention.to_q",
                "perceiver.layers.0.self_attention.to_k", "perceiver.layers.0.self_attention.to_v"):
        sd[f"transformer.{mod}.lora_A.weight"] = torch.randn(2, d)
        sd[f"transformer.{mod}.lora_B.weight"] = torch.randn(d, 2)
    patches, total = lora_node.map_lora(model, sd)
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
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet",
                        lambda model, key_map: {k[:-len(".weight")]: k for k in model_sd})
    model = stub_model()
    model.model.state_dict = lambda: model_sd
    sd = {}
    for mod, out in (("transformer.base_model.model.double_blocks.0.attn.img_attn_qkv", 24),
                     ("layers.0.self_attn.q_proj_mot_gen", 8), ("layers.0.mlp_mot_gen.gate_proj", 8)):
        sd[f"{mod}.lora_A.weight"] = torch.randn(2, 8)
        sd[f"{mod}.lora_B.weight"] = torch.randn(out, 2)
    patches, total = lora_node.map_lora(model, sd)
    assert total == 3 and set(patches) == set(model_sd)


def test_lora_maps_diffusers_flux3_names_onto_bfl_blocks(monkeypatch):
    d = 8
    model_sd = {
        "diffusion_model.content_mode_blocks.image.0.qkv.weight": torch.zeros(3 * d, d),
        "diffusion_model.content_mode_blocks.image.0.attn_out.weight": torch.zeros(d, d),
        "diffusion_model.single_blocks.0.qkv.weight": torch.zeros(3 * d, d),
        "diffusion_model.txt_mode_blocks.0.attn_out.weight": torch.zeros(d, d),
    }
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet",
                        lambda model, key_map: {k[:-len(".weight")]: k for k in model_sd})
    model = stub_model()
    model.model.state_dict = lambda: model_sd
    sd = {}
    for mod in ("mode_blocks.image.0.attn.to_q", "mode_blocks.image.0.attn.to_k", "mode_blocks.image.0.attn.to_v",
                "mode_blocks.image.0.attn.to_out.0", "single_transformer_blocks.0.attn.to_v",
                "txt_mode_blocks.0.attn.to_out.0"):
        sd[f"transformer.{mod}.lora_A.weight"] = torch.randn(2, d)
        sd[f"transformer.{mod}.lora_B.weight"] = torch.randn(d, 2)
    patches, total = lora_node.map_lora(model, sd)
    qkv = "diffusion_model.content_mode_blocks.image.0.qkv.weight"
    assert total == 6 and len(patches) == 6
    assert {(qkv, (0, 0, d)), (qkv, (0, d, d)), (qkv, (0, 2 * d, d)),
            ("diffusion_model.single_blocks.0.qkv.weight", (0, 2 * d, d))} <= set(patches)
    assert "diffusion_model.txt_mode_blocks.0.attn_out.weight" in patches, "txt_mode_blocks is not a mode_blocks rename"
