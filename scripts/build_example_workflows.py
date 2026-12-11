#!/usr/bin/env python3
"""Write example_workflows/*.json (ComfyUI API format; drag one onto the canvas to load it).

Model filenames, steps, CFG and model patches follow each backbone's official ComfyUI template.
DSF LoRAs come from Hugging Face ming0531/ForceEdit/<backbone>.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "example_workflows"

# examples/example_chain.json from ForceEdit: local edits with keep turns in between.
CHAIN = "\n".join([
    "Add a small potted fern on the wooden side table.",
    "Keep the image as is.",
    "Change the throw pillow on the sofa to warm terracotta linen.",
    "Keep the image as is.",
    "Remove the coffee mug from the table.",
])

PAB = dict(lambda_anchor=0.9, detector="lab", passing="pixel", adaptive_lambda=False, soft_mask=False,
           de_thresh=8.5, dilate_px=24, feather_px=21, global_area_thresh=0.55, global_med_de_thresh=14.0)


class Graph:
    def __init__(self):
        self.nodes = {}

    def add(self, class_type, title=None, **inputs):
        node_id = str(len(self.nodes) + 1)
        self.nodes[node_id] = {"class_type": class_type, "inputs": inputs, "_meta": {"title": title or class_type}}
        return node_id

    def write(self, name):
        OUT.mkdir(exist_ok=True)
        (OUT / f"{name}.json").write_text(json.dumps(self.nodes, indent=2) + "\n")


def loaders(g, unet, clip, clip_type, vae, lora):
    model = [g.add("UNETLoader", unet_name=unet, weight_dtype="default"), 0]
    model = [g.add("ForceEditLoraLoader", "ForceEdit DSF LoRA", model=model, lora_name="none",
                   hf_source=f"ming0531/ForceEdit/{lora}", strength=0.75), 0]
    clip = [g.add("CLIPLoader", clip_name=clip, type=clip_type, device="default"), 0]
    vae = [g.add("VAELoader", vae_name=vae), 0]
    return model, clip, vae


def chain(name, model, clip, vae, g, megapixels=1.0, **sampling):
    image = [g.add("LoadImage", "Source image", image="source.png"), 0]
    out = g.add("ForceEditMultiTurnSampler", model=model, clip=clip, vae=vae, image=image, instructions=CHAIN,
                seed=42, megapixels=megapixels, output="all turns", **{**dict(guidance=2.5), **sampling}, **PAB)
    g.add("SaveImage", images=[out, 0], filename_prefix=f"forceedit/{name}")
    g.write(name)


def flux2_klein_4b_chain():
    g = Graph()
    model, clip, vae = loaders(g, "flux-2-klein-4b-fp8.safetensors", "qwen_3_4b.safetensors", "flux2",
                               "flux2-vae.safetensors", "flux2_klein_4b")
    chain("flux2_klein_4b_chain", model, clip, vae, g, steps=4, cfg=1.0, sampler_name="euler", scheduler="flux2")


def flux3_klein_chain():
    g = Graph()
    model, clip, vae = loaders(g, "flux3-image-klein-int8-convrot.safetensors", "qwen3vl_4b_int8_convrot.safetensors",
                               "flux3", "flux2-vae.safetensors", "flux3_image_klein")
    chain("flux3_klein_chain", model, clip, vae, g, steps=16, cfg=1.0, sampler_name="euler", scheduler="simple")


def kontext_chain():
    g = Graph()
    model = [g.add("UNETLoader", unet_name="flux1-dev-kontext_fp8_scaled.safetensors", weight_dtype="default"), 0]
    model = [g.add("ForceEditLoraLoader", "ForceEdit DSF LoRA", model=model, lora_name="none",
                   hf_source="ming0531/ForceEdit/flux1_kontext_dev", strength=0.75), 0]
    clip = [g.add("DualCLIPLoader", clip_name1="clip_l.safetensors", clip_name2="t5xxl_fp8_e4m3fn_scaled.safetensors",
                  type="flux", device="default"), 0]
    vae = [g.add("VAELoader", vae_name="ae.safetensors"), 0]
    chain("flux1_kontext_chain", model, clip, vae, g, steps=20, cfg=1.0, sampler_name="euler", scheduler="simple",
          guidance=2.5)


def fibo2_chain():
    g = Graph()
    model, clip, vae = loaders(g, "fibo2_edit_turbo_int8_convrot.safetensors", "qwen3vl_4b_bf16.safetensors", "fibo2",
                               "flux2-vae.safetensors", "fibo_20_edit_turbo")
    chain("fibo2_edit_turbo_chain", model, clip, vae, g, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple")


def qwen_image_edit_2511_chain():
    g = Graph()
    model, clip, vae = loaders(g, "qwen_image_edit_2511_fp8mixed.safetensors", "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                               "qwen_image", "qwen_image_vae.safetensors", "qwen_image_edit_2511")
    model = [g.add("ModelSamplingAuraFlow", model=model, shift=3.1), 0]
    model = [g.add("CFGNorm", model=model, strength=1.0), 0]
    chain("qwen_image_edit_2511_chain", model, clip, vae, g, steps=40, cfg=4.0, sampler_name="euler", scheduler="simple")


def qwen_image_21_chain():
    g = Graph()
    model, clip, vae = loaders(g, "qwen_image_2.1_int8_convrot.safetensors", "qwen3vl_8b_int8_convrot.safetensors",
                               "qwen_image", "qwen_image_2.1_vae_bf16.safetensors", "qwen_image_21_turbo")
    model = [g.add("QwenImage21Cache", model=model, device="auto", dtype="default"), 0]
    chain("qwen_image_21_chain", model, clip, vae, g, steps=25, cfg=1.0, sampler_name="euler", scheduler="simple")


def joyai_chain():
    g = Graph()
    model, clip, vae = loaders(g, "joyai_image_edit_int8_convrot.safetensors",
                               "qwen3vl_8b_joyimage_edit_int8_convrot.safetensors", "joyimage",
                               "wan_2.1_vae.safetensors", "joyai_image_edit")
    model = [g.add("CFGNorm", model=model, strength=1.0), 0]
    chain("joyai_image_edit_chain", model, clip, vae, g, steps=40, cfg=4.0, sampler_name="euler", scheduler="normal")


def sensenova_u16_chain():
    g = Graph()
    ckpt = g.add("CheckpointLoaderSimple", ckpt_name="sensenova_u1.6_8b_mot_int8_convrot.safetensors")
    model = [g.add("LoraLoaderModelOnly", "SenseNova 8-step LoRA", model=[ckpt, 0],
                   lora_name="sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors", strength_model=1.0), 0]
    model = [g.add("ForceEditLoraLoader", "ForceEdit DSF LoRA", model=model, lora_name="none",
                   hf_source="ming0531/ForceEdit/sensenova_u16_8b", strength=0.75), 0]
    # SenseNova/HiDream-O1 is trained at about 4 megapixels, as its template uses.
    chain("sensenova_u16_chain", model, [ckpt, 1], [ckpt, 2], g, megapixels=4.0, steps=8, cfg=1.0,
          sampler_name="euler", scheduler="simple")


def flux2_klein_4b_per_turn():
    """Three turns wired by hand: Blend -> ReferenceLatent -> Flux2Scheduler sampling -> decode -> Commit."""
    g = Graph()
    model, clip, vae = loaders(g, "flux-2-klein-4b-fp8.safetensors", "qwen_3_4b.safetensors", "flux2",
                               "flux2-vae.safetensors", "flux2_klein_4b")
    image = [g.add("LoadImage", "Source image", image="source.png"), 0]
    init = g.add("ForceEditPABInit", model=model, image=image, vae=vae, megapixels=1.0, **PAB)
    pab = [init, 0]
    sampler = [g.add("KSamplerSelect", sampler_name="euler"), 0]
    sigmas = [g.add("Flux2Scheduler", steps=4, width=1024, height=1024), 0]
    negative = [g.add("CLIPTextEncode", "Negative (unused at cfg 1)", text="", clip=clip), 0]
    for turn, prompt in enumerate(CHAIN.splitlines()[:3], start=1):
        blended = g.add("ForceEditPABBlend", f"Turn {turn}: PAB Blend", pab=pab)
        text = [g.add("CLIPTextEncode", f"Turn {turn}: instruction", text=prompt, clip=clip), 0]
        pos = [g.add("ReferenceLatent", conditioning=text, latent=[blended, 0]), 0]
        neg = [g.add("ReferenceLatent", conditioning=negative, latent=[blended, 0]), 0]
        guider = [g.add("CFGGuider", model=model, positive=pos, negative=neg, cfg=1.0), 0]
        noise = [g.add("RandomNoise", noise_seed=42 + 1009 * (turn - 1)), 0]
        sampled = g.add("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas,
                        latent_image=[blended, 0])
        decoded = [g.add("VAEDecode", samples=[sampled, 0], vae=vae), 0]
        commit = g.add("ForceEditPABCommit", f"Turn {turn}: PAB Commit", pab=pab, image=decoded,
                       latent=[sampled, 0], vae=vae)
        g.add("ForceEditPABPreview", f"Turn {turn}: committed edit", image=[commit, 1], edit_mask=[commit, 2],
              opacity=0.5)
        g.add("SaveImage", images=[commit, 1], filename_prefix=f"forceedit/klein_turn{turn}")
        pab = [commit, 0]
    g.write("flux2_klein_4b_per_turn")


def qwen_image_edit_2511_per_turn():
    """Two turns on a dual-encoder backbone: the blended image feeds the VL encoder (no VAE, so it adds no reference
    latent of its own) and ReferenceLatent attaches the blended latent."""
    g = Graph()
    model, clip, vae = loaders(g, "qwen_image_edit_2511_fp8mixed.safetensors", "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                               "qwen_image", "qwen_image_vae.safetensors", "qwen_image_edit_2511")
    model = [g.add("ModelSamplingAuraFlow", model=model, shift=3.1), 0]
    model = [g.add("CFGNorm", model=model, strength=1.0), 0]
    image = [g.add("LoadImage", "Source image", image="source.png"), 0]
    pab = [g.add("ForceEditPABInit", model=model, image=image, vae=vae, megapixels=1.0, **PAB), 0]
    for turn, prompt in enumerate(CHAIN.splitlines()[::2][:2], start=1):
        blended = g.add("ForceEditPABBlend", f"Turn {turn}: PAB Blend", pab=pab)
        conds = []
        for text in (prompt, ""):
            c = [g.add("TextEncodeQwenImageEditPlus", clip=clip, prompt=text, image1=[blended, 1]), 0]
            c = [g.add("FluxKontextMultiReferenceLatentMethod", conditioning=c,
                       reference_latents_method="index_timestep_zero"), 0]
            conds.append([g.add("ReferenceLatent", conditioning=c, latent=[blended, 0]), 0])
        sampled = g.add("KSampler", model=model, seed=42 + 1009 * (turn - 1), steps=40, cfg=4.0, sampler_name="euler",
                        scheduler="simple", positive=conds[0], negative=conds[1], latent_image=[blended, 0],
                        denoise=1.0)
        decoded = [g.add("VAEDecode", samples=[sampled, 0], vae=vae), 0]
        commit = g.add("ForceEditPABCommit", f"Turn {turn}: PAB Commit", pab=pab, image=decoded, vae=vae)
        g.add("SaveImage", images=[commit, 1], filename_prefix=f"forceedit/qwen2511_turn{turn}")
        pab = [commit, 0]
    g.write("qwen_image_edit_2511_per_turn")


if __name__ == "__main__":
    for build in (flux2_klein_4b_chain, flux3_klein_chain, kontext_chain, fibo2_chain, qwen_image_edit_2511_chain,
                  qwen_image_21_chain, joyai_chain, sensenova_u16_chain, flux2_klein_4b_per_turn,
                  qwen_image_edit_2511_per_turn):
        build()
    print("\n".join(sorted(p.name for p in OUT.glob("*.json"))))
