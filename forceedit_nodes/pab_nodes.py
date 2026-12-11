"""Per-turn PAB nodes: Init -> (Blend -> model's edit encode -> sampler -> decode -> Commit) per turn."""
from __future__ import annotations

import torch

import comfy.model_management
from comfy_api.latest import io

from .families import detect_family
from .latents import resize_image, working_size
from .state import blend, commit, init_state, make_config

PAB = io.Custom("FORCEEDIT_PAB")


def config_inputs() -> list:
    """PAB hyperparameters, shared by PAB Init and the Multi-Turn Sampler (defaults from ForceEdit's PABConfig)."""
    return [
        io.Float.Input("lambda_anchor", default=0.90, min=0.0, max=1.0, step=0.01,
                       tooltip="How strongly each turn's reference is pulled toward the clean anchor. 0 turns PAB off."),
        io.Combo.Input("detector", options=["lab", "latent"], default="lab",
                       tooltip="Edit detector. 'latent' skips decoding but only suits FLUX.2-format latents."),
        io.Combo.Input("passing", options=["pixel", "latent"], default="pixel",
                       tooltip="'pixel' re-encodes every turn's 8-bit output. 'latent' keeps the chain in latent "
                               "space (single-encoder latent backbones only)."),
        io.Boolean.Input("adaptive_lambda", default=False,
                         tooltip="Spatially varying anchor weight: freshly edited areas follow the edit, static areas stay pinned."),
        io.Boolean.Input("soft_mask", default=False, tooltip="Continuous sigmoid edit mask instead of a thresholded one."),
        io.Float.Input("de_thresh", default=8.5, min=0.0, max=100.0, step=0.1, advanced=True,
                       tooltip="CIE Lab Delta E above which a pixel counts as edited."),
        io.Int.Input("dilate_px", default=24, min=1, max=256, advanced=True),
        io.Int.Input("feather_px", default=21, min=1, max=256, advanced=True),
        io.Float.Input("global_area_thresh", default=0.55, min=0.0, max=1.0, step=0.01, advanced=True,
                       tooltip="Changed-area fraction that counts as a global edit and resets the anchor."),
        io.Float.Input("global_med_de_thresh", default=14.0, min=0.0, max=100.0, step=0.1, advanced=True,
                       tooltip="Median color shift that counts as a global edit and resets the anchor."),
    ]


def vae_codec(vae):
    """(encode, decode) closures over a ComfyUI VAE, keeping chain tensors on the intermediate device."""
    if vae is None:
        return None, None
    device = comfy.model_management.intermediate_device()

    def encode(image: torch.Tensor) -> torch.Tensor:
        return vae.encode(image[:, :, :, :3]).to(device)

    def decode(samples: torch.Tensor) -> torch.Tensor:
        images = vae.decode(samples)
        if images.ndim == 5:
            images = images.reshape(-1, *images.shape[-3:])
        return images[:1].to(device)

    return encode, decode


def start_chain(model, image, vae, megapixels, **params):
    family = detect_family(model)
    cfg = make_config(family, **params)
    height, width = working_size(image.shape[1], image.shape[2], megapixels, family.multiple)
    latent_format = model.get_model_object("latent_format") if family.space == "latent" else None
    encode, _ = vae_codec(vae)
    return init_state(family, cfg, resize_image(image, height, width), latent_format, encode)


def sampler_latent(state, reference):
    """A latent at the working size for the sampler (denoise 1.0 only reads its shape)."""
    if reference is None:
        return torch.zeros((1, 3, state.height, state.width), device=comfy.model_management.intermediate_device())
    return reference


class ForceEditPABInit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ForceEditPABInit",
            display_name="ForceEdit PAB Init",
            category="ForceEdit",
            description="Start a multi-turn edit chain with Progressive Anchor Blending anchored on the source image.",
            inputs=[
                io.Model.Input("model", tooltip="The edit model; used to pick the backbone's PAB variant."),
                io.Image.Input("image", tooltip="Source image I_0."),
                io.Vae.Input("vae", optional=True, tooltip="Required for every latent-space backbone."),
                io.Float.Input("megapixels", default=0.0, min=0.0, max=16.0, step=0.01,
                               tooltip="Working size. 0 keeps the source size; either way sides are rounded to the backbone's multiple."),
                *config_inputs(),
            ],
            outputs=[
                PAB.Output(display_name="pab"),
                io.Image.Output(display_name="image", tooltip="The source at the working size."),
                io.Latent.Output(display_name="latent", tooltip="A latent at the working size for the sampler."),
            ],
        )

    @classmethod
    def execute(cls, model, image, megapixels, vae=None, **params) -> io.NodeOutput:
        state = start_chain(model, image, vae, megapixels, **params)
        return io.NodeOutput(state, state.image, {"samples": sampler_latent(state, state.latent)})


class ForceEditPABBlend(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ForceEditPABBlend",
            display_name="ForceEdit PAB Blend",
            category="ForceEdit",
            description=(
                "The anchored reference for the next turn. Feed reference_image to the model's edit encode node "
                "(FLUX users can skip it) and attach reference_latent with ReferenceLatent; for Qwen-Image-Edit "
                "and JoyAI leave the encoder's VAE empty so it adds no reference of its own. Qwen-Image-2.1 and "
                "Fibo 2.0 need their VAE, so use ForceEdit Set Reference Latent there. Also usable as the "
                "sampler's latent at denoise 1.0."
            ),
            inputs=[PAB.Input("pab")],
            outputs=[
                io.Latent.Output(display_name="reference_latent"),
                io.Image.Output(display_name="reference_image"),
            ],
        )

    @classmethod
    def execute(cls, pab) -> io.NodeOutput:
        latent, image = blend(pab)
        return io.NodeOutput({"samples": sampler_latent(pab, latent)}, image)


class ForceEditSetReferenceLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ForceEditSetReferenceLatent",
            display_name="ForceEdit Set Reference Latent",
            category="ForceEdit",
            description=(
                "Swap one reference latent that an edit encode node made from its image for the exact PAB-blended "
                "latent. Needed for Qwen-Image-2.1 and Fibo 2.0, whose encoders must keep their VAE connected; "
                "other backbones use ReferenceLatent."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Latent.Input("latent"),
                io.Int.Input("index", default=0, min=0, max=63, tooltip="Which reference to replace, in input order."),
            ],
            outputs=[io.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, conditioning, latent, index) -> io.NodeOutput:
        return io.NodeOutput(set_reference_latent(conditioning, latent["samples"], index))


def set_reference_latent(conditioning, samples, index=0):
    out = []
    for tensor, meta in conditioning:
        if "prefix_keys" in meta:
            raise ValueError("This conditioning has already encoded its references (SenseNova); feed PAB Blend's "
                             "reference_image to HiDream-O1 Reference Images instead.")
        refs = list(meta.get("reference_latents") or [])
        if index >= len(refs):
            raise ValueError(f"The conditioning has {len(refs)} reference latents; no index {index}. "
                             "Connect this after the model's edit encode node.")
        refs[index] = samples
        out.append([tensor, {**meta, "reference_latents": refs}])
    return out


class ForceEditPABCommit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ForceEditPABCommit",
            display_name="ForceEdit PAB Commit",
            category="ForceEdit",
            description="Fold a finished turn into the anchor: commit detected local edits, reset on global ones.",
            inputs=[
                PAB.Input("pab"),
                io.Image.Input("image", tooltip="The decoded sampler output."),
                io.Latent.Input("latent", optional=True, tooltip="The sampler output; required for latent passing."),
                io.Vae.Input("vae", optional=True, tooltip="Required for pixel passing on latent backbones."),
                io.Mask.Input("edit_mask", optional=True, tooltip="Areas to commit regardless of the detector."),
            ],
            outputs=[
                PAB.Output(display_name="pab"),
                io.Image.Output(display_name="image", tooltip="This turn's output."),
                io.Mask.Output(display_name="edit_mask", tooltip="Where the anchor took this turn's edit."),
                io.Boolean.Output(display_name="was_reset", tooltip="True when this turn was a global edit."),
            ],
        )

    @classmethod
    def execute(cls, pab, image, latent=None, vae=None, edit_mask=None) -> io.NodeOutput:
        encode, decode = vae_codec(vae)
        mask = edit_mask[0].float().cpu().numpy() if edit_mask is not None else None
        state, out, alpha = commit(pab, image, latent["samples"] if latent else None, encode, decode, mask)
        was_reset = bool(state.reset_turns) and state.reset_turns[-1] == state.turn_idx
        return io.NodeOutput(state, out, alpha, was_reset)


class ForceEditPABPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ForceEditPABPreview",
            display_name="ForceEdit PAB Preview",
            category="ForceEdit",
            description="Tint where PAB committed this turn's edit.",
            inputs=[
                io.Image.Input("image"),
                io.Mask.Input("edit_mask"),
                io.Float.Input("opacity", default=0.5, min=0.0, max=1.0, step=0.05),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, image, edit_mask, opacity) -> io.NodeOutput:
        mask = edit_mask.to(image.device).unsqueeze(-1)
        if mask.shape[1:3] != image.shape[1:3]:
            mask = torch.nn.functional.interpolate(mask.movedim(-1, 1), size=image.shape[1:3], mode="bilinear").movedim(1, -1)
        tint = torch.tensor([1.0, 0.2, 0.2], device=image.device)
        return io.NodeOutput(image[..., :3] * (1.0 - opacity * mask) + tint * (opacity * mask))
