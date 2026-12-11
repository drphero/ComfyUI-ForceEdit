"""Per-family conditioning for the Multi-Turn Sampler, built from ComfyUI's own edit encode nodes.

Each returns (positive, negative) carrying the PAB-blended reference: the blended IMAGE goes to the
encoder's vision branch and the blended latent becomes the reference latent. Qwen-Image-Edit-2511 and
JoyAI encoders run without a VAE, which makes them skip their own reference latent, and the blended
one is attached as ReferenceLatent would; Qwen-Image-2.1 and Fibo 2.0 need their VAE connected, so
the latent they encode is swapped for the blended one.
"""
from __future__ import annotations

import node_helpers

from .pab_nodes import set_reference_latent


def _text(clip, prompt):
    return clip.encode_from_tokens_scheduled(clip.tokenize(prompt))


def _with_reference(conditioning, ref_latent):
    return node_helpers.conditioning_set_values(conditioning, {"reference_latents": [ref_latent]}, append=True)


def _reference_latent(clip, vae, prompt, ref_latent, ref_image, guidance, family):
    pos, neg = _text(clip, prompt), _text(clip, "")
    if family in ("flux", "flux2") and guidance > 0:
        pos = node_helpers.conditioning_set_values(pos, {"guidance": guidance})
    return _with_reference(pos, ref_latent), _with_reference(neg, ref_latent)


def _fibo2(clip, vae, prompt, ref_latent, ref_image, guidance, family):
    from comfy_extras.nodes_fibo2 import TextEncodeFibo2

    h, w = ref_image.shape[1:3]
    pos, neg, _ = TextEncodeFibo2.execute(
        clip=clip, prompt=prompt, negative_prompt="", vae=vae, images={"image_1": ref_image}, width=w, height=h,
    ).result
    return set_reference_latent(pos, ref_latent), set_reference_latent(neg, ref_latent)


def _qwen_image(clip, vae, prompt, ref_latent, ref_image, guidance, family):
    from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus

    pos = TextEncodeQwenImageEditPlus.execute(clip=clip, prompt=prompt, vae=None, image1=ref_image).result[0]
    neg = TextEncodeQwenImageEditPlus.execute(clip=clip, prompt="", vae=None, image1=ref_image).result[0]
    # Qwen-Image-Edit-2511's reference positioning, as its ComfyUI template sets with FluxKontextMultiReferenceLatentMethod.
    method = {"reference_latents_method": "index_timestep_zero"}
    pos, neg = (node_helpers.conditioning_set_values(c, method) for c in (pos, neg))
    return _with_reference(pos, ref_latent), _with_reference(neg, ref_latent)


def _qwen_image21(clip, vae, prompt, ref_latent, ref_image, guidance, family):
    from comfy_extras.nodes_qwen import TextEncodeQwenImage21

    pos, neg, _ = TextEncodeQwenImage21.execute(
        clip=clip, prompt=prompt, negative_prompt="", vae=vae, resolution=0, images={"image_1": ref_image},
    ).result
    return set_reference_latent(pos, ref_latent), set_reference_latent(neg, ref_latent)


def _joyimage(clip, vae, prompt, ref_latent, ref_image, guidance, family):
    from comfy_extras.nodes_joyimage import TextEncodeJoyImageEdit

    pos = TextEncodeJoyImageEdit.execute(clip=clip, prompt=prompt, vae=None, images={"image0": ref_image}).result[0]
    neg = TextEncodeJoyImageEdit.execute(clip=clip, prompt="", vae=None, images={"image0": ref_image}).result[0]
    return _with_reference(pos, ref_latent), _with_reference(neg, ref_latent)


def _sensenova(clip, vae, prompt, ref_latent, ref_image, guidance, family):
    from comfy_extras.nodes_hidream_o1 import HiDreamO1ReferenceImages
    from comfy_extras.nodes_sensenova import SenseNovaConditioning

    pos, neg = HiDreamO1ReferenceImages.execute(
        positive=_text(clip, prompt), negative=_text(clip, ""), images={"image_1": ref_image},
    ).result
    pos, _, neg, _ = SenseNovaConditioning.execute(
        conditioning=pos, task={"task": "image"}, max_tokens=1024, clip=clip, negative=neg,
    ).result
    return pos, neg


ENCODERS = {
    "flux2": _reference_latent,
    "flux": _reference_latent,
    "generic": _reference_latent,
    "fibo2": _fibo2,
    "qwen_image": _qwen_image,
    "qwen_image21": _qwen_image21,
    "joyimage": _joyimage,
    "sensenova": _sensenova,
}


def encode_turn(family, clip, vae, prompt, ref_latent, ref_image, guidance):
    return ENCODERS[family.name](clip, vae, prompt, ref_latent, ref_image, guidance, family.name)
