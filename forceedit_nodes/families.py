"""Backbone families: how each ComfyUI edit model takes its reference and which PAB variant fits it."""
from __future__ import annotations

import logging
from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    name: str
    # "latent": the anchor lives in the model's VAE latent space; "pixel": VAE-free, the anchor is RGB.
    space: str
    # Dual-encoder editors also show the reference to a vision-language encoder, so they keep an RGB anchor too.
    dual_encoder: bool = False
    # ForceEdit's latent detector thresholds were tuned on FLUX.2's 128-channel normalized latents.
    latent_detector: bool = False
    # Working sizes are rounded to this many pixels on each side.
    multiple: int = 16


FAMILIES = {
    "flux2": Family("flux2", "latent", latent_detector=True),
    "fibo2": Family("fibo2", "latent", latent_detector=True),
    "flux": Family("flux", "latent"),
    "qwen_image": Family("qwen_image", "latent", dual_encoder=True),
    "qwen_image21": Family("qwen_image21", "latent", dual_encoder=True, multiple=32),
    "joyimage": Family("joyimage", "latent", dual_encoder=True),
    "sensenova": Family("sensenova", "pixel", multiple=32),
    "generic": Family("generic", "latent"),
}

# ComfyUI model_config class names (comfy/supported_models.py). Matched along the config's MRO,
# so Flux3 (a Flux2 subclass) and FluxSchnell/FluxInpaint resolve through their parents.
_CONFIG_FAMILIES = {
    "Flux2": "flux2",
    "Fibo2": "fibo2",
    "Flux": "flux",
    "QwenImage": "qwen_image",
    "QwenImage21": "qwen_image21",
    "JoyImage": "joyimage",
    "SenseNovaU15": "sensenova",
}


def detect_family(model) -> Family:
    """Pick the family for a ComfyUI MODEL (ModelPatcher)."""
    config = model.model.model_config
    for cls in type(config).__mro__:
        if cls.__name__ in _CONFIG_FAMILIES:
            return FAMILIES[_CONFIG_FAMILIES[cls.__name__]]
    latent_format = config.latent_format
    if latent_format.latent_channels == 3 and latent_format.spacial_downscale_ratio == 1:
        raise ValueError(f"ForceEdit has no adapter for the pixel-space model {type(config).__name__}.")
    logging.warning(
        "ForceEdit: %s is not a known edit backbone; treating it as a single-encoder latent editor "
        "(reference through ReferenceLatent).",
        type(config).__name__,
    )
    return FAMILIES["generic"]
