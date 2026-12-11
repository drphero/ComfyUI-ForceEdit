"""Conversions between ComfyUI tensors and the token layout ForceEdit's anchor works on."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
import torch

from .vendor.forceedit.image_ops import pil_to_tensor


def latent_to_tokens(samples: torch.Tensor) -> torch.Tensor:
    """`(1, C, h, w)` or single-frame `(1, C, 1, h, w)` -> `(1, h*w, C)` float32."""
    if samples.shape[0] != 1:
        raise ValueError(f"ForceEdit edits one image at a time; got a batch of {samples.shape[0]}.")
    if samples.ndim == 5:
        if samples.shape[2] != 1:
            raise ValueError("ForceEdit image nodes need single-frame latents.")
        samples = samples[:, :, 0]
    if samples.ndim != 4:
        raise ValueError(f"Unsupported latent shape {tuple(samples.shape)}.")
    return samples.float().flatten(2).transpose(1, 2).contiguous()


def tokens_to_latent(tokens: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Inverse of `latent_to_tokens` for a latent of `shape`."""
    latent = tokens.transpose(1, 2).reshape(1, shape[1], shape[-2], shape[-1])
    return latent.unsqueeze(2) if len(shape) == 5 else latent


def quantize_image(image: torch.Tensor) -> torch.Tensor:
    """First frame of a ComfyUI IMAGE as RGB on exact 8-bit levels: the paper's pixel boundary."""
    return (image[:1, :, :, :3].float().clamp(0.0, 1.0) * 255.0).round() / 255.0


def image_to_m11(image: torch.Tensor) -> torch.Tensor:
    """`(1, H, W, 3)` in `[0, 1]` -> `(1, 3, H, W)` in `[-1, 1]`."""
    return image.movedim(-1, 1) * 2.0 - 1.0


def image_to_tokens(image: torch.Tensor) -> torch.Tensor:
    return image.reshape(1, -1, 3)


def tokens_to_image(tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return tokens.reshape(1, height, width, 3)


def image_to_pil(image: torch.Tensor) -> Image.Image:
    arr = (image[0].float().clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
    return Image.fromarray(arr)


def pil_to_image(pil: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0).unsqueeze(0)


def working_size(height: int, width: int, megapixels: float, multiple: int) -> tuple[int, int]:
    """Scale to `megapixels` (0 keeps the area), then round each side to `multiple`."""
    scale = math.sqrt(megapixels * 1024 * 1024 / (height * width)) if megapixels > 0 else 1.0
    h = max(multiple, round(height * scale / multiple) * multiple)
    w = max(multiple, round(width * scale / multiple) * multiple)
    return h, w


def resize_image(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Center-crop-resize with LANCZOS exactly as ForceEdit's `pil_to_tensor` does; result is 8-bit exact."""
    image = quantize_image(image)
    if image.shape[1:3] == (height, width):
        return image
    t = pil_to_tensor(image_to_pil(image), width, height, device=torch.device("cpu"))
    return quantize_image(((t + 1.0) * 0.5).movedim(1, -1)).to(image.device)
