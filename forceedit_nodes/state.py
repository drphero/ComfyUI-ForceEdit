"""PAB state carried between ComfyUI nodes, and the Init / Blend / Commit steps of one edit turn.

Mirrors `ForceEditSession.step` (forceedit/session.py) with sampling left to ComfyUI. The anchor
always lives in the model's processed latent space (`latent_format.process_in`); because blending is a
lerp and `process_in` is affine, blending there equals blending ComfyUI's raw latents, and the latent
detector sees the normalized latents its thresholds were tuned on.
"""
from __future__ import annotations

import copy
import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .families import Family
from .latents import (
    image_to_m11,
    image_to_pil,
    image_to_tokens,
    latent_to_tokens,
    pil_to_image,
    quantize_image,
    resize_image,
    tokens_to_image,
    tokens_to_latent,
)
from .vendor.forceedit.config import PABConfig
from .vendor.forceedit.pab import ProgressiveAnchor, blend_dual_encoder_rgb, update_dual_encoder_anchors

Encode = Callable[[torch.Tensor], torch.Tensor]  # IMAGE (1, H, W, 3) -> raw ComfyUI latent
Decode = Callable[[torch.Tensor], torch.Tensor]  # raw ComfyUI latent -> IMAGE (1, H, W, 3)


class IdentityLatentFormat:
    def process_in(self, latent):
        return latent

    def process_out(self, latent):
        return latent


@dataclass
class PABState:
    family: Family
    cfg: PABConfig
    latent_format: object
    height: int
    width: int
    image: torch.Tensor  # this turn's image, (1, H, W, 3) on 8-bit levels
    latent: Optional[torch.Tensor] = None  # this turn's reference latent, raw ComfyUI space
    anchor: Optional[ProgressiveAnchor] = None  # single-encoder and pixel-space families
    anchor_rgb: Optional[np.ndarray] = None  # dual-encoder RGB anchor, (H, W, 3) float32 in [0, 255]
    anchor_latent: Optional[torch.Tensor] = None  # dual-encoder latent anchor, processed space
    anchor_image: Optional[torch.Tensor] = None  # cached decode of the latent anchor (closed latent passing)
    turn_idx: int = 0
    reset_turns: list[int] = field(default_factory=list)

    def clone(self) -> "PABState":
        # ComfyUI caches node outputs, so a node never advances the state it was given.
        return copy.deepcopy(self, {id(self.latent_format): self.latent_format})

    def tokens(self, samples: torch.Tensor) -> torch.Tensor:
        return latent_to_tokens(self.latent_format.process_in(samples))

    def latent_from_tokens(self, tokens: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return self.latent_format.process_out(tokens_to_latent(tokens, like.shape)).to(like.dtype)


def make_config(family: Family, **params) -> PABConfig:
    cfg = PABConfig(**params)
    if cfg.passing == "latent" and (family.space == "pixel" or family.dual_encoder):
        raise ValueError(
            f"passing='latent' needs a single-encoder latent backbone; {family.name} reads its reference as "
            "pixels. Use passing='pixel'."
        )
    if cfg.detector == "latent" and not family.latent_detector:
        logging.warning("ForceEdit: the latent detector is tuned for FLUX.2-format latents; using 'lab' for %s.", family.name)
        cfg = dataclasses.replace(cfg, detector="lab")
    if cfg.adaptive_lambda and family.dual_encoder:
        logging.warning("ForceEdit: adaptive_lambda is not available for dual-encoder backbones; using lambda_anchor.")
        cfg = dataclasses.replace(cfg, adaptive_lambda=False)
    return cfg


def _pab_enabled(cfg: PABConfig) -> bool:
    return cfg.adaptive_lambda or cfg.lambda_anchor > 0.0


def init_state(
    family: Family,
    cfg: PABConfig,
    image: torch.Tensor,
    latent_format=None,
    encode: Optional[Encode] = None,
) -> PABState:
    """Start a chain from `image`, already at the working size."""
    image = quantize_image(image)
    height, width = image.shape[1:3]
    state = PABState(family, cfg, latent_format or IdentityLatentFormat(), height, width, image)
    if family.space == "pixel":
        state.anchor = ProgressiveAnchor(
            image_to_tokens(image), height, width, height, width, cfg, init_tensor=image_to_m11(image)
        )
        return state
    if encode is None:
        raise ValueError(f"Connect a VAE: {family.name} edits in latent space.")
    samples = encode(image)
    state.latent = samples
    if family.dual_encoder:
        state.anchor_rgb = image[0].cpu().numpy().astype(np.float32) * 255.0
        state.anchor_latent = state.latent_format.process_in(samples).float()
    else:
        state.anchor = ProgressiveAnchor(
            state.tokens(samples), height, width, samples.shape[-2], samples.shape[-1], cfg,
            init_tensor=image_to_m11(image),
        )
    return state


def blend(state: PABState) -> tuple[Optional[torch.Tensor], torch.Tensor]:
    """The anchored reference for the next turn: (raw latent or None for pixel space, IMAGE)."""
    if state.family.space == "pixel":
        tokens = state.anchor.blend_conditioning(image_to_tokens(state.image), state.turn_idx)
        return None, quantize_image(tokens_to_image(tokens, state.height, state.width))
    if state.family.dual_encoder:
        lam = state.cfg.lambda_anchor
        if state.turn_idx == 0 or lam <= 0.0:
            return state.latent, state.image
        z_prev = state.latent_format.process_in(state.latent).float()
        z = torch.lerp(z_prev, state.anchor_latent.to(z_prev.device), lam)
        rgb = blend_dual_encoder_rgb(state.anchor_rgb, image_to_pil(state.image), lam)
        latent = state.latent_format.process_out(z).to(state.latent.dtype)
        return latent, pil_to_image(rgb).to(state.image.device)
    tokens = state.anchor.blend_conditioning(state.tokens(state.latent), state.turn_idx)
    return state.latent_from_tokens(tokens, state.latent), state.image


def commit(
    state: PABState,
    image: torch.Tensor,
    sampled: Optional[torch.Tensor] = None,
    encode: Optional[Encode] = None,
    decode: Optional[Decode] = None,
    edit_mask: Optional[np.ndarray] = None,
) -> tuple[PABState, torch.Tensor, torch.Tensor]:
    """Fold a finished turn into a copy of `state`.

    `image` is the decoded sampler output, `sampled` the sampler's raw latent (needed for latent
    passing) and `edit_mask` an optional (H, W) array in [0, 1] forced into the commit.
    Returns (new state, the turn's output IMAGE, edit MASK (1, H, W)).
    """
    s = state.clone()
    cand = quantize_image(image)
    if cand.shape[1:3] != (s.height, s.width):
        logging.warning(
            "ForceEdit: turn output is %dx%d, the chain works at %dx%d; resizing.",
            cand.shape[2], cand.shape[1], s.width, s.height,
        )
        cand = resize_image(cand, s.height, s.width)
    turn = s.turn_idx + 1
    if s.family.space == "pixel":
        reset, alpha = _commit_anchor(s, turn, image_to_tokens(s.image), image_to_tokens(cand), cand, edit_mask)
        out = cand
    elif s.family.dual_encoder:
        reset, alpha, out = _commit_dual(s, cand, encode, edit_mask)
    else:
        reset, alpha, out = _commit_latent(s, turn, cand, sampled, encode, decode, edit_mask)
    if reset:
        s.reset_turns.append(turn)
        logging.info("ForceEdit: turn %d was a global edit; the anchor was reset.", turn)
    s.image = out
    s.turn_idx = turn
    mask = F.interpolate(alpha.float().cpu(), size=(s.height, s.width), mode="bilinear", align_corners=False)
    return s, out, mask[:, 0].clamp(0.0, 1.0)


def _commit_anchor(s, turn, z_prev, z_cur, cand, edit_mask) -> tuple[bool, torch.Tensor]:
    anchor = s.anchor
    z_prev, z_cur = z_prev.to(anchor.z_anchor.device), z_cur.to(anchor.z_anchor.device)
    old = anchor.z_anchor.clone()
    if edit_mask is None:
        reset = anchor.commit_turn(turn, z_prev, z_cur, cur_tensor=image_to_m11(cand))
    else:
        # The external-mask path runs on PIL images; refresh the tensor Lab cache it skips.
        reset = anchor.commit_turn(
            turn, z_prev, z_cur, prev_pil=image_to_pil(s.image), cur_pil=image_to_pil(cand),
            external_edit_mask=edit_mask,
        )
        anchor.sync_reference_frame(cur_tensor=image_to_m11(cand))
    return reset, _edit_alpha(old, anchor.z_anchor, z_cur, anchor.h_lat, anchor.w_lat)


def _commit_latent(s, turn, cand, sampled, encode, decode, edit_mask):
    latent_passing = s.cfg.passing == "latent"
    if latent_passing:
        if sampled is None:
            raise ValueError("Latent passing carries the sampler's latent forward: connect it to PAB Commit.")
        samples = sampled
    else:
        if encode is None:
            raise ValueError("Pixel passing re-encodes every turn: connect the VAE to PAB Commit.")
        samples = encode(cand)
    reset, alpha = _commit_anchor(s, turn, s.tokens(s.latent), s.tokens(samples), cand, edit_mask)
    if not (latent_passing and s.cfg.latent_anchor_commit and _pab_enabled(s.cfg)):
        s.latent = samples
        return reset, alpha, cand

    # Closed latent passing: carry the clean anchor forward and emit what it decodes to.
    s.latent = s.latent_from_tokens(s.anchor.z_anchor, samples)
    if reset:
        s.anchor_image = cand
        return reset, alpha, cand
    if s.anchor.last_edit_frac <= 0.0 and s.anchor_image is not None:
        return reset, alpha, s.anchor_image
    if decode is None:
        raise ValueError("Latent passing emits the decoded anchor: connect the VAE to PAB Commit.")
    out = quantize_image(decode(s.latent))
    s.anchor_image = out
    s.anchor.sync_reference_frame(cur_tensor=image_to_m11(out))
    return reset, alpha, out


def _commit_dual(s, cand, encode, edit_mask):
    if encode is None:
        raise ValueError("Pixel passing re-encodes every turn: connect the VAE to PAB Commit.")
    samples = encode(cand)
    cur_lat = s.latent_format.process_in(samples).float()
    old_lat = s.anchor_latent.to(cur_lat.device)
    rgb, lat, reset = update_dual_encoder_anchors(
        s.anchor_rgb, old_lat, image_to_pil(s.image), image_to_pil(cand), cur_lat, s.cfg
    )
    if edit_mask is not None and not reset:
        # Soft union with the detected edit: lerp(lerp(A, C, a), C, m) == lerp(A, C, 1 - (1 - a)(1 - m)).
        m = torch.from_numpy(np.asarray(edit_mask, dtype=np.float32)).clamp(0.0, 1.0)[None, None]
        m_px = F.interpolate(m, size=(s.height, s.width), mode="bilinear", align_corners=False)[0, 0].numpy()[..., None]
        rgb = (1.0 - m_px) * rgb + m_px * (cand[0].cpu().numpy() * 255.0)
        m_lat = F.interpolate(m, size=cur_lat.shape[-2:], mode="area").to(cur_lat.device)
        lat = torch.lerp(lat.float(), cur_lat, m_lat.unsqueeze(2) if cur_lat.ndim == 5 else m_lat)
    s.anchor_rgb, s.anchor_latent, s.latent = rgb.astype(np.float32), lat, samples
    h, w = cur_lat.shape[-2:]
    alpha = _edit_alpha(latent_to_tokens(old_lat), latent_to_tokens(lat), latent_to_tokens(cur_lat), h, w)
    return reset, alpha, cand


def _edit_alpha(old: torch.Tensor, new: torch.Tensor, cur: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Per-token commit weight recovered from `new = lerp(old, cur, alpha)`, as (1, 1, h, w)."""
    d = cur.float() - old.float()
    num = ((new.float() - old.float()) * d).sum(-1)
    den = (d * d).sum(-1)
    alpha = torch.where(den > 1e-12, num / den.clamp_min(1e-12), torch.zeros_like(num))
    return alpha.clamp(0.0, 1.0).reshape(1, 1, h, w)
