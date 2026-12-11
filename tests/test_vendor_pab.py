"""ForceEdit's PAB unit tests (tests/test_core.py upstream), run against the vendored copy."""
import numpy as np
from PIL import Image
import torch

from forceedit_nodes.vendor.forceedit.config import PABConfig
from forceedit_nodes.vendor.forceedit.image_ops import quantize_tensor_u8, rgb_tensor_to_lab, rgb_to_lab
from forceedit_nodes.vendor.forceedit.pab import (
    ProgressiveAnchor,
    blend_dual_encoder_rgb,
    detect_latent_edit_mask,
    detect_latent_edit_mask_tensor,
    update_dual_encoder_anchors,
)


def test_rgb_tensor_to_lab_matches_opencv():
    rng = np.random.default_rng(123)
    rgb_u8 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    lab_cv = rgb_to_lab(rgb_u8)
    rgb_t = torch.from_numpy(rgb_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
    lab_t = rgb_tensor_to_lab(rgb_t, value_range="-1_1")[0].permute(1, 2, 0).numpy()
    mean_de = float(np.sqrt(np.sum((lab_cv - lab_t) ** 2, axis=-1)).mean())
    assert mean_de < 0.75
    assert (quantize_tensor_u8(rgb_t) - rgb_t).abs().max().item() < 1e-6


def test_pab_local_commit_and_global_reset():
    im0 = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    arr1 = np.full((64, 64, 3), 120, dtype=np.uint8)
    arr1[10:26, 10:26] = [240, 40, 40]
    im1 = Image.fromarray(arr1)
    im_global = Image.fromarray(np.full((64, 64, 3), 220, dtype=np.uint8))

    anchor = ProgressiveAnchor(torch.zeros(1, 16, 8), 64, 64, 4, 4, config=PABConfig(detector="lab"))
    z_cur = torch.ones(1, 16, 8)
    assert not anchor.commit_turn(1, torch.zeros(1, 16, 8), z_cur, prev_pil=im0, cur_pil=im1)
    assert 0.0 < anchor.z_anchor.mean().item() < 0.9
    assert anchor.commit_turn(2, z_cur, z_cur * 2.0, prev_pil=im1, cur_pil=im_global)
    assert anchor.reset_turns == [2]
    assert torch.allclose(anchor.z_anchor, z_cur * 2.0)

    t0 = torch.full((1, 3, 64, 64), (120.0 / 127.5) - 1.0)
    t1 = t0.clone()
    t1[:, 0, 10:26, 10:26] = (240.0 / 127.5) - 1.0
    t1[:, 1:, 10:26, 10:26] = (40.0 / 127.5) - 1.0
    t_glob = torch.full((1, 3, 64, 64), (220.0 / 127.5) - 1.0)
    anchor_t = ProgressiveAnchor(torch.zeros(1, 16, 8), 64, 64, 4, 4, config=PABConfig(detector="lab"), init_tensor=t0)
    assert not anchor_t.commit_turn(1, torch.zeros(1, 16, 8), z_cur, cur_tensor=t1)
    assert 0.0 < anchor_t.z_anchor.mean().item() < 0.9
    assert anchor_t.commit_turn(2, z_cur, z_cur * 2.0, cur_tensor=t_glob)
    assert torch.allclose(anchor_t.z_anchor, z_cur * 2.0)


def test_latent_detector_prunes_isolated_specks():
    mask_zero, is_rst, _ = detect_latent_edit_mask(torch.zeros(1, 64, 8), torch.zeros(1, 64, 8), 8, 8)
    assert not is_rst and mask_zero.sum().item() == 0.0
    z0 = torch.zeros(1, 64, 16)
    z1 = z0.clone()
    z1[0, 1 * 8 + 1, :] = 3.0
    for r in (5, 6):
        for c in (5, 6):
            z1[0, r * 8 + c, :] = 3.0
    alpha, rst_t, _ = detect_latent_edit_mask_tensor(z0, z1, 8, 8, use_edge=False, min_tokens=2)
    assert not bool(rst_t.item())
    a2d = alpha.view(8, 8)
    assert a2d[1, 1].item() == 0.0
    assert a2d[5:7, 5:7].mean().item() > 0.85


def test_dual_encoder_anchor_reset():
    im0 = Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8))
    im_glob = Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8))
    anc_rgb = np.full((64, 64, 3), 100.0, dtype=np.float32)
    anc_lat = torch.zeros(1, 4, 1, 8, 8)
    new_rgb, new_lat, reset = update_dual_encoder_anchors(anc_rgb, anc_lat, im0, im_glob, torch.ones_like(anc_lat))
    assert reset and np.allclose(new_rgb, 200.0) and torch.allclose(new_lat, torch.ones_like(anc_lat))
    assert blend_dual_encoder_rgb(anc_rgb, im_glob, lambda_anchor=0.90).size == (64, 64)


def test_adaptive_lambda_spatially_varying_blending():
    z0 = torch.zeros(1, 64, 8)
    cfg = PABConfig(detector="latent", adaptive_lambda=True, lambda_min=0.70, lambda_max=0.96, age_decay=0.50)
    anchor = ProgressiveAnchor(z0, 128, 128, 8, 8, config=cfg)
    z1 = z0.clone()
    for r in (5, 6):
        for c in (5, 6):
            z1[0, r * 8 + c, :] = 3.0
    assert not anchor.commit_turn(1, z0, z1)
    c2d = anchor.token_confidence.view(8, 8)
    assert c2d[0, 0].item() > 0.99
    assert c2d[5:7, 5:7].mean().item() < 0.25
    blended = anchor.blend_conditioning(torch.full((1, 64, 8), 10.0), turn_idx=1)
    assert abs(blended[0, 0, 0].item() - 0.40) < 1e-2
    assert anchor.commit_turn(2, z1, torch.full_like(z1, 5.0))
    assert torch.allclose(anchor.token_confidence, torch.ones_like(anchor.token_confidence))
