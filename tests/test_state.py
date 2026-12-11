"""Init / Blend / Commit on stand-in VAEs: no ComfyUI and no model weights needed."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from forceedit_nodes.families import FAMILIES, detect_family
from forceedit_nodes.latents import latent_to_tokens, quantize_image, tokens_to_latent, working_size
from forceedit_nodes.state import blend, commit, init_state, make_config

H = W = 64


class AffineFormat:
    """Like ComfyUI's Flux/Wan latent formats: process_in is per-channel affine."""

    def __init__(self, channels, ndim=4):
        shape = (1, channels) + (1,) * (ndim - 2)
        self.shift = torch.linspace(-0.3, 0.4, channels).view(shape)
        self.scale = torch.linspace(0.5, 2.0, channels).view(shape)

    def process_in(self, x):
        return (x - self.shift) * self.scale

    def process_out(self, x):
        return x / self.scale + self.shift


def fake_vae(five_d=False):
    """8x downsample encoder with 6 channels and its nearest-neighbour decoder."""

    def encode(image):
        x = F.avg_pool2d(image.movedim(-1, 1), 8)
        z = torch.cat([x, 1.0 - x], dim=1)
        return z.unsqueeze(2) if five_d else z

    def decode(z):
        if z.ndim == 5:
            z = z[:, :, 0]
        return F.interpolate(z[:, :3], scale_factor=8, mode="nearest").movedim(1, -1).clamp(0, 1)

    return encode, decode


def source():
    g = torch.Generator().manual_seed(0)
    return quantize_image(0.45 + 0.05 * torch.rand(1, H, W, 3, generator=g))


def local_edit(image, drift=0.0):
    out = (image + drift).clone()
    out[:, 8:24, 8:24] = torch.tensor([0.95, 0.15, 0.15])
    return quantize_image(out)


def cfg_for(family, **kw):
    return make_config(FAMILIES[family], **kw)


def test_token_round_trip_4d_and_5d():
    for shape in [(1, 6, 8, 4), (1, 16, 1, 8, 4)]:
        x = torch.randn(shape)
        tokens = latent_to_tokens(x)
        assert tokens.shape == (1, 32, shape[1])
        assert torch.equal(tokens_to_latent(tokens, x.shape), x)


def test_working_size_rounds_to_family_multiple():
    assert working_size(1000, 750, 0, 16) == (992, 752)
    h, w = working_size(3000, 2000, 1.0, 32)
    assert h % 32 == 0 and w % 32 == 0 and abs(h * w - 1024 * 1024) < 0.1 * 1024 * 1024


def test_blend_in_raw_space_equals_blend_in_processed_space():
    encode, _ = fake_vae()
    fmt = AffineFormat(6)
    state = init_state(FAMILIES["flux"], cfg_for("flux"), source(), fmt, encode)
    state, _, _ = commit(state, local_edit(source(), drift=0.03), encode=encode)
    ref, _ = blend(state)
    lam = state.cfg.lambda_anchor
    raw_anchor = fmt.process_out(tokens_to_latent(state.anchor.z_anchor, state.latent.shape))
    expected = torch.lerp(state.latent, raw_anchor, lam)
    assert torch.allclose(ref, expected, atol=1e-5)


def test_commit_never_mutates_its_input_state():
    encode, _ = fake_vae()
    state = init_state(FAMILIES["flux2"], cfg_for("flux2"), source(), AffineFormat(6), encode)
    anchor_before = state.anchor.z_anchor.clone()
    new_state, _, _ = commit(state, local_edit(source()), encode=encode)
    assert state.turn_idx == 0 and new_state.turn_idx == 1
    assert torch.equal(state.anchor.z_anchor, anchor_before)
    assert not torch.equal(new_state.anchor.z_anchor, anchor_before)


def test_pixel_passing_commits_local_edits_and_resets_on_global_ones():
    encode, _ = fake_vae()
    src = source()
    state = init_state(FAMILIES["flux2"], cfg_for("flux2"), src, AffineFormat(6), encode)
    src_latent = state.latent

    state, out, mask = commit(state, local_edit(src, drift=0.04), encode=encode)
    assert mask.shape == (1, H, W)
    assert mask[0, 12:20, 12:20].mean() > 0.9, "the edited square is committed"
    assert mask[0, 48:, 48:].max() < 0.05, "the untouched corner is not"
    assert state.reset_turns == []

    ref, _ = blend(state)
    corner = (slice(None), slice(None), slice(6, 8), slice(6, 8))
    assert (ref[corner] - src_latent[corner]).abs().mean() < 0.2 * (state.latent[corner] - src_latent[corner]).abs().mean(), \
        "the drifted background is pulled back to the source"

    state, _, mask = commit(state, quantize_image(torch.full((1, H, W, 3), 0.95)), encode=encode)
    assert state.reset_turns == [2] and mask.min() > 0.99


def test_closed_latent_passing_emits_the_decoded_anchor_and_caches_keep_turns():
    encode, decode = fake_vae()
    src = source()
    state = init_state(FAMILIES["flux2"], cfg_for("flux2", passing="latent"), src, AffineFormat(6), encode)
    edited = local_edit(src)
    state, out1, _ = commit(state, edited, encode(edited), decode=decode)
    assert torch.allclose(out1, quantize_image(decode(state.latent)))
    # A keep turn reproduces the same frame: nothing to commit, so the cached anchor frame comes back.
    state, out2, _ = commit(state, out1, encode(out1), decode=decode)
    state, out3, _ = commit(state, out1, encode(out1), decode=decode)
    assert out3 is state.anchor_image
    assert torch.equal(out2, out3)


def test_dual_encoder_keeps_rgb_and_5d_latent_anchors():
    encode, _ = fake_vae(five_d=True)
    src = source()
    state = init_state(FAMILIES["qwen_image"], cfg_for("qwen_image"), src, AffineFormat(6, ndim=5), encode)
    state, _, mask = commit(state, local_edit(src, drift=0.02), encode=encode)
    assert state.anchor_latent.ndim == 5
    assert np.abs(state.anchor_rgb[12:20, 12:20] - [242, 38, 38]).max() < 8, "edit committed to the RGB anchor"
    assert np.abs(state.anchor_rgb[48:, 48:] - src[0, 48:, 48:].numpy() * 255).max() < 1e-3, "background kept"
    assert mask[0, 12:20, 12:20].mean() > 0.9 and mask[0, 48:, 48:].max() < 0.05

    ref_latent, ref_image = blend(state)
    assert ref_latent.shape == state.latent.shape and ref_image.shape == (1, H, W, 3)
    drift_now = (state.image[0, 48:, 48:] - src[0, 48:, 48:]).abs().mean()
    drift_ref = (ref_image[0, 48:, 48:] - src[0, 48:, 48:]).abs().mean()
    assert drift_ref < 0.2 * drift_now


def test_pixel_space_family_needs_no_vae():
    src = source()
    state = init_state(FAMILIES["sensenova"], cfg_for("sensenova"), src)
    ref_latent, ref_image = blend(state)
    assert ref_latent is None and torch.equal(ref_image, src)
    state, out, mask = commit(state, local_edit(src, drift=0.04))
    assert mask[0, 12:20, 12:20].mean() > 0.9 and mask[0, 48:, 48:].max() < 0.05
    _, ref_image = blend(state)
    assert (ref_image[0, 48:, 48:] - src[0, 48:, 48:]).abs().mean() < 0.012


def test_external_edit_mask_forces_a_commit():
    encode, _ = fake_vae()
    src = source()
    state = init_state(FAMILIES["flux"], cfg_for("flux"), src, AffineFormat(6), encode)
    out = src.clone()
    out[:, 40:56, 40:56] += 0.01  # below the detector threshold
    forced = np.zeros((H, W), dtype=np.float32)
    forced[40:56, 40:56] = 1.0
    _, _, mask = commit(state, quantize_image(out), encode=encode, edit_mask=forced)
    _, _, unforced = commit(state, quantize_image(out), encode=encode)
    assert mask[0, 44:52, 44:52].mean() > 0.9
    assert unforced[0, 44:52, 44:52].max() < 0.05


def test_config_guards():
    with pytest.raises(ValueError):
        make_config(FAMILIES["qwen_image"], passing="latent")
    assert make_config(FAMILIES["joyimage"], detector="latent").detector == "lab"
    assert make_config(FAMILIES["fibo2"], detector="latent").detector == "latent"


def _stub_model(config):
    class Inner:
        model_config = config

    class Patcher:
        model = Inner()

    return Patcher()


def test_family_detection_follows_the_config_mro():
    Flux = type("Flux", (), {})
    Flux2 = type("Flux2", (Flux,), {})
    Flux3 = type("Flux3", (Flux2,), {})
    FluxSchnell = type("FluxSchnell", (Flux,), {})
    QwenImage21 = type("QwenImage21", (), {})
    assert detect_family(_stub_model(Flux3())).name == "flux2"
    assert detect_family(_stub_model(FluxSchnell())).name == "flux"
    assert detect_family(_stub_model(QwenImage21())).name == "qwen_image21"

    latent16 = type("LF", (), {"latent_channels": 16, "spacial_downscale_ratio": 8})
    pixel = type("LF", (), {"latent_channels": 3, "spacial_downscale_ratio": 1})
    assert detect_family(_stub_model(type("Mystery", (), {"latent_format": latent16})())).name == "generic"
    with pytest.raises(ValueError):
        detect_family(_stub_model(type("MysteryPixel", (), {"latent_format": pixel})()))
