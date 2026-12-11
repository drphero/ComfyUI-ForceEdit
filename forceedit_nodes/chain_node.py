"""Multi-Turn Sampler: a whole ForceEdit chain in one node, for chains too long to wire turn by turn."""
from __future__ import annotations

import json

import torch

import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.utils
from comfy_api.latest import io

from .encoders import encode_turn
from .pab_nodes import PAB, config_inputs, sampler_latent, start_chain, vae_codec
from .state import blend, commit


def parse_instructions(text: str) -> list[str]:
    """One instruction per line, or ForceEdit chain JSON (a list, or {"turns": [{"instruction": ...}]})."""
    stripped = text.strip()
    if stripped.startswith(("[", "{")):
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            obj = obj["turns"]
        if obj and isinstance(obj[0], dict) and "turns" in obj[0]:
            obj = obj[0]["turns"]  # examples/example_chain.json wraps one chain in a list
        return [str(t["instruction"] if isinstance(t, dict) else t) for t in obj]
    return [line.strip() for line in stripped.splitlines() if line.strip()]


FLUX2_SCHEDULER = "flux2"


def sample_turn(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, size, sigmas=None):
    """One denoise from pure noise, as KSampler does. Given sigmas replace steps and scheduler; scheduler 'flux2'
    uses Flux2Scheduler's resolution-aware sigmas."""
    if sigmas is not None:
        scheduler = "simple"
    elif scheduler == FLUX2_SCHEDULER:
        from comfy_extras.nodes_flux import Flux2Scheduler

        sigmas = Flux2Scheduler.execute(steps=steps, width=size[1], height=size[0]).result[0]
        scheduler = "simple"
    noise = comfy.sample.prepare_noise(latent, seed)
    return comfy.sample.sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent,
                               denoise=1.0, sigmas=sigmas, seed=seed)


class ForceEditMultiTurnSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ForceEditMultiTurnSampler",
            display_name="ForceEdit Multi-Turn Sampler",
            category="ForceEdit",
            description="Run a full ForceEdit chain (PAB blend, edit, commit per instruction) on ComfyUI's own models.",
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.Image.Input("image", tooltip="Source image I_0."),
                io.String.Input("instructions", multiline=True,
                                tooltip="One edit per line, or ForceEdit chain JSON."),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                             tooltip="Turn i uses seed + 1009 * i, as ForceEdit's run_chain does."),
                io.Int.Input("steps", default=4, min=1, max=1000),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
                io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS, default="euler"),
                io.Combo.Input("scheduler", options=[FLUX2_SCHEDULER, *comfy.samplers.KSampler.SCHEDULERS], default="simple",
                               tooltip="'flux2' is Flux2Scheduler's resolution-aware schedule, which FLUX.2-klein "
                                       "and ForceEdit's own sampler use."),
                io.Sigmas.Input("sigmas", optional=True,
                                tooltip="Custom sigmas, e.g. from ManualSigmas; when connected they replace steps and "
                                        "scheduler. Qwen-Image-2.1-Turbo uses a fixed 8-step schedule this way."),
                io.Float.Input("guidance", default=2.5, min=0.0, max=100.0, step=0.1,
                               tooltip="FLUX guidance embedding (FLUX.1-Kontext); ignored by other backbones."),
                io.Float.Input("megapixels", default=0.0, min=0.0, max=16.0, step=0.01,
                               tooltip="Working size. 0 keeps the source size."),
                io.Combo.Input("output", options=["all turns", "final"], default="all turns",
                               tooltip="'all turns' returns I_0 .. I_E as a batch."),
                *config_inputs(),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                PAB.Output(display_name="pab"),
            ],
        )

    @classmethod
    def execute(cls, model, clip, vae, image, instructions, seed, steps, cfg, sampler_name, scheduler,
                guidance, megapixels, output, sigmas=None, **params) -> io.NodeOutput:
        prompts = parse_instructions(instructions)
        if not prompts:
            raise ValueError("Give at least one instruction.")
        state = start_chain(model, image, vae, megapixels, **params)
        encode, decode = vae_codec(vae)
        frames = [state.image]
        pbar = comfy.utils.ProgressBar(len(prompts))
        for idx, prompt in enumerate(prompts):
            comfy.model_management.throw_exception_if_processing_interrupted()
            ref_latent, ref_image = blend(state)
            positive, negative = encode_turn(state.family, clip, vae, prompt, ref_latent, ref_image, guidance)
            latent = torch.zeros_like(sampler_latent(state, ref_latent))
            sampled = sample_turn(model, seed + idx * 1009, steps, cfg, sampler_name, scheduler, positive, negative, latent,
                                  (state.height, state.width), sigmas)
            sampled = sampled.to(comfy.model_management.intermediate_device())
            state, frame, _ = commit(state, decode(sampled), sampled, encode, decode)
            # Long chains with output="final" keep only the latest frame in memory.
            frames = frames + [frame] if output == "all turns" else [frame]
            pbar.update(1)
        return io.NodeOutput(torch.cat(frames, dim=0), state)
