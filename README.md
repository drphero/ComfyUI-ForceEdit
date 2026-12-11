# ComfyUI-ForceEdit

Native ComfyUI nodes for [ForceEdit](https://github.com/ming053l/ForceEdit), a method for long multi-turn image editing. The nodes provide:
- **Progressive Anchor Blending (PAB)**: one constant-memory anchor that keeps untouched regions clean while edits accumulate.
- **Debiased Self-Forcing (DSF) LoRAs**, converted so ComfyUI's own LoRA loader applies them (see [DSF LoRAs](#dsf-loras)).

They run on ComfyUI's own model loaders, samplers and memory management, so no diffusers pipeline is involved.

Requires ComfyUI ≥ 0.48.2.

## Status

Tested on an RTX 4090 (24 GB) with ComfyUI 0.48.2:
- **FLUX.2-klein-4B**: a 10-turn chain at 512 px gives results close to ForceEdit's own diffusers pipeline: similar fidelity to the source, and no anchor resets on either side.
- **flux-3-image-klein, FLUX.1-Kontext-dev, Fibo-2.0-edit-turbo, Qwen-Image-2.1-Turbo, JoyAI-Image-Edit and SenseNova-U1.6**: the chain workflows run with the converted LoRAs, and the per-turn workflows reproduce the chains' turns exactly.
- **Qwen-Image-Edit-2511**: the chain workflow ran with ForceEdit's original LoRA. The converted LoRA was checked layer by layer (identical weight updates) but not rendered.

Not run yet: the FLUX.2-klein-9B workflows. SenseNova-U1.5 has a converted LoRA but no example workflow.

## Backbones

| Backbone | ComfyUI model | How the reference enters | PAB variant | DSF LoRA (`forceedit_<name>.safetensors`) | LoRA strength |
|---|---|---|---|---|---|
| FLUX.2-klein 4B / 9B | `Flux2` | `ReferenceLatent` | latent | `flux2_klein_4b`, `flux2_klein_9b` | 0.75 |
| flux-3-image-klein | `Flux3` | `ReferenceLatent` | latent | `flux3_image_klein` | 1.0 |
| FLUX.1-Kontext-dev | `Flux` | `ReferenceLatent` | latent | `flux1_kontext_dev` | 1.0 |
| Fibo-2.0-edit-turbo | `Fibo2` | `TextEncodeFibo2` + Set Reference Latent | latent | `fibo_20_edit_turbo` | 1.0 |
| Qwen-Image-Edit-2511 | `QwenImage` | `TextEncodeQwenImageEditPlus` (no VAE) + `ReferenceLatent` | dual encoder | `qwen_image_edit_2511` | 0.75 |
| Qwen-Image-2.1-Turbo | `QwenImage21` | `TextEncodeQwenImage21` + Set Reference Latent | dual encoder | `qwen_image_21_turbo` | 1.0 |
| JoyAI-Image-Edit | `JoyImage` | `TextEncodeJoyImageEdit` (no VAE) + `ReferenceLatent` | dual encoder | `joyai_image_edit` | 1.0 |
| SenseNova-U1.5 / U1.6 | `SenseNovaU15` | `HiDream-O1 Reference Images` | pixel (VAE-free) | `sensenova_u15_8b`, `sensenova_u16_8b` | 1.0 |

Other edit models that take their reference through `ReferenceLatent` fall back to the generic latent variant. GLM-Image isn't loadable in ComfyUI, so it isn't covered.

**PAB variants:**
- **Latent**: the anchor lives in the model's latent space, as in ForceEdit's `ForceEditSession`. These are the only backbones that support `passing = latent` and the `latent` detector (FLUX.2-format latents only).
- **Dual encoder**: these editors also show the reference image to a vision-language encoder, so PAB keeps an RGB anchor alongside the latent one (`update_dual_encoder_anchors`).
- **Pixel**: VAE-free models are anchored directly in RGB.

## Install

From ComfyUI-Manager, search for **ForceEdit**, or with comfy-cli:

```bash
comfy node install comfyui-forceedit
```

Or from source:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/drphero/ComfyUI-ForceEdit
pip install -r ComfyUI-ForceEdit/requirements.txt
```

## Nodes

- **ForceEdit Multi-Turn Sampler**: a whole chain in one node.
  - Instructions go one per line, or as ForceEdit chain JSON.
  - Each turn blends, encodes with the backbone's own edit encoder, samples, decodes and commits.
  - Turn *i* uses `seed + 1009·i`, like ForceEdit's `run_chain`.
  - Choose the `flux2` scheduler for FLUX.2-klein; it is the resolution-aware schedule ForceEdit samples with.
  - Connect `sigmas` (from ManualSigmas, for example) to sample on a fixed schedule instead of `steps` and `scheduler`. The Qwen-Image-2.1-Turbo workflows use the 8-step schedule from ComfyUI's official Turbo template.
  - Use `output = final` for long chains.
- **ForceEdit PAB Init / Blend / Commit**: the same loop, one turn at a time, so you can inspect, mask or change models between turns.
  - Init: source → `pab`.
  - Blend: `pab` → anchored `reference_latent` and `reference_image`. Wire these into the backbone's edit encoder; the latent also serves as the sampler's latent at denoise 1.0.
  - Commit: `pab` + decoded output (+ sampler latent, VAE, optional `edit_mask`) → next `pab`, the turn's image, the committed-edit mask, and `was_reset`.
  - The `pab` state is never modified in place, so re-running a later turn with a new prompt is safe.
- **ForceEdit Set Reference Latent**: Qwen-Image-2.1 and Fibo 2.0 encode their reference image themselves and need their VAE connected to do it. This node swaps the latent they produced for the exact PAB-blended one. For Qwen-Image-Edit-2511 and JoyAI, leave the encoder's VAE input empty (so it adds no reference latent) and attach PAB Blend's latent with ComfyUI's ReferenceLatent instead.
- **ForceEdit PAB Preview**: tints the committed edit.

`lambda_anchor = 0` turns PAB off, which gives a vanilla chain for A/B comparison.

## DSF LoRAs

ForceEdit's LoRAs ([ming0531/ForceEdit](https://huggingface.co/ming0531/ForceEdit)) were trained with diffusers module names, which ComfyUI's LoRA loader can't map for flux-3, Fibo 2.0, JoyAI or SenseNova. [theunlikely/ForceEdit-ComfyUI](https://huggingface.co/theunlikely/ForceEdit-ComfyUI) holds the same LoRAs converted to ComfyUI's layer names, as `forceedit_<name>.safetensors`. Put them in `models/loras` and apply them with ComfyUI's **LoraLoaderModelOnly** at the strength in the table above (ForceEdit's recommended scale). The example workflows link each file, so ComfyUI offers to download a missing one.

The conversion doesn't change what the LoRA does. Where ComfyUI fuses projections that the LoRA trained separately (query, key and value in one weight), their LoRAs are stacked into one of rank 48 whose updates are identical to the originals. `scripts/convert_loras.py` rebuilds the files from ForceEdit's repo and checks each against the original. It needs a ComfyUI checkout but no model weights or GPU:

```bash
python scripts/convert_loras.py --comfyui /path/to/ComfyUI --out ./forceedit-comfyui
```

## Example workflows

`example_workflows/` holds two workflows per backbone: `<backbone>_chain` runs the whole chain in one Multi-Turn Sampler, and `<backbone>_per_turn` wires each turn by hand (one titled group per turn) with that backbone's own edit conditioning, so you can inspect, mask or change a turn. The per-turn graphs show each wiring from the table above: ReferenceLatent for the FLUX family, an encoder without a VAE plus ReferenceLatent for Qwen-Image-Edit-2511 and JoyAI, Set Reference Latent for Qwen-Image-2.1 and Fibo 2.0, and HiDream-O1 Reference Images into SenseNova Conditioning for SenseNova. They use the model files from ComfyUI's official templates for each backbone. Each workflow has two notes: model links (sizes and where each file goes) and usage. ComfyUI offers to download any missing model file, except those from gated repos (FLUX.2-klein-9B and flux-3-image-klein): accept their license on Hugging Face and download them yourself. Open them from the Templates menu (under Extensions → ComfyUI-ForceEdit) or drag a file onto the canvas, then set `source.png` to your image. To regenerate them, run `python scripts/build_example_workflows.py <ComfyUI URL>` against a running ComfyUI with this pack installed; it reads widget order from `/object_info`.

## Development

`scripts/` (LoRA conversion, workflow generation, vendor sync) and `tests/` are in the GitHub repo only; the Comfy Registry package leaves them out (`.comfyignore`). Pushing a `pyproject.toml` change to `main` publishes a new version to the registry through `.github/workflows/publish_action.yml`, which needs a `REGISTRY_ACCESS_TOKEN` secret holding a registry publishing key.

### Tests

```bash
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests
```

The tests need no model weights: stand-in VAEs and samplers exercise every PAB path. Without `COMFYUI_PATH` the node-level tests are skipped.

## Credits

`forceedit_nodes/vendor/forceedit/` holds unmodified copies of ForceEdit's `config.py`, `pab.py` and `image_ops.py` (Apache-2.0); see `NOTICE`. Refresh them with `python scripts/sync_vendor.py /path/to/ForceEdit`. If you use ForceEdit, please cite the ForceEdit paper.
