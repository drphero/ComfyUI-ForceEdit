#!/usr/bin/env python3
"""Write example_workflows/*.json as UI-format workflows, which ComfyUI's templates menu opens.

Usage: python scripts/build_example_workflows.py [http://127.0.0.1:8188 | object_info.json]

Widget order comes from a running ComfyUI's /object_info (with this node pack installed), or a saved
copy of it. Model filenames, steps, CFG and model patches follow each backbone's official ComfyUI
template. DSF LoRAs are ForceEdit's, converted for ComfyUI's own LoRA loader (scripts/convert_loras.py) and
hosted at LORA_REPO, at ForceEdit's recommended strength. Every loader node carries its file's download link
(MODEL_FILES), and each workflow gets two notes: model links with sizes and storage locations, and usage.
"""
import json
import sys
import urllib.request
from pathlib import Path

from convert_loras import BACKBONES

OUT = Path(__file__).resolve().parent.parent / "example_workflows"
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
OBJECT_INFO = {}
LORA_REPO = "theunlikely/ForceEdit-ComfyUI"

# Every model file the workflows load: (models folder, download URL, size in bytes). URLs are from each model's
# official ComfyUI template. Loader nodes carry these as download links (ComfyUI offers to fetch missing files),
# and each workflow's "Model links" note lists them.
MODEL_FILES = {
    "flux-2-klein-4b-fp8.safetensors": ("diffusion_models", "https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/resolve/main/flux-2-klein-4b-fp8.safetensors", 4070624520),
    "qwen_3_4b.safetensors": ("text_encoders", "https://huggingface.co/Comfy-Org/flux2-klein/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors", 8044982048),
    "flux2-vae.safetensors": ("vae", "https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors", 336213556),
    "flux-2-klein-9b.safetensors": ("diffusion_models", "https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/resolve/main/flux-2-klein-9b.safetensors", 18157185168),
    "qwen_3_8b_fp8mixed.safetensors": ("text_encoders", "https://huggingface.co/Comfy-Org/flux2-klein-9B/resolve/main/split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors", 8664848742),
    "flux3-image-klein-int8-convrot.safetensors": ("diffusion_models", "https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy/resolve/main/diffusion_models/flux3-image-klein-int8-convrot.safetensors", 5827874779),
    "qwen3vl_4b_int8_convrot.safetensors": ("text_encoders", "https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy/resolve/main/text_encoders/qwen3vl_4b_int8_convrot.safetensors", 4858559240),
    "flux1-dev-kontext_fp8_scaled.safetensors": ("diffusion_models", "https://huggingface.co/Comfy-Org/flux1-kontext-dev_ComfyUI/resolve/main/split_files/diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors", 11904640136),
    "clip_l.safetensors": ("text_encoders", "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors", 246144152),
    "t5xxl_fp8_e4m3fn_scaled.safetensors": ("text_encoders", "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn_scaled.safetensors", 5157348688),
    "ae.safetensors": ("vae", "https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors", 335304388),
    "fibo2_edit_turbo_int8_convrot.safetensors": ("diffusion_models", "https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors", 8408562474),
    "qwen3vl_4b_bf16.safetensors": ("text_encoders", "https://huggingface.co/Comfy-Org/Fibo-2.0/resolve/main/text_encoders/qwen3vl_4b_bf16.safetensors", 8875719384),
    "qwen_image_edit_2511_fp8mixed.safetensors": ("diffusion_models", "https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors", 20533762817),
    "qwen_2.5_vl_7b_fp8_scaled.safetensors": ("text_encoders", "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", 9384670680),
    "qwen_image_vae.safetensors": ("vae", "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors", 253806246),
    "qwen_image_2.1_turbo_int8_convrot.safetensors": ("diffusion_models", "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors", 7256787829),
    "qwen3vl_8b_int8_convrot.safetensors": ("text_encoders", "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors", 9350798360),
    "qwen_image_2.1_vae_bf16.safetensors": ("vae", "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors", 675509688),
    "joyai_image_edit_int8_convrot.safetensors": ("diffusion_models", "https://huggingface.co/Comfy-Org/JoyAI-Image-Edit/resolve/main/diffusion_models/joyai_image_edit_int8_convrot.safetensors", 16433221208),
    "qwen3vl_8b_joyimage_edit_int8_convrot.safetensors": ("text_encoders", "https://huggingface.co/Comfy-Org/JoyAI-Image-Edit/resolve/main/text_encoders/qwen3vl_8b_joyimage_edit_int8_convrot.safetensors", 10064089100),
    "wan_2.1_vae.safetensors": ("vae", "https://huggingface.co/Comfy-Org/JoyAI-Image-Edit/resolve/main/vae/wan_2.1_vae.safetensors", 253815318),
    "sensenova_u1.6_8b_mot_int8_convrot.safetensors": ("checkpoints", "https://huggingface.co/Comfy-Org/SenseNova-U1/resolve/main/checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors", 17628895236),
    "sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors": ("loras", "https://huggingface.co/Comfy-Org/SenseNova-U1/resolve/main/loras/sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors", 814855596),
}
# ForceEdit's LoRAs, converted by convert_loras.py and hosted at LORA_REPO.
LORA_SIZES = {
    "flux2_klein_4b": 54088128, "flux2_klein_9b": 99643976, "flux1_kontext_dev": 141981168,
    "flux3_image_klein": 59201504, "fibo_20_edit_turbo": 86047064, "qwen_image_edit_2511": 94503912,
    "qwen_image_21_turbo": 33589200, "joyai_image_edit": 63092248, "sensenova_u15_8b": 101918224,
    "sensenova_u16_8b": 101918224,
}
for _subfolder, _size in LORA_SIZES.items():
    _name = BACKBONES[_subfolder].output_name
    MODEL_FILES[_name] = ("loras", f"https://huggingface.co/{LORA_REPO}/resolve/main/{_name}", _size)
# Gated on Hugging Face: users accept the license there and download these themselves (ComfyUI's downloader can't).
GATED_REPOS = {"black-forest-labs/FLUX.2-klein-9B", "black-forest-labs/flux-3-image-klein-comfy"}


def _repo(url):
    return url.removeprefix("https://huggingface.co/").split("/resolve/")[0]


FOLDER_ORDER = ("diffusion_models", "checkpoints", "text_encoders", "vae", "loras")


def load_object_info(source):
    if source.startswith("http"):
        with urllib.request.urlopen(source.rstrip("/") + "/object_info") as r:
            return json.load(r)
    return json.loads(Path(source).read_text())


def node_inputs(class_type):
    """[(name, spec, options)] in the order ComfyUI defines them: required, then optional."""
    info = OBJECT_INFO[class_type]
    order = info.get("input_order") or {sec: list(info["input"].get(sec, {})) for sec in ("required", "optional")}
    out = []
    for section in ("required", "optional"):
        for name in order.get(section, []):
            spec = info["input"][section][name]
            out.append((name, spec[0], spec[1] if len(spec) > 1 else {}))
    return out


def is_widget(spec, options):
    return (isinstance(spec, list) or spec in WIDGET_TYPES) and not options.get("forceInput")


def default_value(spec, options):
    if "default" in options:
        return options["default"]
    if isinstance(spec, list):
        return spec[0] if spec else None
    if spec == "COMBO":
        return (options.get("options") or [None])[0]
    return {"INT": 0, "FLOAT": 0.0, "STRING": "", "BOOLEAN": False}[spec]


NOTE_HEIGHT = 640
# Opening view: ComfyUI otherwise fits the whole graph, which for the per-turn graphs is a zoom too low to draw
# note text. Margins clear the sidebar and top bar that overlap the canvas.
START_SCALE, START_MARGIN = 0.75, 90


def to_ui(api, lanes=None, lane_titles=None, notes=()):
    """API-format graph -> UI-format workflow.

    Nodes are laid out left to right by dependency depth within their lane; lane 0 (loaders, setup) is the top
    row and each further lane (one per turn) is a row below it, framed by a titled group. `notes` are
    (title, markdown) pairs, placed as MarkdownNote nodes left of the top row.
    """
    lanes = lanes or {}
    depth = {}

    def node_depth(nid):
        if nid not in depth:
            ups = [v[0] for v in api[nid]["inputs"].values() if isinstance(v, list)]
            depth[nid] = 1 + max((node_depth(u) for u in ups), default=-1)
        return depth[nid]

    for nid in api:
        node_depth(nid)
    nodes, links, placed = {}, [], {}  # placed[lane] = [(nid, column, height)]
    lane_of = {nid: lanes.get(nid, 0) for nid in api}
    column = {}

    def lane_column(nid):
        """Depth counting only links from the same lane, so every row starts at the left edge."""
        if nid not in column:
            ups = [v[0] for v in api[nid]["inputs"].values() if isinstance(v, list) and lane_of[v[0]] == lane_of[nid]]
            column[nid] = 1 + max((lane_column(u) for u in ups), default=-1)
        return column[nid]
    for order, nid in enumerate(sorted(api, key=lambda n: (depth[n], int(n)))):
        node = api[nid]
        kind = node["class_type"]
        slots, widgets = [], []

        def add_input(name, spec, options):
            value = node["inputs"].get(name)
            if isinstance(value, list) or not is_widget(spec, options):
                slots.append({"name": name, "type": spec if isinstance(spec, str) else "COMBO", "link": None,
                              "_src": value if isinstance(value, list) else None})
                return
            widgets.append(default_value(spec, options) if value is None else value)
            if options.get("control_after_generate"):
                widgets.append("fixed")
            if options.get("image_upload"):
                widgets.append("image")

        for name, spec, options in node_inputs(kind):
            if spec == "COMFY_AUTOGROW_V3":
                # Growable slot lists (e.g. images.image_1, images.image_2, ...): the connected ones, then one free
                # slot, as the frontend keeps them.
                template = options["template"]
                (sub_spec, _), = template["input"]["required"].values()
                names = template.get("names") or [f"{template['prefix']}{i}" for i in range(template["max"])]
                used = [n for n in names if f"{name}.{n}" in node["inputs"]]
                free = [n for n in names if n not in used][:1]
                for sub in used + free:
                    add_input(f"{name}.{sub}", sub_spec, {})
            elif spec == "COMFY_DYNAMICCOMBO_V3":
                # A dropdown whose choice adds inputs, serialized as `name` plus `name.<input>`.
                choice = node["inputs"].get(name, options["options"][0]["key"])
                widgets.append(choice)
                chosen = next(o for o in options["options"] if o["key"] == choice)
                for section in ("required", "optional"):
                    for sub, sub_spec in chosen["inputs"].get(section, {}).items():
                        add_input(f"{name}.{sub}", sub_spec[0], sub_spec[1] if len(sub_spec) > 1 else {})
            else:
                add_input(name, spec, options)
        info = OBJECT_INFO[kind]
        outputs = [{"name": n, "type": t, "links": []} for n, t in zip(info["output_name"], info["output"])]
        multiline = any(isinstance(w, str) and "\n" in w for w in widgets)
        height = 370 if kind == "LoadImage" else 60 + 26 * (len(slots) + len(widgets) + len(outputs)) + (160 if multiline else 0)
        lane = lane_of[nid]
        placed.setdefault(lane, []).append((nid, lane_column(nid), height))
        nodes[nid] = {"id": int(nid), "type": kind, "pos": [0, 0], "size": [360, height], "flags": {}, "order": order,
                      "mode": 0, "inputs": slots, "outputs": outputs,
                      "properties": {"Node name for S&R": kind}, "widgets_values": widgets}
        files = [v for v in node["inputs"].values() if isinstance(v, str) and v in MODEL_FILES]
        if files:  # the frontend offers to download missing ones
            nodes[nid]["properties"]["models"] = [
                {"name": f, "url": MODEL_FILES[f][1], "directory": MODEL_FILES[f][0]} for f in files]
        if node["_meta"]["title"] != kind:
            nodes[nid]["title"] = node["_meta"]["title"]
    for nid, node in nodes.items():
        for slot_index, slot in enumerate(node["inputs"]):
            src = slot.pop("_src")
            if not isinstance(src, list):
                continue
            link_id = len(links) + 1
            src_node = nodes[src[0]]
            slot["link"] = link_id
            src_node["outputs"][src[1]]["links"].append(link_id)
            links.append([link_id, src_node["id"], src[1], node["id"], slot_index, slot["type"]])
    for node in nodes.values():
        for out in node["outputs"]:
            out["links"] = out["links"] or None
    note_ids = []
    for i, (title, text) in enumerate(notes):
        note_id = max(int(n) for n in api) + 1 + i
        note_ids.append(note_id)
        nodes[str(note_id)] = {"id": note_id, "type": "MarkdownNote", "pos": [-480 * (len(notes) - i), 0],
                               "size": [440, NOTE_HEIGHT], "flags": {}, "order": len(api) + i, "mode": 0,
                               "inputs": [], "outputs": [], "title": title, "properties": {},
                               "widgets_values": [text], "color": "#222", "bgcolor": "#000"}
    groups, lane_y = [], 0
    for lane in sorted(placed):
        column_y, bottom, right = {}, lane_y + (NOTE_HEIGHT if lane == 0 and notes else 0), 0
        for nid, column, height in placed[lane]:
            x, y = column * 420, column_y.get(column, lane_y)
            column_y[column] = y + height + 60
            nodes[nid]["pos"] = [x, y]
            bottom, right = max(bottom, y + height), max(right, x + 360)
        if lane and lane_titles:
            groups.append({"id": len(groups) + 1, "title": lane_titles.get(lane, f"Turn {lane}"),
                           "bounding": [-30, lane_y - 80, right + 60, bottom - lane_y + 110],
                           "color": "#3f789e", "font_size": 24, "flags": {}})
        lane_y = bottom + 160
    extra = {}
    if notes:  # open on the notes and the setup row
        left = 480 * len(notes)
        extra["ds"] = {"scale": START_SCALE,
                       "offset": [left + START_MARGIN / START_SCALE, START_MARGIN / START_SCALE]}
    return {"last_node_id": max([int(n) for n in api] + note_ids), "last_link_id": len(links),
            "nodes": list(nodes.values()),
            "links": links, "groups": groups, "config": {}, "extra": extra, "version": 0.4}

# examples/example_chain.json from ForceEdit: local edits with keep turns in between.
CHAIN = "\n".join([
    "Add a small potted fern on the wooden side table.",
    "Keep the image as is.",
    "Change the throw pillow on the sofa to warm terracotta linen.",
    "Keep the image as is.",
    "Remove the coffee mug from the table.",
])

# Qwen-Image-2.1-Turbo's 8-step schedule, from ComfyUI's official Turbo image-edit template.
QWEN21_TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"

PAB = dict(lambda_anchor=0.9, detector="lab", passing="pixel", adaptive_lambda=False, soft_mask=False,
           de_thresh=8.5, dilate_px=24, feather_px=21, global_area_thresh=0.55, global_med_de_thresh=14.0)


# --- Notes -----------------------------------------------------------------------------------------------------

_FLUX_WIRING = ("The instruction goes through CLIPTextEncode, and **ReferenceLatent** attaches the blended latent "
                "as the image to edit.")


def _self_encoding(encoder):
    return (f"**{encoder}** VAE-encodes the blended image itself, so **ForceEdit Set Reference Latent** swaps that "
            "latent for PAB's exact blended latent.")


_VL_WIRING = ("The blended image goes to the vision-language encoder with its VAE input left empty, so the encoder "
              "adds no latent of its own, and **ReferenceLatent** attaches the blended latent.")
# name, LoRA subfolder, sampling, per-turn wiring, working megapixels
BACKBONE_NOTES = {
    "flux2_klein_4b": ("FLUX.2-klein-4B", "flux2_klein_4b",
                       "4 steps, euler, CFG 1, on Flux2Scheduler's resolution-aware schedule, which ForceEdit samples "
                       "with (the `flux2` scheduler; in the per-turn graph, set **Flux2Scheduler**'s width and height "
                       "to your working size).", _FLUX_WIRING, 1.0),
    "flux2_klein_9b": ("FLUX.2-klein-9B", "flux2_klein_9b",
                       "4 steps, euler, CFG 1, on Flux2Scheduler's resolution-aware schedule, which ForceEdit samples "
                       "with (the `flux2` scheduler; in the per-turn graph, set **Flux2Scheduler**'s width and height "
                       "to your working size).", _FLUX_WIRING, 1.0),
    "flux3_klein": ("flux-3-image-klein", "flux3_image_klein", "16 steps, euler, simple scheduler, CFG 1.",
                    _FLUX_WIRING, 1.0),
    "flux1_kontext": ("FLUX.1-Kontext-dev", "flux1_kontext_dev",
                      "20 steps, euler, simple scheduler, CFG 1, FLUX guidance 2.5.",
                      _FLUX_WIRING + " **FluxGuidance** sets guidance 2.5.", 1.0),
    "fibo2_edit_turbo": ("Fibo-2.0-edit-turbo", "fibo_20_edit_turbo", "4 steps, euler, simple scheduler, CFG 1.",
                         _self_encoding("TextEncodeFibo2"), 1.0),
    "qwen_image_edit_2511": ("Qwen-Image-Edit-2511", "qwen_image_edit_2511",
                             "40 steps, euler, simple scheduler, CFG 4, with the template's ModelSamplingAuraFlow "
                             "(shift 3.1) and CFGNorm patches.",
                             _VL_WIRING + " FluxKontextMultiReferenceLatentMethod sets `index_timestep_zero`, as the "
                             "official template does.", 1.0),
    "qwen_image_21": ("Qwen-Image-2.1-Turbo", "qwen_image_21_turbo",
                      "the Turbo model's fixed 8-step schedule (**ManualSigmas**, from ComfyUI's official Turbo "
                      "template), euler, CFG 1.",
                      _self_encoding("TextEncodeQwenImage21"), 1.0),
    "joyai_image_edit": ("JoyAI-Image-Edit", "joyai_image_edit",
                         "40 steps, euler, normal scheduler, CFG 4, with the template's CFGNorm patch.",
                         _VL_WIRING, 1.0),
    "sensenova_u16": ("SenseNova-U1.6-8B-MoT", "sensenova_u16_8b",
                      "8 steps, euler, simple scheduler, CFG 1. SenseNova's own 8-step LoRA is applied before "
                      "ForceEdit's.",
                      "SenseNova has no VAE: the blended image goes into **HiDream-O1 Reference Images** and "
                      "**SenseNova Conditioning**, and PAB Blend's latent is an empty canvas at the working size.",
                      4.0),
}


def _megapixels(mp):
    return f"{mp:g} megapixel{'' if mp == 1 else 's'}"


def _size(n):
    return f"{n / 2**30:.2f} GB" if n >= 2**30 else f"{n / 2**20:.1f} MB"


def model_links_note(g, key):
    """Download links and storage tree for every model file the graph loads."""
    used = []
    for node in g.nodes.values():
        used += [v for v in node["inputs"].values() if isinstance(v, str) and v in MODEL_FILES and v not in used]
    by_folder = {f: [n for n in used if MODEL_FILES[n][0] == f] for f in FOLDER_ORDER}
    by_folder = {f: names for f, names in by_folder.items() if names}
    lines = ["## Model links", ""]
    for folder, names in by_folder.items():
        lines += [f"**{folder}**", ""]
        for n in names:
            url, size = MODEL_FILES[n][1:]
            gated = (f": gated, accept the license on [its page](https://huggingface.co/{_repo(url)}) first"
                     if _repo(url) in GATED_REPOS else "")
            lines.append(f"- [{n}]({url}) ({_size(size)}){gated}")
        lines.append("")
    subfolder = BACKBONE_NOTES[key][1]
    lines += [f"The ForceEdit LoRA comes from [ming0531/ForceEdit](https://huggingface.co/ming0531/ForceEdit/tree/main/"
              f"{subfolder}), converted for ComfyUI's own LoRA loader ([{LORA_REPO}](https://huggingface.co/"
              f"{LORA_REPO})).", "", "## Model storage location", "", "```", "📂 ComfyUI/", "└── 📂 models/"]
    folders = list(by_folder)
    for i, folder in enumerate(folders):
        last_folder = i == len(folders) - 1
        lines.append(f"    {'└──' if last_folder else '├──'} 📂 {folder}/")
        for j, name in enumerate(by_folder[folder]):
            lines.append(f"    {'    ' if last_folder else '│   '}{'└──' if j == len(by_folder[folder]) - 1 else '├──'} {name}")
    gated = any(_repo(MODEL_FILES[n][1]) in GATED_REPOS for n in used)
    lines += ["```", "", "If a file is missing when the workflow opens, ComfyUI offers to download it"
              + (", except gated files: download those yourself after accepting the license." if gated else ".")]
    return "Note: Model links", "\n".join(lines)


# Extra setting notes for some backbones.
BACKBONE_TIPS = {
    "flux2_klein_9b": "- **Model file**: BFL's full-precision checkpoint (16.9 GB). If it doesn't fit your GPU, set "
                      "**Load Diffusion Model**'s `weight_dtype` to `fp8_e4m3fn`. The VAE is the full FLUX.2 VAE, as "
                      "in the 4B workflows, rather than the official template's small decoder.",
}


def _settings(key):
    name, subfolder, sampling, _, _ = BACKBONE_NOTES[key]
    return [
        "## Settings",
        "",
        f"- **ForceEdit DSF LoRA**: strength {BACKBONES[subfolder].strength}, ForceEdit's recommended value for "
        f"{name}.",
        f"- **Sampling**: {sampling} Steps, sampler and model patches follow ComfyUI's official template for this model.",
        f"- `lambda_anchor` ({PAB['lambda_anchor']}): how strongly the areas no turn has edited are pulled back to the "
        "anchor. 0 turns PAB off, for a plain chain to compare against.",
        f"- `de_thresh` ({PAB['de_thresh']}): the colour change (ΔE) that counts as an edit. A turn that changes most "
        "of the image (`global_area_thresh`, `global_med_de_thresh`) counts as a global edit, and the anchor resets "
        "to its result.",
    ] + ([BACKBONE_TIPS[key]] if key in BACKBONE_TIPS else [])


def chain_usage_note(key):
    name, _, _, _, megapixels = BACKBONE_NOTES[key]
    lines = [
        "## What this does",
        "",
        f"Runs a ForceEdit edit chain on {name} in one **ForceEdit Multi-Turn Sampler**. Each line of `instructions` "
        "is one turn, applied to the previous turn's result. Progressive Anchor Blending (PAB) pulls the areas no "
        "turn has edited back to the source, so they stay clean as edits pile up.",
        "",
        "## Getting started",
        "",
        f"- Load your image in **Source image**. It is resized to about {_megapixels(megapixels)} (`megapixels`; "
        "0 keeps its size).",
        "- Write one edit per line in `instructions`. The example mixes edits with \"Keep the image as is.\" turns, "
        "which show whether anything drifts.",
        "- `output`: `all turns` returns the source and every turn; use `final` for long chains.",
        "- Turn *i* uses seed + 1009 × *i*.",
        "",
    ]
    return "Note: Usage", "\n".join(lines + _settings(key))


def per_turn_usage_note(key):
    name, _, _, wiring, megapixels = BACKBONE_NOTES[key]
    lines = [
        "## What this does",
        "",
        f"Each titled group is one ForceEdit turn on {name}, wired by hand so you can inspect, mask or change it. "
        f"**PAB Blend** gives the anchored reference image and latent. {wiring} The sample is decoded and "
        "**PAB Commit** updates the anchor; its preview tints what the turn changed.",
        "",
        "## Getting started",
        "",
        f"- Load your image in **Source image**. **PAB Init** resizes it to about {_megapixels(megapixels)}.",
        "- Edit each turn's instruction. To add a turn, copy a group and connect its **PAB Blend** to the previous "
        "**PAB Commit**'s `pab` output.",
        "- The `pab` state is never changed in place, so you can edit one turn and re-run from there.",
        "- Turn *n* uses seed 42 + 1009 × (*n* − 1). PAB settings are on **PAB Init**.",
        "",
    ]
    return "Note: Usage", "\n".join(lines + _settings(key))


class Graph:
    def __init__(self):
        self.nodes = {}
        self.lanes = {}  # node id -> layout row; 0 is setup, n is turn n
        self.lane = 0
        self.lane_titles = {}
        self.notes = []  # (title, markdown)

    def add(self, class_type, title=None, **inputs):
        node_id = str(len(self.nodes) + 1)
        self.nodes[node_id] = {"class_type": class_type, "inputs": inputs, "_meta": {"title": title or class_type}}
        self.lanes[node_id] = self.lane
        return node_id

    def write(self, name):
        OUT.mkdir(exist_ok=True)
        (OUT / f"{name}.json").write_text(json.dumps(to_ui(self.nodes, self.lanes, self.lane_titles, self.notes),
                                                      indent=2) + "\n")


def lora(g, model, subfolder):
    backbone = BACKBONES[subfolder]
    return [g.add("LoraLoaderModelOnly", "ForceEdit DSF LoRA", model=model, lora_name=backbone.output_name,
                  strength_model=backbone.strength), 0]


def standard_loaders(g, unet, clip, clip_type, vae, lora_subfolder):
    model = lora(g, [g.add("UNETLoader", unet_name=unet, weight_dtype="default"), 0], lora_subfolder)
    clip = [g.add("CLIPLoader", clip_name=clip, type=clip_type, device="default"), 0]
    return model, clip, [g.add("VAELoader", vae_name=vae), 0]


def load_backbone(g, key):
    """(model, clip, vae) for a backbone, with the DSF LoRA and its template's model patches."""
    if key == "flux2_klein_4b":
        return standard_loaders(g, "flux-2-klein-4b-fp8.safetensors", "qwen_3_4b.safetensors", "flux2",
                                "flux2-vae.safetensors", "flux2_klein_4b")
    if key == "flux2_klein_9b":
        return standard_loaders(g, "flux-2-klein-9b.safetensors", "qwen_3_8b_fp8mixed.safetensors", "flux2",
                                "flux2-vae.safetensors", "flux2_klein_9b")
    if key == "flux3_klein":
        return standard_loaders(g, "flux3-image-klein-int8-convrot.safetensors", "qwen3vl_4b_int8_convrot.safetensors",
                                "flux3", "flux2-vae.safetensors", "flux3_image_klein")
    if key == "flux1_kontext":
        model = lora(g, [g.add("UNETLoader", unet_name="flux1-dev-kontext_fp8_scaled.safetensors",
                               weight_dtype="default"), 0], "flux1_kontext_dev")
        clip = [g.add("DualCLIPLoader", clip_name1="clip_l.safetensors",
                      clip_name2="t5xxl_fp8_e4m3fn_scaled.safetensors", type="flux", device="default"), 0]
        return model, clip, [g.add("VAELoader", vae_name="ae.safetensors"), 0]
    if key == "fibo2_edit_turbo":
        return standard_loaders(g, "fibo2_edit_turbo_int8_convrot.safetensors", "qwen3vl_4b_bf16.safetensors", "fibo2",
                                "flux2-vae.safetensors", "fibo_20_edit_turbo")
    if key == "qwen_image_edit_2511":
        model, clip, vae = standard_loaders(g, "qwen_image_edit_2511_fp8mixed.safetensors",
                                            "qwen_2.5_vl_7b_fp8_scaled.safetensors", "qwen_image",
                                            "qwen_image_vae.safetensors", "qwen_image_edit_2511")
        model = [g.add("ModelSamplingAuraFlow", model=model, shift=3.1), 0]
        return [g.add("CFGNorm", model=model, strength=1.0), 0], clip, vae
    if key == "qwen_image_21":
        model, clip, vae = standard_loaders(g, "qwen_image_2.1_turbo_int8_convrot.safetensors",
                                            "qwen3vl_8b_int8_convrot.safetensors", "qwen_image",
                                            "qwen_image_2.1_vae_bf16.safetensors", "qwen_image_21_turbo")
        return [g.add("QwenImage21Cache", model=model, device="auto", dtype="default"), 0], clip, vae
    if key == "joyai_image_edit":
        model, clip, vae = standard_loaders(g, "joyai_image_edit_int8_convrot.safetensors",
                                            "qwen3vl_8b_joyimage_edit_int8_convrot.safetensors", "joyimage",
                                            "wan_2.1_vae.safetensors", "joyai_image_edit")
        return [g.add("CFGNorm", model=model, strength=1.0), 0], clip, vae
    if key == "sensenova_u16":
        ckpt = g.add("CheckpointLoaderSimple", ckpt_name="sensenova_u1.6_8b_mot_int8_convrot.safetensors")
        model = [g.add("LoraLoaderModelOnly", "SenseNova 8-step LoRA", model=[ckpt, 0],
                       lora_name="sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors", strength_model=1.0), 0]
        return lora(g, model, "sensenova_u16_8b"), [ckpt, 1], [ckpt, 2]
    raise KeyError(key)


def chain(name, key, megapixels=1.0, sigmas=None, **sampling):
    """The whole chain in one ForceEdit Multi-Turn Sampler; `sigmas` (a ManualSigmas string) replaces the
    scheduler."""
    g = Graph()
    model, clip, vae = load_backbone(g, key)
    image = [g.add("LoadImage", "Source image", image="source.png"), 0]
    if sigmas:
        sampling["sigmas"] = [g.add("ManualSigmas", sigmas=sigmas), 0]
    out = g.add("ForceEditMultiTurnSampler", model=model, clip=clip, vae=vae, image=image, instructions=CHAIN,
                seed=42, megapixels=megapixels, output="all turns", **{**dict(guidance=2.5), **sampling}, **PAB)
    g.add("SaveImage", images=[out, 0], filename_prefix=f"forceedit/{name}")
    g.notes = [model_links_note(g, key), chain_usage_note(key)]
    g.write(name)


def ksampler(steps, cfg, scheduler="simple"):
    def sample(g, model, turn, positive, negative, latent):
        return g.add("KSampler", f"Turn {turn}: sample", model=model, seed=42 + 1009 * (turn - 1), steps=steps,
                     cfg=cfg, sampler_name="euler", scheduler=scheduler, positive=positive, negative=negative,
                     latent_image=latent, denoise=1.0)
    return sample


def custom_sampler(sigmas, cfg):
    """Per-turn sampling on fixed sigmas (SamplerCustomAdvanced), with the same seeds as the chain. The sigmas and
    sampler nodes are shared, in the setup row."""
    shared = {}

    def sample(g, model, turn, positive, negative, latent):
        if not shared:
            lane, g.lane = g.lane, 0
            shared["sigmas"] = [g.add("ManualSigmas", sigmas=sigmas), 0]
            shared["sampler"] = [g.add("KSamplerSelect", sampler_name="euler"), 0]
            g.lane = lane
        noise = [g.add("RandomNoise", f"Turn {turn}: noise", noise_seed=42 + 1009 * (turn - 1)), 0]
        guider = [g.add("CFGGuider", f"Turn {turn}: guider", model=model, positive=positive, negative=negative,
                        cfg=cfg), 0]
        return g.add("SamplerCustomAdvanced", f"Turn {turn}: sample", noise=noise, guider=guider,
                     sampler=shared["sampler"], sigmas=shared["sigmas"], latent_image=latent)
    return sample


def per_turn(name, key, turns, encode, sample, megapixels=1.0):
    """One hand-wired block per turn: PAB Blend -> the backbone's own edit conditioning -> sample -> decode ->
    PAB Commit, so each turn can be inspected, masked or changed. encode(g, clip, vae, turn, prompt, blended)
    returns (positive, negative); blended outputs are the reference latent (0) and reference image (1)."""
    g = Graph()
    model, clip, vae = load_backbone(g, key)
    image = [g.add("LoadImage", "Source image", image="source.png"), 0]
    pab = [g.add("ForceEditPABInit", model=model, image=image, vae=vae, megapixels=megapixels, **PAB), 0]
    for turn, prompt in enumerate(turns, start=1):
        g.lane = turn
        g.lane_titles[turn] = f"Turn {turn}: {prompt}"
        blended = g.add("ForceEditPABBlend", f"Turn {turn}: PAB Blend", pab=pab)
        positive, negative = encode(g, clip, vae, turn, prompt, blended)
        sampled = sample(g, model, turn, positive, negative, [blended, 0])
        decoded = [g.add("VAEDecode", samples=[sampled, 0], vae=vae), 0]
        commit = g.add("ForceEditPABCommit", f"Turn {turn}: PAB Commit", pab=pab, image=decoded,
                       latent=[sampled, 0], vae=vae)
        g.add("ForceEditPABPreview", f"Turn {turn}: committed edit", image=[commit, 1], edit_mask=[commit, 2],
              opacity=0.5)
        g.add("SaveImage", images=[commit, 1], filename_prefix=f"forceedit/{name}_turn{turn}")
        pab = [commit, 0]
    g.notes = [model_links_note(g, key), per_turn_usage_note(key)]
    g.write(name)


TURNS = CHAIN.splitlines()[:3]  # add, keep, recolor
SHORT_TURNS = CHAIN.splitlines()[::2][:2]  # add, recolor: for the slow 40-step backbones


def reference_latent_conditioning(guidance=None):
    """FLUX-style editors: text conditioning plus ReferenceLatent (and FluxGuidance for Kontext)."""
    def encode(g, clip, vae, turn, prompt, blended):
        text = [g.add("CLIPTextEncode", f"Turn {turn}: instruction", text=prompt, clip=clip), 0]
        positive = [g.add("ReferenceLatent", conditioning=text, latent=[blended, 0]), 0]
        if guidance is not None:
            positive = [g.add("FluxGuidance", conditioning=positive, guidance=guidance), 0]
        empty = [g.add("CLIPTextEncode", f"Turn {turn}: negative (unused at cfg 1)", text="", clip=clip), 0]
        return positive, [g.add("ReferenceLatent", conditioning=empty, latent=[blended, 0]), 0]
    return encode


def klein_per_turn(key):
    """FLUX.2-klein 4B or 9B: ReferenceLatent conditioning, sampled on Flux2Scheduler's schedule."""
    shared = {}  # one sampler and one schedule for every turn

    def sample(g, model, turn, positive, negative, latent):
        if not shared:
            shared["sampler"] = [g.add("KSamplerSelect", sampler_name="euler"), 0]
            shared["sigmas"] = [g.add("Flux2Scheduler", "Flux2Scheduler (set to the working size)", steps=4,
                                      width=1024, height=1024), 0]
        guider = [g.add("CFGGuider", model=model, positive=positive, negative=negative, cfg=1.0), 0]
        noise = [g.add("RandomNoise", noise_seed=42 + 1009 * (turn - 1)), 0]
        return g.add("SamplerCustomAdvanced", f"Turn {turn}: sample", noise=noise, guider=guider,
                     sampler=shared["sampler"], sigmas=shared["sigmas"], latent_image=latent)
    per_turn(f"{key}_per_turn", key, TURNS, reference_latent_conditioning(), sample)


def flux3_klein_per_turn():
    per_turn("flux3_klein_per_turn", "flux3_klein", TURNS, reference_latent_conditioning(), ksampler(16, 1.0))


def flux1_kontext_per_turn():
    per_turn("flux1_kontext_per_turn", "flux1_kontext", TURNS, reference_latent_conditioning(guidance=2.5),
             ksampler(20, 1.0))


def fibo2_per_turn():
    """Fibo's encoder VAE-encodes its image itself, so Set Reference Latent swaps in the blended latent."""
    def encode(g, clip, vae, turn, prompt, blended):
        enc = g.add("TextEncodeFibo2", f"Turn {turn}: instruction", clip=clip, prompt=prompt, negative_prompt="",
                    vae=vae, width=0, height=0, batch_size=1, **{"images.image_1": [blended, 1]})
        return tuple([g.add("ForceEditSetReferenceLatent", conditioning=[enc, i], latent=[blended, 0], index=0), 0]
                     for i in (0, 1))
    per_turn("fibo2_edit_turbo_per_turn", "fibo2_edit_turbo", TURNS, encode, ksampler(4, 1.0))


def qwen_image_edit_2511_per_turn():
    """The blended image feeds the vision encoder (no VAE, so it adds no reference latent of its own) and
    ReferenceLatent attaches the blended latent."""
    def encode(g, clip, vae, turn, prompt, blended):
        conds = []
        for text, title in ((prompt, f"Turn {turn}: instruction"), ("", f"Turn {turn}: negative")):
            c = [g.add("TextEncodeQwenImageEditPlus", title, clip=clip, prompt=text, image1=[blended, 1]), 0]
            c = [g.add("FluxKontextMultiReferenceLatentMethod", conditioning=c,
                       reference_latents_method="index_timestep_zero"), 0]
            conds.append([g.add("ReferenceLatent", conditioning=c, latent=[blended, 0]), 0])
        return tuple(conds)
    per_turn("qwen_image_edit_2511_per_turn", "qwen_image_edit_2511", SHORT_TURNS, encode, ksampler(40, 4.0))


def qwen_image_21_per_turn():
    """Qwen-Image-2.1's encoder needs its VAE, so Set Reference Latent swaps in the blended latent."""
    def encode(g, clip, vae, turn, prompt, blended):
        enc = g.add("TextEncodeQwenImage21", f"Turn {turn}: instruction", clip=clip, prompt=prompt,
                    negative_prompt="", vae=vae, resolution=0, **{"images.image_1": [blended, 1]})
        return tuple([g.add("ForceEditSetReferenceLatent", conditioning=[enc, i], latent=[blended, 0], index=0), 0]
                     for i in (0, 1))
    per_turn("qwen_image_21_per_turn", "qwen_image_21", TURNS, encode, custom_sampler(QWEN21_TURBO_SIGMAS, 1.0))


def joyai_per_turn():
    """Like Qwen-Image-Edit-2511: the encoder runs without a VAE and ReferenceLatent attaches the blended latent."""
    def encode(g, clip, vae, turn, prompt, blended):
        conds = []
        for text, title in ((prompt, f"Turn {turn}: instruction"), ("", f"Turn {turn}: negative")):
            c = [g.add("TextEncodeJoyImageEdit", title, clip=clip, prompt=text, **{"images.image0": [blended, 1]}), 0]
            conds.append([g.add("ReferenceLatent", conditioning=c, latent=[blended, 0]), 0])
        return tuple(conds)
    per_turn("joyai_image_edit_per_turn", "joyai_image_edit", SHORT_TURNS, encode, ksampler(40, 4.0, "normal"))


def sensenova_u16_per_turn():
    """VAE-free: the blended image is the reference (HiDream-O1 Reference Images), encoded by SenseNova
    Conditioning; PAB Blend's latent is an empty pixel latent at the working size for the sampler."""
    def encode(g, clip, vae, turn, prompt, blended):
        text = [g.add("CLIPTextEncode", f"Turn {turn}: instruction", text=prompt, clip=clip), 0]
        empty = [g.add("CLIPTextEncode", f"Turn {turn}: negative", text="", clip=clip), 0]
        refs = g.add("HiDreamO1ReferenceImages", positive=text, negative=empty, **{"images.image_1": [blended, 1]})
        cond = g.add("SenseNovaConditioning", conditioning=[refs, 0], negative=[refs, 1], clip=clip, task="image",
                     max_tokens=1024)
        return [cond, 0], [cond, 2]
    # SenseNova/HiDream-O1 is trained at about 4 megapixels, as its template uses.
    per_turn("sensenova_u16_per_turn", "sensenova_u16", TURNS, encode, ksampler(8, 1.0), megapixels=4.0)


BUILDERS = (
    lambda: chain("flux2_klein_4b_chain", "flux2_klein_4b", steps=4, cfg=1.0, sampler_name="euler", scheduler="flux2"),
    lambda: chain("flux2_klein_9b_chain", "flux2_klein_9b", steps=4, cfg=1.0, sampler_name="euler", scheduler="flux2"),
    lambda: chain("flux3_klein_chain", "flux3_klein", steps=16, cfg=1.0, sampler_name="euler", scheduler="simple"),
    lambda: chain("flux1_kontext_chain", "flux1_kontext", steps=20, cfg=1.0, sampler_name="euler", scheduler="simple",
                  guidance=2.5),
    lambda: chain("fibo2_edit_turbo_chain", "fibo2_edit_turbo", steps=4, cfg=1.0, sampler_name="euler",
                  scheduler="simple"),
    lambda: chain("qwen_image_edit_2511_chain", "qwen_image_edit_2511", steps=40, cfg=4.0, sampler_name="euler",
                  scheduler="simple"),
    lambda: chain("qwen_image_21_chain", "qwen_image_21", steps=8, cfg=1.0, sampler_name="euler", scheduler="simple",
                  sigmas=QWEN21_TURBO_SIGMAS),
    lambda: chain("joyai_image_edit_chain", "joyai_image_edit", steps=40, cfg=4.0, sampler_name="euler",
                  scheduler="normal"),
    # SenseNova/HiDream-O1 is trained at about 4 megapixels, as its template uses.
    lambda: chain("sensenova_u16_chain", "sensenova_u16", megapixels=4.0, steps=8, cfg=1.0, sampler_name="euler",
                  scheduler="simple"),
    lambda: klein_per_turn("flux2_klein_4b"), lambda: klein_per_turn("flux2_klein_9b"), flux3_klein_per_turn, flux1_kontext_per_turn, fibo2_per_turn,
    qwen_image_edit_2511_per_turn, qwen_image_21_per_turn, joyai_per_turn, sensenova_u16_per_turn,
)


if __name__ == "__main__":
    OBJECT_INFO.update(load_object_info(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8188"))
    for build in BUILDERS:
        build()
    print("\n".join(sorted(p.name for p in OUT.glob("*.json"))))
