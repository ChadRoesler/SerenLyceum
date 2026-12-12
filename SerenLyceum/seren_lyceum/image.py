"""
seren_lyceum.image
════════════════════════════════════════════════════════════════════════
Teaching a picture model: images (or video clips) in, a LoRA for ComfyUI out.
The service's half: what a picture dataset is, the models a LoRA can start
from, the three kinds of LoRA and what each changes, and the caption helper's
instructions. The trainer's half is seren_lyceum.trainer.image_aitk (training,
through ostris/ai-toolkit) and seren_lyceum.trainer.caption (the helper).

A picture dataset is a folder of images, each with what it shows beside it:

    pairs            001.png beside 001.txt (jpg, jpeg, png; mp4 for video)
    metadata.jsonl   {"file_name": "001.png", "text": "..."} per line

A picture with no caption is kept and counted: the caption helper can write
one, or the person can. Where the pictures came from is not asked and not
checked (Chad, 9 Dec 2026: "you bring the data, we don't care where you got it
from, we're not your dad").

The kinds are the same machine with different advice (8 Dec 2026). What a
LoRA learns is whatever its captions do NOT explain, so:

    character   caption what can change (clothes, pose, place, light) and
                never what makes her her (face, hair, body): those go into
                the trigger word
    style       caption everything that is shown and never how it looks:
                the look is what is left over, so the look is what it learns
    thing       an object, an outfit, a pose: named only by the trigger,
                everything around it described

What the first hand-run trainings taught (Wren's Krea 2 LoRA, 4-8 Dec 2026),
built in as the defaults: train on Krea 2 Raw and use it on Turbo; rank 32,
lr 1e-4, a checkpoint and a sample grid every 250 steps, 2500-3000 steps for a
character from ~35-70 pictures; the samples at step 0 are the row to beat.
"""
from __future__ import annotations

import json
import re
import shutil
import struct
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

IMAGE_EXT = {".png", ".jpg", ".jpeg"}
VIDEO_EXT = {".mp4"}
REFUSED_EXT = {".webp": "WebP isn't read reliably by the trainer yet; save it as PNG",
               ".gif": "a GIF is not a training picture; save a frame as PNG, or the clip as MP4",
               ".avif": "AVIF isn't read by the trainer; save it as PNG",
               ".heic": "HEIC (an iPhone photo) isn't read by the trainer; save it as JPG",
               ".bmp": "save it as PNG", ".tif": "save it as PNG", ".tiff": "save it as PNG",
               ".mov": "save the clip as MP4", ".webm": "save the clip as MP4", ".mkv": "save the clip as MP4"}

# ── the kinds of LoRA ─────────────────────────────────────────────────────────
LORA_KINDS: dict[str, dict[str, Any]] = {
    "character": {
        "name": "A character",
        "say": "One person (or creature) who should look like themselves in any scene, outfit or style.",
        "captions": ("Write what can change - clothes, pose, expression, the place, the light, the framing - and "
                     "leave out what makes them them: face, hair, eyes, skin, body. Whatever the captions don't "
                     "explain is what the trigger word learns."),
        "how_many": "20-40 varied pictures: close and far, different light, different clothes.",
        "prompt": ("Write a caption for this picture, to train an image model on the person in it. In one to three "
                   "plain sentences, describe what they are wearing, their pose and expression, what they are doing, "
                   "the place, the lighting and how the shot is framed. Do NOT describe their face, hair, eyes, "
                   "skin, body shape, build, curves, breast or chest size, or age: those belong to the person and must "
                   "stay out of the caption (saying they are nude or what they wear is fine). "
                   "Call the person \"{trigger}\". Begin with \"{trigger}, \"."),
        "samples": ["{trigger}, standing in a sunny park, full body, wearing a plain white t-shirt and jeans",
                    "{trigger}, close-up portrait, laughing, soft window light",
                    "{trigger}, sitting at a cafe table holding a cup, evening light, half body",
                    "{trigger}, seen from the side walking down a city street at night"],
    },
    "style": {
        "name": "A style",
        "say": "A look - a painter, a medium, a film stock, your own hand - to put on anything.",
        "captions": ("Describe everything that is shown, in detail, and nothing about how it looks: no medium, "
                     "no brushwork, no colour grading. The look is what is left over, so the look is what it learns."),
        "how_many": "30-100 pictures of many different subjects, all in the same look.",
        "prompt": ("Write a caption for this picture, to train an image model on its artistic style. In one to three "
                   "plain sentences, describe everything that is depicted: the subjects, what they are doing, the "
                   "objects, the setting, the composition. Do NOT describe the style, medium, technique, line work, "
                   "brushwork, colour palette or rendering: only what is shown. Begin with \"{trigger}, \"."),
        "samples": ["{trigger}, a lighthouse on a cliff at dusk",
                    "{trigger}, a woman reading a book in an armchair",
                    "{trigger}, a bowl of fruit on a kitchen table",
                    "{trigger}, a city street in the rain, people with umbrellas"],
    },
    "thing": {
        "name": "A thing",
        "say": "An object, an outfit, a pose or a move: one thing to put into any picture.",
        "captions": ("Name the thing only by the trigger word and describe everything around it: who wears or "
                     "holds it, the place, the light. Don't describe how the thing itself looks."),
        "how_many": "10-25 pictures of it in different places, on different people, from different sides.",
        "prompt": ("Write a caption for this picture, to train an image model on one particular thing in it: "
                   "{subject}. In one to three plain sentences, describe the people, the setting, the pose, the "
                   "lighting and the framing. Refer to that thing only as \"{trigger}\" and do NOT describe how it "
                   "looks (no colour, shape, material or details). Begin with \"{trigger}, \"."),
        "samples": ["{trigger}, on a wooden table by a window",
                    "a man in a park with {trigger}, daylight",
                    "a woman in a kitchen with {trigger}, evening light",
                    "{trigger}, close-up, studio light"],
    },
}

# ── the models a LoRA can start from ─────────────────────────────────────────
# id is what a job names; arch and model are ai-toolkit's (its config's model
# block); need_gb is roughly what training takes on the GPU; gated means the
# person must accept the model's licence on Hugging Face first.
IMAGE_MODELS: list[dict[str, Any]] = [
    {"id": "krea/Krea-2-Raw", "arch": "krea2", "modality": "image", "name": "Krea 2 (Raw)", "gated": True,
     "say": "Photoreal people. Train on Raw, use the LoRA on Krea 2 Turbo at 0.8-1.2. Wren's own LoRA was made "
            "this way (about 11 s a step on the Spark).",
     "need_gb": 64, "model": {"quantize": False}, "use_on": "Krea 2 Turbo, 8 steps, cfg 1"},
    {"id": "black-forest-labs/FLUX.1-dev", "arch": "flux", "modality": "image", "name": "FLUX.1 dev", "gated": True,
     "say": "The common one: huge LoRA ecosystem, good with people and text in pictures.",
     "need_gb": 24, "model": {"quantize": True, "is_flux": True}},
    {"id": "Qwen/Qwen-Image", "arch": "qwen_image", "modality": "image", "name": "Qwen-Image", "gated": False,
     "say": "Strong at following long prompts and writing text; Apache-2.0.",
     "need_gb": 32, "model": {"quantize": True, "quantize_te": True}},
    {"id": "lodestones/Chroma1-HD", "arch": "chroma", "modality": "image", "name": "Chroma 1 HD", "gated": False,
     "say": "Open, uncensored FLUX-family model; Apache-2.0.",
     "need_gb": 24, "model": {"quantize": True}},
    {"id": "stabilityai/stable-diffusion-xl-base-1.0", "arch": "sdxl", "modality": "image", "name": "SDXL 1.0",
     "gated": False,
     "say": "Small and quick to train. For anime/illustration checkpoints (Illustrious, Pony) point a house model at "
            "your own SDXL checkpoint file instead.",
     "need_gb": 12, "model": {}},
    {"id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "arch": "wan21", "modality": "video", "name": "Wan 2.1 1.3B (video)",
     "gated": False, "say": "The small video model: quick to try a motion or a look on.", "need_gb": 16, "model": {}},
    {"id": "ai-toolkit/Wan2.2-T2V-A14B-Diffusers-bf16", "arch": "wan22_14b", "modality": "video",
     "name": "Wan 2.2 14B text-to-video", "gated": False,
     "say": "The big video model. Trains a high-noise and a low-noise LoRA together; expect a night.",
     "need_gb": 48, "model": {"quantize": True, "low_vram": True,
                              "model_kwargs": {"train_high_noise": True, "train_low_noise": True}}},
    {"id": "ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16", "arch": "wan22_14b_i2v", "modality": "video",
     "name": "Wan 2.2 14B image-to-video", "gated": False,
     "say": "Starts from a picture. The start frame already carries the face; what a LoRA adds is how they move "
            "(Wren's Wan LoRA, 8 Dec 2026: mannerisms, not a face fix). About 11 hours for 1000 steps on the Spark.",
     "need_gb": 48, "model": {"quantize": True, "qtype": "uint4|ostris/accuracy_recovery_adapters/wan22_14b_i2v_torchao_uint4.safetensors",
                              "quantize_te": False, "low_vram": True,
                              "model_kwargs": {"train_high_noise": True, "train_low_noise": True}}},
]

IMAGE_EFFORT = {
    "light": {"say": "A quick lesson: enough to see whether it's catching on. About 1000 steps.",
              "steps": 1000, "lora_rank": 16, "learning_rate": 1e-4},
    "normal": {"say": "The usual: about 2000 steps. A character from 20-40 good pictures is usually there by then.",
               "steps": 2000, "lora_rank": 32, "learning_rate": 1e-4},
    "thorough": {"say": "Longer, for a bigger or more varied set: 3000 steps. Pick the checkpoint by eye; the last "
                        "one isn't always the best.",
                 "steps": 3000, "lora_rank": 32, "learning_rate": 1e-4},
}
VIDEO_EFFORT = {
    "light": {"say": "500 steps: does it move like them at all?", "steps": 500, "lora_rank": 16, "learning_rate": 1e-4},
    "normal": {"say": "1000 steps: what Wren's Wan LoRA got (about 11 hours on the Spark).",
               "steps": 1000, "lora_rank": 32, "learning_rate": 1e-4},
    "thorough": {"say": "2000 steps, for a bigger set of clips. A long night.", "steps": 2000, "lora_rank": 32,
                 "learning_rate": 1e-4},
}
IMAGE_DEFAULTS = {
    "lora_kind": "character",
    "trigger": "",
    "batch_size": 1,
    "save_every": 250,            # a checkpoint, and the sample grid, this often
    "keep_checkpoints": 12,
    "sample_every": 250,
    "sample_prompts": [],         # empty: the kind's own, plus two of the dataset's captions
    "sample_seed": 42,
    "sample_steps": 0,            # 0: the model's own default
    "guidance": 0.0,              # 0: the model's own default
    "resolution": [512, 768, 1024],
    "caption_dropout": 0.05,
    "optimizer": "adamw8bit",
    "quantize": None,             # None: the model's own default; True/False to override
    "num_frames": 33,             # video: frames per clip it learns from
    "fps": 16,
    "sample_video": False,        # video: drawing samples costs as much as a lesson; off unless asked
}

CAPTIONERS: list[dict[str, Any]] = [
    {"id": "fancyfeast/llama-joycaption-beta-one-hf-llava", "name": "JoyCaption Beta One",
     "say": "Made for writing training captions. Describes anything, including nudity, plainly; about 17 GB.", "gb": 17.0,
     "need_gb": 20},
    {"id": "Qwen/Qwen3-VL-8B-Instruct", "name": "Qwen3-VL 8B",
     "say": "A general vision model: good at scenes. Not tried here yet; about 17.5 GB.", "gb": 17.5,
     "need_gb": 20},
]
CAPTION_DEFAULTS = {"lora_kind": "character", "trigger": "", "subject": "", "overwrite": False,
                    "max_tokens": 160, "temperature": 0.6, "prompt": ""}


class ImageDatasetError(ValueError):
    pass


# ── pictures, read from their headers (no image library in the service) ─────
def image_size(path: Path) -> Optional[tuple[int, int]]:
    """Width and height of a PNG or JPEG from its header, None if it is
    neither or is broken."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(26)
            if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
                return struct.unpack(">II", head[16:24])
            if head[:2] != b"\xff\xd8":
                return None
            fh.seek(2)
            while True:
                b = fh.read(1)
                while b and b != b"\xff":
                    b = fh.read(1)
                while b == b"\xff":
                    b = fh.read(1)
                if not b:
                    return None
                marker = b[0]
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                    continue
                seg = fh.read(2)
                if len(seg) < 2:
                    return None
                length = struct.unpack(">H", seg)[0]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    data = fh.read(5)
                    h, w = struct.unpack(">HH", data[1:5])
                    return (w, h)
                fh.seek(length - 2, 1)
    except (OSError, struct.error):
        return None


def is_mp4(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(12)[4:8] == b"ftyp"
    except OSError:
        return False


def _find_root(d: Path) -> Path:
    """The folder that holds the pictures (a zip often wraps them in one more)."""
    hits = sorted(d.rglob("metadata.jsonl"), key=lambda p: len(p.parts))
    if hits:
        return hits[0].parent
    kids = [p for p in d.iterdir() if not p.name.startswith((".", "__MACOSX", "_"))]
    return kids[0] if len(kids) == 1 and kids[0].is_dir() else d


def _media_files(root: Path) -> Iterable[Path]:
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(part.startswith((".", "_", "__MACOSX")) for part in p.relative_to(root).parts):
            continue      # caches (ai-toolkit's _latent_cache), hidden files, mac zip junk
        yield p


def read_folder(src: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The pictures in a folder and what was found: rows of
    {"src", "caption", "type", "w", "h"} and a report in words."""
    root = _find_root(Path(src))
    captions: dict[str, str] = {}
    shape = "pictures with .txt captions beside them"
    meta = root / "metadata.jsonl"
    if meta.is_file():
        shape = "metadata.jsonl"
        for raw in meta.read_text(encoding="utf-8-sig").splitlines():
            try:
                r = json.loads(raw) if raw.strip() else None
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and (r.get("file_name") or r.get("image") or r.get("file")):
                name = str(r.get("file_name") or r.get("image") or r.get("file"))
                captions[name.replace("\\", "/")] = str(r.get("text") or r.get("caption") or "").strip()
    rows: list[dict[str, Any]] = []
    bad: list[dict[str, Any]] = []
    for p in _media_files(root):
        ext = p.suffix.lower()
        rel = str(p.relative_to(root)).replace("\\", "/")
        if ext in REFUSED_EXT:
            bad.append({"line": 0, "why": f"{p.name}: {REFUSED_EXT[ext]}"})
            continue
        if ext not in IMAGE_EXT and ext not in VIDEO_EXT:
            continue
        if ext in IMAGE_EXT:
            size = image_size(p)
            if size is None:
                bad.append({"line": 0, "why": f"{p.name}: not a picture the header can be read from (broken, or misnamed)"})
                continue
            row = {"src": p, "type": "image", "w": size[0], "h": size[1]}
        else:
            if not is_mp4(p):
                bad.append({"line": 0, "why": f"{p.name}: not an MP4 inside"})
                continue
            row = {"src": p, "type": "video", "w": 0, "h": 0}
        txt = p.with_suffix(".txt")
        row["caption"] = captions.get(rel) if rel in captions else (
            txt.read_text(encoding="utf-8-sig").strip() if txt.is_file() else "")
        rows.append(row)
    types = Counter(r["type"] for r in rows)
    captioned = sum(1 for r in rows if r["caption"])
    imgs = [r for r in rows if r["type"] == "image"]
    small = [r for r in imgs if min(r["w"], r["h"]) < 512]
    found = {"rows": len(rows), "shape_say": f"pictures ({shape})" if not types.get("video") else f"clips and pictures ({shape})",
             "shapes": dict(types), "media": "video" if types.get("video", 0) > types.get("image", 0) else "image",
             "captioned": captioned, "uncaptioned": len(rows) - captioned,
             "trigger_guess": guess_trigger(r["caption"] for r in rows),
             "smallest": min((min(r["w"], r["h"]) for r in imgs), default=0),
             "largest": max((max(r["w"], r["h"]) for r in imgs), default=0),
             "small": len(small), "unusable": len(bad), "unusable_shown": bad[:8], "mixed": False,
             "tokens_est": 0, "chars_avg": round(sum(len(r["caption"]) for r in rows) / max(1, captioned))}
    if small:
        found["warning"] = (f"{len(small)} picture(s) are under 512 px on their short side; the trainer never "
                            f"scales up, so they only teach at low resolution")
    return rows, {**found, "_root": str(root)}


def import_folder(src: Path, dest_tmp: Path) -> dict[str, Any]:
    """Copy a picture folder's usable files into dest_tmp/media and write
    dest_tmp/data.jsonl. Returns what was found (no rows: nothing written)."""
    rows, found = read_folder(src)
    found.pop("_root")
    if not rows:
        why = found["unusable_shown"][0]["why"] if found["unusable_shown"] else "no PNG, JPG or MP4 files in it"
        raise ImageDatasetError(f"nothing in it can be used ({why})")
    (dest_tmp / "media").mkdir(parents=True)
    with (dest_tmp / "data.jsonl").open("w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            name = f"{i:05d}-{_safe_stem(r['src'].stem)}{r['src'].suffix.lower()}"
            shutil.copyfile(r["src"], dest_tmp / "media" / name)
            fh.write(json.dumps({"media": f"media/{name}", "caption": r["caption"], "type": r["type"],
                                 "w": r["w"], "h": r["h"], "src": r["src"].name}, ensure_ascii=False) + "\n")
    return found


def _safe_stem(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", stem)[:40].strip("-") or "pic"


def guess_trigger(captions: Iterable[str]) -> str:
    """The word most captions start with ("wr3n, a woman ..."), when there
    clearly is one: a dataset captioned for a trigger already says which."""
    firsts = [re.split(r"[,.;:\s]", c.strip(), maxsplit=1)[0] for c in captions if c and c.strip()]
    if len(firsts) < 3:
        return ""
    word, n = Counter(firsts).most_common(1)[0]
    common = {"a", "an", "the", "photo", "this", "close-up", "closeup", "portrait", "image", "picture", "she", "he"}
    return word if n >= 0.6 * len(firsts) and word.lower() not in common and 2 <= len(word) <= 32 else ""


def recount(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The counts a dataset's report keeps, after captions change."""
    captioned = sum(1 for r in rows if (r.get("caption") or "").strip())
    return {"captioned": captioned, "uncaptioned": len(rows) - captioned,
            "trigger_guess": guess_trigger(r.get("caption") or "" for r in rows),
            "chars_avg": round(sum(len(r.get("caption") or "") for r in rows) / max(1, captioned))}


# ── what the walkthrough offers ─────────────────────────────────────────────
def models(house: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
    """The house's own models (config image_models) first, then the built-in
    suggestions. A house model needs id, arch and name_or_path at least."""
    out = []
    for m in house or []:
        if not (m.get("id") and m.get("arch")):
            continue
        modality = str(m.get("modality") or ("video" if str(m["arch"]).startswith(("wan", "ltx")) else "image"))
        out.append({"name": m.get("name") or m["id"], "say": m.get("say") or "kept on this box",
                    "need_gb": m.get("need_gb") or 0, "gated": False, "house": True,
                    **{k: v for k, v in m.items() if k not in ("say",)}, "modality": modality,
                    "model": dict(m.get("model") or {})})
    seen = {m["id"] for m in out}
    return out + [{**m, "house": False} for m in IMAGE_MODELS if m["id"] not in seen]


def find_model(model_id: str, house: Optional[list[dict[str, Any]]] = None,
               arch: str = "") -> Optional[dict[str, Any]]:
    """A model by id, or - for a name or path nobody listed - a bare entry
    for the arch the person named."""
    for m in models(house):
        if m["id"] == model_id:
            return m
    if arch:
        return {"id": model_id, "arch": arch, "name": Path(model_id).name or model_id,
                "modality": "video" if arch.startswith(("wan", "ltx")) else "image", "model": {}, "need_gb": 0}
    return None


# Said after every kind's instruction. JoyCaption invented a "METART.COM"
# watermark on a clean Krea render (9 Dec 2026): a caption that names text
# that isn't there teaches the LoRA junk.
ALWAYS = (" Only describe what you can actually see. Do not mention watermarks, signatures, logos or any text unless "
          "you can clearly read it in the picture.")


def caption_prompt(kind: str, trigger: str, subject: str = "", custom: str = "") -> str:
    """The caption helper's instruction for one kind of LoRA. A person's own
    prompt wins; {trigger} and {subject} are filled in either way."""
    tmpl = custom.strip() or (LORA_KINDS.get(kind, LORA_KINDS["character"])["prompt"] + ALWAYS)
    trig = trigger.strip() or "the subject"
    return tmpl.replace("{trigger}", trig).replace("{subject}", subject.strip() or "the main subject")


def sample_prompts(kind: str, trigger: str, captions: list[str], n_from_data: int = 2) -> list[str]:
    """What the sample grid draws every few hundred steps: the kind's own
    scenes (it has never seen these), then a couple of the dataset's own
    captions (it has: is it learning them?)."""
    trig = trigger.strip() or "the subject"
    own = [p.replace("{trigger}", trig) for p in LORA_KINDS.get(kind, LORA_KINDS["character"])["samples"]]
    seen = [c for c in captions if c.strip()][:n_from_data]
    return own + seen
