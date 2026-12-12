"""
seren_lyceum.trainer.caption
════════════════════════════════════════════════════════════════════════
The caption helper: a vision model looks at each picture in a dataset and
writes what a LoRA's caption should say, by the rule of the LoRA's kind
(seren_lyceum.image.LORA_KINDS: a character's captions leave the person out,
a style's leave the look out). It writes out/captions.jsonl and touches
nothing else; the person reads them, fixes what they like, and the service
puts them into the dataset when asked. Optional by design: lowering the bar
is the point (Chad, 9 Dec 2026), taking the data out of the person's hands
is not.

    prepare    which pictures need a caption (all of them with overwrite)
    download   the vision model (once; HF caches it)
    train      a caption per picture, as it goes (a clip: its middle frame)
    evaluate   -
    export     out/captions.jsonl, every row with what it said before

Runs in the picture training environment: torch, transformers (a version
with AutoModelForImageTextToText), Pillow, and PyAV for clips.
SEREN_LYCEUM_FAKE_TRAIN=1 writes stand-in captions with no model.
"""
from __future__ import annotations

import json
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any

from .fetch import Stopped, get_model
from .run import STAGES, Run


def prepare(r: Run) -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in (r.d / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    over = bool(r.params.get("overwrite"))
    todo = [x for x in rows if over or not str(x.get("caption") or "").strip()]
    print(f"{len(todo)} of {len(rows)} to caption" + ("" if over else " (the ones that have a caption are left alone)"),
          flush=True)
    r.set(rows_train=len(todo), rows_eval=0, data_kind="captions")
    if not todo:
        print("nothing to do: every picture already has a caption (switch on 'write them all again' to redo them)",
              flush=True)
    return todo


def clean(text: str, trigger: str) -> str:
    t = re.sub(r"\s+", " ", text or "").strip().strip('"').strip()
    t = re.sub(r"^(caption|here is (a|the) caption)[^:]*:\s*", "", t, flags=re.I)
    if trigger:
        # one spelling: "Wr3n" at a sentence start is another token to the text encoder (9 Dec 2026)
        t = re.sub(rf"(?<![\w]){re.escape(trigger)}(?![\w])", trigger, t, flags=re.I)
        if not t.startswith(trigger):
            t = f"{trigger}, {t}"
    return t


def picture(path: Path):
    """The picture to look at: the image itself, or a clip's middle frame."""
    from PIL import Image
    if path.suffix.lower() == ".mp4":
        import av
        with av.open(str(path)) as c:
            frames = [f.to_image() for f in c.decode(video=0)]
        if not frames:
            raise ValueError(f"{path.name} has no frames")
        return frames[len(frames) // 2].convert("RGB")
    return Image.open(path).convert("RGB")


class Eyes:
    def __init__(self, model_id: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        # any model a person adds comes through here: its weights, never its code
        safe = {"local_files_only": True, "trust_remote_code": False}
        self.proc = AutoProcessor.from_pretrained(model_id, **safe)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0",
                                                                 use_safetensors=True, **safe)
        self.model.eval()

    SYSTEM = "You are a helpful image captioner."

    def _ask(self, img, prompt: str):
        """The question, in the shape this model takes. They disagree: most
        want the picture inside the message as a part; JoyCaption's template
        calls .replace on the text (9 Dec 2026), so it wants plain strings
        and the picture beside them; some refuse a system message. Each shape
        is tried until one carries the PICTURE, and that one is kept. A
        template that drops an image part without a word would otherwise have
        a model captioning pictures it never saw, quite confidently."""
        parts = [{"type": "image", "image": img}, {"type": "text", "text": prompt}]
        sysm = [{"role": "system", "content": self.SYSTEM}]
        # in "parts" EVERY message is a list of parts: a plain-string system
        # message breaks that shape for Qwen-VL (10 Dec 2026)
        sysp = [{"role": "system", "content": [{"type": "text", "text": self.SYSTEM}]}]
        shapes = {"parts": lambda: self._parts(sysp + [{"role": "user", "content": parts}]),
                  "plain": lambda: self._plain(sysm + [{"role": "user", "content": prompt}], img),
                  "parts, no system": lambda: self._parts([{"role": "user", "content": parts}]),
                  "plain, no system": lambda: self._plain([{"role": "user", "content": prompt}], img)}
        why = ""
        for name in [self.shape] if self.shape else list(shapes):
            try:
                inputs = shapes[name]()
            except Exception as e:  # noqa: BLE001 - the next shape
                why = f"{type(e).__name__}: {e}"
                continue
            if self._shown(inputs, prompt):
                if not self.shape:
                    print(f"(it takes its pictures as: {name})", flush=True)
                self.shape = name
                return inputs
            why = "its chat template left the picture out"
        raise RuntimeError(f"couldn't show this model a picture ({why[:200]}); pick another captioning model")

    shape = ""

    def _shown(self, inputs, prompt: str) -> bool:
        """Whether the question really has the picture IN it: pixels in the
        bundle, and a place for them among the words. Pixels alone prove
        nothing: Qwen3-VL asked the wrong way carried 988 patches of picture
        beside 24 tokens of text with no slot for any of it (10 Dec 2026)."""
        if not any(k.startswith(("pixel_", "image", "flattened_patches")) for k in inputs):
            return False
        ids = inputs["input_ids"][0]
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        tok = getattr(self.proc, "tokenizer", None)
        mark = getattr(self.proc, "image_token_id", None)
        if mark is None and isinstance(getattr(self.proc, "image_token", None), str) and tok is not None:
            mark = tok.convert_tokens_to_ids(self.proc.image_token)
        if isinstance(mark, int) and mark in ids:
            return True
        # a model that names no marker, or fills the slot with other tokens:
        # the picture's share makes the question far longer than its words
        words = len(tok(self.SYSTEM + prompt)["input_ids"]) if tok is not None else len(ids)
        return len(ids) > words + 48

    def _parts(self, msgs):
        return self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                             return_tensors="pt")

    def _plain(self, msgs, img):
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.proc(text=[text], images=[img], return_tensors="pt")

    def look(self, img, prompt: str, max_tokens: int, temperature: float) -> str:
        inputs = self._ask(img, prompt).to(self.model.device)
        for k, v in list(inputs.items()):
            if hasattr(v, "is_floating_point") and v.is_floating_point():
                inputs[k] = v.to(self.model.dtype)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                      temperature=temperature if temperature > 0 else None,
                                      top_p=0.9 if temperature > 0 else None)
        new = out[0][inputs["input_ids"].shape[1]:]
        return self.proc.tokenizer.decode(new, skip_special_tokens=True)


def run_caption_job(d: Path) -> int:
    from ..image import caption_prompt
    r = Run(d)
    r.set(state="running", started_at=time.time(), fake=r.fake, pid=os.getpid(), kind="caption")
    p = r.params
    trig = str(p.get("trigger") or "").strip()
    prompt = caption_prompt(str(p.get("lora_kind") or "character"), trig, str(p.get("subject") or ""),
                            str(p.get("prompt") or ""))
    try:
        r.stage("prepare", "finding the pictures that need a caption")
        todo = prepare(r)
        print(f"the instruction:\n  {prompt}", flush=True)
        r.stage("download", f"getting the vision model ({r.spec.get('base_model')})")
        eyes = None if (r.fake or not todo) else Eyes(get_model(r, str(r.spec["base_model"])))
        r.stage("train", "looking at each picture and writing what it shows")
        out = r.out / "captions.jsonl"
        done = 0
        with out.open("w", encoding="utf-8") as fh:
            for i, row in enumerate(todo, 1):
                if r.stopping():
                    break
                t0 = time.time()
                if eyes is None:
                    said = clean(f"a stand-in caption for {Path(row['media']).name}", trig)
                else:
                    img = picture(r.d / "data" / row["media"])
                    said = clean(eyes.look(img, prompt, int(p.get("max_tokens", 160)), float(p.get("temperature", 0.6))),
                                 trig)
                fh.write(json.dumps({"media": row["media"], "caption": said, "before": row.get("caption") or ""},
                                    ensure_ascii=False) + "\n")
                fh.flush()
                done = i
                r.set(step=i, total=len(todo), message=f"captioned {i} of {len(todo)}")
                r.metric({"step": i, "total": len(todo), "seconds": round(time.time() - t0, 2)})
                if i <= 3 or i % 10 == 0 or i == len(todo):
                    r.say("PROGRESS", {"step": i, "total": len(todo)})
                    print(f"  {Path(row['media']).name}: {said}", flush=True)
        r.stage("evaluate", "-")
        r.stage("export", "the captions are ready to read")
        r.say("COMPLETE", "out/captions.jsonl")
        stopped = r.stopping()
        r.finish("stopped" if stopped else "done",
                 f"stopped after {done}; those are kept" if stopped else f"{done} captions written: read them, then use them",
                 artifacts=["captions.jsonl"], captioned=done, stage_index=len(STAGES))
        return 0
    except Stopped:
        r.finish("stopped", "stopped while it was getting the model")
        return 0
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        r.say("ERROR", f"{type(e).__name__}: {e}")
        r.finish("failed", f"{type(e).__name__}: {e}")
        return 1
