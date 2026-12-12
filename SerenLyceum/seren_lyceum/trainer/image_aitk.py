"""
seren_lyceum.trainer.image_aitk
════════════════════════════════════════════════════════════════════════
A picture run: images (or clips) and their captions in, a LoRA for ComfyUI
out. ostris/ai-toolkit does the training (MIT; it knows every model family);
this is the Lyceum's half around it, told in the same five stages:

    prepare    the pictures and their captions laid out the way ai-toolkit
               reads them (001.png beside 001.txt), the trigger word put in
    download   nothing to fetch by hand - ai-toolkit pulls the model itself -
               but a gated model is asked about first, so "accept the licence"
               is said in words before an hour of loading, not after
    train      ai-toolkit's run.py on a config written from the job, its
               progress bar read into status.json and metrics.jsonl, its
               sample grid copied out as it draws (step 0 is the untrained
               model: the row to beat), STOP answered with Ctrl+C, which
               ai-toolkit takes as "save and finish"
    evaluate   there is no number for "does it look like her": the grid is
               the exam and the person's eyes mark it
    export     the LoRA and every checkpoint, a card saying how it was made,
               and how to load it in ComfyUI

Runs in the picture training environment (local.image_python, an ai-toolkit
venv with seren-lyceum installed beside it); the checkout's folder comes in
SEREN_LYCEUM_AI_TOOLKIT. SEREN_LYCEUM_FAKE_TRAIN=1 walks the stages with no
model, for the tests and the page.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Optional

import yaml

from .run import STAGES, Run

# "wren_krea_v2:  10%|█  | 250/2500 [45:12<6:00:00, 11.2s/it, lr: 1.0e-04 loss: 3.512e-01]"
BAR = re.compile(r"^(?P<label>[^:|]*?):?\s*\d+%\|[^|]*\|\s*(?P<a>\d+)/(?P<b>\d+)\s*\[(?P<el>[^<\]]*)<(?P<left>[^,\]]*)"
                 r"(?:,\s*(?P<rate>[^,\]]*))?(?:,\s*lr:\s*(?P<lr>[\d.e+-]+))?(?:\s*loss:\s*(?P<loss>[\d.e+-]+))?")
SAMPLE = re.compile(r"__(\d{9})_(\d+)\.(jpg|jpeg|png|webp|mp4|gif)$")
CKPT = re.compile(r"_(\d{9})(.*)\.safetensors$")
DDPM_ARCHS = {"sdxl", "sd1", "sd15", "sd2"}


def seconds(text: str) -> Optional[int]:
    """tqdm's "6:00:00" / "01:23" as seconds; None for "?"."""
    try:
        parts = [int(x) for x in text.strip().split(":")]
    except ValueError:
        return None
    total = 0
    for p in parts:
        total = total * 60 + p
    return total


def parse_bar(line: str) -> Optional[dict[str, Any]]:
    m = BAR.search(line)
    if not m:
        return None
    out: dict[str, Any] = {"label": m.group("label").strip(), "step": int(m.group("a")), "total": int(m.group("b")),
                           "eta_s": seconds(m.group("left") or "")}
    if m.group("loss"):
        out["loss"] = float(m.group("loss"))
    if m.group("lr"):
        out["lr"] = float(m.group("lr"))
    rate = (m.group("rate") or "").strip()
    if rate.endswith("s/it"):
        try:
            out["s_per_step"] = float(rate[:-4])
        except ValueError:
            pass
    elif rate.endswith("it/s"):
        try:
            out["s_per_step"] = round(1 / float(rate[:-4]), 3)
        except (ValueError, ZeroDivisionError):
            pass
    return out


def run_name(spec: dict[str, Any]) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", str(spec.get("name") or "lora").lower()).strip("_")[:48] or "lora"


# ── prepare ─────────────────────────────────────────────────────────────────
def prepare(r: Run) -> dict[str, Any]:
    data = r.d / "data"
    rows = [json.loads(x) for x in (data / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    video = r.params.get("modality") == "video"
    rows = [x for x in rows if (x.get("type") == "video") == video] or rows
    if len(rows) < 3:
        raise ValueError(f"a LoRA needs more than {len(rows)} picture(s); aim for 20 or more")
    trig = str(r.params.get("trigger") or "").strip()
    ds = r.work / "dataset"
    if ds.exists():
        shutil.rmtree(ds)
    ds.mkdir(parents=True)
    bare = 0
    for x in rows:
        src = data / x["media"]
        dest = ds / Path(x["media"]).name
        try:
            os.link(src, dest)
        except OSError:
            shutil.copyfile(src, dest)
        cap = str(x.get("caption") or "").strip()
        if not cap:
            bare += 1
        if trig and trig.lower() not in cap.lower():
            cap = f"{trig}, {cap}" if cap else trig
        dest.with_suffix(".txt").write_text(cap, encoding="utf-8")
    msg = f"{len(rows)} {'clips' if video else 'pictures'} to learn from"
    if bare:
        msg += f"; {bare} with no caption (they learn from the trigger word alone)"
        r.set(warning=f"{bare} of {len(rows)} have no caption: the caption helper can write them before you train")
    print(msg + ".", flush=True)
    r.set(rows_train=len(rows), rows_eval=0, data_kind="video" if video else "image", uncaptioned=bare)
    r.say("METRIC", {"rows_train": len(rows), "uncaptioned": bare})
    return {"rows": rows, "folder": ds, "captions": [str(x.get("caption") or "") for x in rows]}


# ── download ────────────────────────────────────────────────────────────────
def download(r: Run) -> None:
    base = str(r.spec.get("base_model") or "")
    if r.fake or Path(base).exists():
        print(f"using the model at {base}" if Path(base).exists() else "fake run: no model", flush=True)
        return
    try:
        from huggingface_hub import auth_check
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except ImportError:
        print(f"ai-toolkit fetches {base} itself on first use (once; the Hugging Face cache keeps it)", flush=True)
        return
    try:
        auth_check(base)
    except GatedRepoError:
        raise RuntimeError(f"{base} is gated: accept its licence at https://huggingface.co/{base} with the Hugging Face "
                           f"account this box is logged in as, then start again")
    except RepositoryNotFoundError:
        raise RuntimeError(f"Hugging Face has no model called {base} (or this box's login can't see it)")
    except Exception as e:  # noqa: BLE001 - offline, rate-limited: let ai-toolkit try and say
        print(f"couldn't ask Hugging Face about {base} ({type(e).__name__}); ai-toolkit will try", flush=True)
        return
    print(f"ai-toolkit fetches {base} itself on first use (once; the Hugging Face cache keeps it)", flush=True)


# ── the config ai-toolkit reads ─────────────────────────────────────────────
def build_config(r: Run, prep: dict[str, Any]) -> dict[str, Any]:
    from ..image import sample_prompts
    p, spec = r.params, r.spec
    arch = str(spec.get("arch") or "")
    video = p.get("modality") == "video"
    ddpm = arch in DDPM_ARCHS
    name = run_name(spec)
    model = {"name_or_path": spec["base_model"], "arch": arch, "quantize": True, "low_vram": False,
             **dict(p.get("model") or {})}
    if p.get("quantize") is not None:
        model["quantize"] = bool(p["quantize"])
    res = [int(x) for x in (p.get("resolution") or [512, 768, 1024])]
    if video and res == [512, 768, 1024]:
        res = [480]
    dataset = {"folder_path": str(prep["folder"]), "caption_ext": "txt",
               "caption_dropout_rate": float(p.get("caption_dropout", 0.05)), "shuffle_tokens": False,
               "cache_latents_to_disk": not video, "resolution": res}
    if video:
        dataset.update(num_frames=int(p.get("num_frames", 33)), fps=int(p.get("fps", 16)))
    train = {"batch_size": int(p.get("batch_size", 1)), "steps": int(p["steps"]), "gradient_accumulation": 1,
             "train_unet": True, "train_text_encoder": False, "gradient_checkpointing": True,
             "noise_scheduler": "ddpm" if ddpm else "flowmatch", "optimizer": str(p.get("optimizer") or "adamw8bit"),
             "lr": float(p["learning_rate"]), "dtype": "bf16"}
    if not ddpm:
        train["cache_text_embeddings"] = True
    if video:
        train["timestep_type"] = "linear"
        if arch.startswith("wan22_14b"):
            train["switch_boundary_every"] = 10
        if not p.get("sample_video"):
            train["disable_sampling"] = True
    kind = str(p.get("lora_kind") or "character")
    prompts = [str(x) for x in (p.get("sample_prompts") or [])] or \
        sample_prompts(kind, str(p.get("trigger") or ""), prep["captions"])
    w, h = (480, 832) if video else (832, 1216) if kind == "character" else (1024, 1024)
    sample = {"sampler": "ddpm" if ddpm else "flowmatch", "sample_every": int(p.get("sample_every", 250)),
              "width": w, "height": h, "prompts": prompts, "neg": "", "seed": int(p.get("sample_seed", 42)),
              "walk_seed": True}
    if float(p.get("guidance") or 0) > 0:
        sample["guidance_scale"] = float(p["guidance"])
    if int(p.get("sample_steps") or 0) > 0:
        sample["sample_steps"] = int(p["sample_steps"])
    if video:
        sample.update(num_frames=int(p.get("num_frames", 33)), fps=int(p.get("fps", 16)))
    process = {"type": "sd_trainer", "training_folder": str(r.work / "aitk"), "device": "cuda:0",
               "network": {"type": "lora", "linear": int(p["lora_rank"]), "linear_alpha": int(p["lora_alpha"])},
               "save": {"dtype": "bf16", "save_every": int(p.get("save_every", 250)),
                        "max_step_saves_to_keep": int(p.get("keep_checkpoints", 12))},
               "datasets": [dataset], "train": train, "model": model, "sample": sample}
    if p.get("trigger"):
        process["trigger_word"] = str(p["trigger"])
    return {"job": "extension", "config": {"name": name, "process": [process]},
            "meta": {"name": name, "made_by": "seren-lyceum", "lora_kind": kind}}


# ── train ───────────────────────────────────────────────────────────────────
class Watch:
    """ai-toolkit's output, read as it comes: every line to the log (the
    progress bar thinned to one line in fifteen seconds), the bar into the
    status and the metrics, the sample grid copied out of its folder."""

    def __init__(self, r: Run, name: str, total: int, prompts: list[str]):
        self.r, self.name, self.total, self.prompts = r, name, total, prompts
        self.lock = threading.Lock()
        self.last_print = 0.0
        self.last_metric_step = -1
        self.step = 0
        self.samples: dict[str, list[str]] = {}
        self.ckpts: list[int] = []

    def set(self, **change: Any) -> None:
        with self.lock:
            self.r.set(**change)

    def line(self, text: str) -> None:
        bar = parse_bar(text)
        if bar is None:
            if text.strip():
                print(text, flush=True)
                if text.startswith("Saved checkpoint") or "Traceback" in text:
                    self.set(message=text.strip()[:200])
            return
        now = time.time()
        training = bar["label"] == self.name or ("loss" in bar)
        if training:
            self.step = bar["step"]
            change = {"step": bar["step"], "total": bar["total"], "eta_s": bar.get("eta_s"),
                      "message": f"learning: step {bar['step']} of {bar['total']}"}
            if "loss" in bar:
                change["loss"] = bar["loss"]
            if "s_per_step" in bar:
                change["s_per_step"] = bar["s_per_step"]
            self.set(**change)
            if bar["step"] != self.last_metric_step and "loss" in bar:
                self.last_metric_step = bar["step"]
                self.r.metric({k: bar[k] for k in ("step", "total", "loss", "lr") if k in bar})
        else:
            self.set(message=f"{bar['label'].lower() or 'working'}: {bar['step']} of {bar['total']}")
        if now - self.last_print > 15 or bar["step"] == bar["total"]:
            self.last_print = now
            if training:
                self.r.say("PROGRESS", {k: bar[k] for k in ("step", "total", "loss", "lr") if k in bar})
            else:
                print(text.strip(), flush=True)

    def mirror(self) -> None:
        """New samples into out/samples/step-NNNNNN/, and the index the page reads."""
        src = self.r.work / "aitk" / self.name / "samples"
        if not src.is_dir():
            return
        changed = False
        for p in sorted(src.iterdir()):
            m = SAMPLE.search(p.name)
            if not m:
                continue
            step, i, ext = int(m.group(1)), int(m.group(2)), m.group(3)
            dest = self.r.out / "samples" / f"step-{step:06d}" / f"{i:02d}.{ext}"
            if dest.exists() or p.stat().st_size == 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            self.samples.setdefault(str(step), []).append(str(dest.relative_to(self.r.out)).replace("\\", "/"))
            changed = True
        if changed:
            index = {"prompts": self.prompts, "steps": {k: sorted(v) for k, v in sorted(self.samples.items(), key=lambda kv: int(kv[0]))},
                     "before_training": "0", "say": "step 0 is the model before it learned anything: the row to beat"}
            from ..jobs import replace_atomic
            replace_atomic(self.r.out / "samples.json", json.dumps(index, indent=1))
            self.set(samples_at=sorted(int(k) for k in self.samples))
        ck = self.r.work / "aitk" / self.name
        steps = sorted({int(m.group(1)) for f in ck.glob("*.safetensors") if (m := CKPT.search(f.name))})
        if steps != self.ckpts:
            self.ckpts = steps
            self.set(checkpoints=steps)


def train(r: Run, prep: dict[str, Any]) -> dict[str, Any]:
    cfg = build_config(r, prep)
    name = cfg["config"]["name"]
    proc_cfg = cfg["config"]["process"][0]
    (r.work / "aitk").mkdir(exist_ok=True)
    cfg_path = r.work / "aitk.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    shutil.copyfile(cfg_path, r.out / "ai-toolkit-config.yaml")
    total = int(proc_cfg["train"]["steps"])
    watch = Watch(r, name, total, list(proc_cfg["sample"]["prompts"]))
    r.set(step=0, total=total, run_name=name)
    if r.fake:
        _fake_train(r, watch, name, total)
        return {"name": name, "watch": watch, "stopped": r.stopping()}
    aitk = Path(os.environ.get("SEREN_LYCEUM_AI_TOOLKIT") or "")
    if not (aitk / "run.py").is_file():
        raise RuntimeError(f"no ai-toolkit at {aitk or '(unset)'}: set local.ai_toolkit to the checkout's folder")
    print(f"ai-toolkit: {aitk}\nconfig: {cfg_path}", flush=True)
    proc = subprocess.Popen([sys.executable, "run.py", str(cfg_path)], cwd=str(aitk), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    reader = threading.Thread(target=_pump, args=(proc, watch), daemon=True)
    reader.start()
    asked_at = 0.0
    while proc.poll() is None:
        time.sleep(5)
        try:
            watch.mirror()
        except OSError:
            pass
        if r.stopping() and not asked_at:
            asked_at = time.time()
            print("asked to stop: telling ai-toolkit to save where it is and finish", flush=True)
            watch.set(message="stopping: saving where it is")
            proc.send_signal(signal.SIGINT)
        elif asked_at and time.time() - asked_at > 75:
            proc.terminate()
    reader.join(timeout=10)
    watch.mirror()
    if proc.returncode != 0 and not asked_at:
        raise RuntimeError(f"ai-toolkit stopped with exit code {proc.returncode}; the log above says why")
    return {"name": name, "watch": watch, "stopped": bool(asked_at)}


def _pump(proc: subprocess.Popen, watch: Watch) -> None:
    """Split the child's output on newlines AND carriage returns: a progress
    bar rewrites its line with \\r and never ends it (Theatre's trap)."""
    buf = b""
    fd = proc.stdout.fileno()
    while True:
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
        parts = re.split(rb"[\r\n]", buf)
        buf = parts.pop()
        for part in parts:
            try:
                watch.line(part.decode("utf-8", errors="replace"))
            except Exception:  # noqa: BLE001 - one odd line must not stop the reading
                pass
    if buf:
        watch.line(buf.decode("utf-8", errors="replace"))


def _fake_train(r: Run, watch: Watch, name: str, total: int) -> None:
    folder = r.work / "aitk" / name
    (folder / "samples").mkdir(parents=True, exist_ok=True)
    every = max(1, total // 4)
    png = _tiny_png()
    for step in range(0, total + 1, every):
        for i in range(2):
            (folder / "samples" / f"{int(time.time() * 1000)}__{step:09d}_{i}.png").write_bytes(png)
        if step:
            (folder / f"{name}_{step:09d}.safetensors").write_bytes(b"fake")
        watch.line(f"{name}: {int(step / total * 100)}%|##| {step}/{total} [00:01<00:02, 1.00s/it, lr: 1.0e-04 "
                   f"loss: {1 / (1 + step):.3e}]")
        watch.mirror()
        if r.stopping():
            return
    (folder / f"{name}.safetensors").write_bytes(b"fake")


def _tiny_png() -> bytes:
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"\x00\xb0\x60\x30"
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


# ── export ──────────────────────────────────────────────────────────────────
def export(r: Run, done: dict[str, Any]) -> list[str]:
    name = done["name"]
    src = r.work / "aitk" / name
    made: list[str] = []
    final: Optional[str] = None
    ckpts: list[dict[str, Any]] = []
    for f in sorted(src.glob("*.safetensors")):
        m = CKPT.search(f.name)
        if m:
            dest = r.out / "checkpoints" / f"{name}-step{int(m.group(1)):06d}{m.group(2)}.safetensors"
            dest.parent.mkdir(exist_ok=True)
            shutil.move(str(f), dest)
            ckpts.append({"step": int(m.group(1)), "file": str(dest.relative_to(r.out)).replace("\\", "/")})
        else:
            shutil.move(str(f), r.out / f.name)
            made.append(f.name)
            final = final or f.name
    made += sorted({c["file"] for c in ckpts})
    p = r.params
    model = {"use_on": p.get("use_on")}
    card = {"kind": "seren-lyceum-lora", "name": name, "lora_kind": p.get("lora_kind"), "trigger": p.get("trigger"),
            "base_model": r.spec.get("base_model"), "arch": r.spec.get("arch"), "modality": p.get("modality"),
            "steps": p.get("steps"), "rank": p.get("lora_rank"), "learning_rate": p.get("learning_rate"),
            "trained_steps": done["watch"].step, "stopped_early": done["stopped"], "final": final,
            "checkpoints": ckpts, "use_on": model.get("use_on") or r.spec.get("base_model")}
    (r.out / "lora-card.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    trig = p.get("trigger")
    (r.out / "HOW-TO-USE.txt").write_text(f"""Your LoRA: {final or '(none saved - see the log)'}

In ComfyUI:
  1. Put the .safetensors file in ComfyUI/models/loras/ (a folder per model family keeps
     the list tidy: loras/{r.spec.get('arch') or 'family'}/).
  2. Add a "Load LoRA" node between the checkpoint loader and the sampler, and pick it.
     Strength 1.0 to start; 0.7-0.8 if it overpowers the prompt, up to 1.2 if it's faint.
  3. Use it on: {card['use_on']}.
{f'  4. Put the trigger word in your prompt: {trig}' if trig else '  4. No trigger word: it is always on when loaded.'}

Not sure the last one is the best? checkpoints/ has one every {p.get('save_every', 250)} steps, and
the run page's sample grid shows what each step drew. Earlier often means more flexible,
later means more faithful. Pick by eye.
""", encoding="utf-8")
    made += ["lora-card.json", "HOW-TO-USE.txt", "ai-toolkit-config.yaml"]
    for cache in ("_latent_cache", "_t_e_cache"):      # gigabytes, only good for this run
        shutil.rmtree(r.work / "dataset" / cache, ignore_errors=True)
    return made


def run_image_job(d: Path) -> int:
    r = Run(d)
    r.set(state="running", started_at=time.time(), fake=r.fake, pid=os.getpid(), kind="image")
    if r.fake:
        print("FAKE RUN (SEREN_LYCEUM_FAKE_TRAIN=1): the stages are walked, no LoRA is trained.", flush=True)
    try:
        r.stage("prepare", "laying out the pictures and their captions")
        prep = prepare(r)
        r.stage("download", f"checking the model ({r.spec.get('base_model')})")
        download(r)
        r.stage("train", "learning (the first minutes are ai-toolkit loading the model and drawing the "
                         "before-training samples)")
        done = train(r, prep)
        r.stage("evaluate", "the sample grid is the exam: your eyes mark it")
        r.stage("export", "saving the LoRA and its checkpoints")
        made = export(r, done)
        main = next((m for m in made if m.endswith(".safetensors") and "/" not in m), "")
        if not main and not any(m.endswith(".safetensors") for m in made):
            raise RuntimeError("ai-toolkit finished but saved no LoRA; the log says why")
        r.say("COMPLETE", f"out/{main or made[0]}")
        r.finish("stopped" if done["stopped"] else "done",
                 "stopped when asked; what it had learned so far was saved" if done["stopped"] else "done",
                 artifacts=made, stage_index=len(STAGES))
        return 0
    except Exception as e:  # noqa: BLE001 - every failure is said, in the status and the log
        traceback.print_exc()
        r.say("ERROR", f"{type(e).__name__}: {e}")
        r.finish("failed", f"{type(e).__name__}: {e}")
        return 1
