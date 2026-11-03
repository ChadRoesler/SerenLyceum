"""
seren_lyceum.voice
════════════════════════════════════════════════════════════════════════
Teaching a voice: clips of someone speaking in, a text-to-speech model that
sounds like them out. The service's half: what a voice dataset is, the models
a voice can start from, and the effort levels in words. The trainer's half is
seren_lyceum.trainer.voice_qwen.

A voice dataset is a folder of WAV clips and what each one says, in whichever
of the common shapes you already have:

    manifest.jsonl   {"audio": "clips/001.wav", "text": "..."} per line
                     (rows with "passed": false are left out)
    metadata.csv     LJSpeech: id|text, the clips in wavs/<id>.wav
    pairs            001.wav beside 001.txt

Where the audio came from is not asked and not checked: we just train. The
clips are copied in as they are; the trainer resamples. A ref.wav at the top
is kept as the voice's reference; without one the trainer stitches one from
the cleanest clips.

What the first trainings taught (2 Nov 2026), built in as the defaults:
- Qwen3-TTS full fine-tuning at the quick-start learning rate (2e-5) wrecks
  the model on a small corpus, worse every pass: first it stops knowing when
  to stop, then it babbles. 2e-6 for 10 passes read every test line right.
- The untrained base model, cloning from 20 s of the same voice, was already
  clean. So every voice run hears the base model first: the "no training"
  route is the first row of the exam, and training has to beat it.
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import struct
import zipfile
from pathlib import Path
from typing import Any, Optional

VOICE_MODELS = [
    {"id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "size": "1.7B",
     "say": "The one we tested. Faster than real time on the Spark, reads every line, clones well even untrained.",
     "need_gb": 24, "tokenizer": "Qwen/Qwen3-TTS-Tokenizer-12Hz"},
    {"id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base", "size": "0.6B",
     "say": "Smaller and quicker; for a box with less room. Not tested here yet.",
     "need_gb": 12, "tokenizer": "Qwen/Qwen3-TTS-Tokenizer-12Hz"},
]

VOICE_EFFORT = {
    "light": {"say": "A few passes. Quick to see whether training helps this voice at all.",
              "epochs": 4, "learning_rate": 2e-6},
    "normal": {"say": "Ten gentle passes: what read every test line right on 2 Nov 2026.",
               "epochs": 10, "learning_rate": 2e-6},
    "thorough": {"say": "More passes, gentler steps. For a bigger corpus; stops itself if it starts getting worse.",
                 "epochs": 16, "learning_rate": 1.5e-6},
}

VOICE_DEFAULTS = {"batch_size": 2, "grad_accum": 4, "seed": 42,
                  # how many clips are held back as the exam (it reads them after every pass)
                  "exam_clips": 4,
                  # stop when the exam gets this much worse than the best pass, twice running
                  "stop_when_worse": 0.15,
                  # the name the voice answers to when you use it (custom_voice speaker)
                  "speaker": "voice"}

ROUTES = [
    {"have": "20 seconds of clean audio", "do": "No training: the base model clones it. The first row of every voice run's exam."},
    {"have": "10-20 minutes of clips with transcripts", "do": "Qwen3-TTS 1.7B fine-tune here, 10 gentle passes (~5 minutes on a GB10)."},
    {"have": "a Jetson Nano or Xavier", "do": "Train elsewhere; on the Nano, Kokoro-class voices, or send speech to a bigger box."},
]


class VoiceDatasetError(ValueError):
    pass


def wav_info(path: Path) -> Optional[dict[str, Any]]:
    """Sample rate, channels and length of a WAV, from its header alone
    (PCM or float; no audio library needed in the service)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return None
            rate = channels = bits = None
            while True:
                ck = fh.read(8)
                if len(ck) < 8:
                    return None
                cid, size = ck[:4], struct.unpack("<I", ck[4:])[0]
                if cid == b"fmt ":
                    fmt = fh.read(size)
                    channels, rate = struct.unpack_from("<HI", fmt, 2)
                    bits = struct.unpack_from("<H", fmt, 14)[0]
                elif cid == b"data":
                    if not (rate and channels and bits):
                        return None
                    return {"rate": rate, "channels": channels,
                            "seconds": size / (rate * channels * max(1, bits // 8))}
                else:
                    fh.seek(size + (size & 1), 1)
    except OSError:
        return None


def _find_root(d: Path) -> Path:
    """The folder that holds the manifest (a zip often wraps it in one more)."""
    for name in ("manifest.jsonl", "metadata.csv"):
        hits = sorted(d.rglob(name), key=lambda p: len(p.parts))
        if hits:
            return hits[0].parent
    kids = [p for p in d.iterdir() if not p.name.startswith((".", "__MACOSX"))]
    return kids[0] if len(kids) == 1 and kids[0].is_dir() else d


def read_folder(src: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The clips in a voice folder and what was found: rows of
    {"src": path, "text": ...} and a report in words."""
    root = _find_root(Path(src))
    rows: list[dict[str, Any]] = []
    bad: list[dict[str, Any]] = []
    shape = ""
    if (root / "manifest.jsonl").is_file():
        shape = "manifest.jsonl"
        for i, raw in enumerate((root / "manifest.jsonl").read_text(encoding="utf-8-sig").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                r = json.loads(raw)
            except json.JSONDecodeError:
                bad.append({"line": i, "why": "not JSON"})
                continue
            if r.get("passed") is False:
                bad.append({"line": i, "why": "marked passed: false"})
                continue
            audio, text = r.get("audio") or r.get("path") or r.get("file"), r.get("text") or r.get("transcript")
            if not audio or not text:
                bad.append({"line": i, "why": "needs audio and text"})
                continue
            rows.append({"src": root / audio, "text": str(text).strip(), "line": i})
    elif (root / "metadata.csv").is_file():
        shape = "LJSpeech metadata.csv"
        text = (root / "metadata.csv").read_text(encoding="utf-8-sig")
        for i, parts in enumerate(csv.reader(io.StringIO(text), delimiter="|", quoting=csv.QUOTE_NONE), 1):
            if len(parts) < 2:
                continue
            cid, said = parts[0].strip(), (parts[2] if len(parts) > 2 and parts[2].strip() else parts[1]).strip()
            wav = next((p for p in (root / "wavs" / f"{cid}.wav", root / f"{cid}.wav") if p.is_file()), root / "wavs" / f"{cid}.wav")
            rows.append({"src": wav, "text": said, "line": i})
    else:
        shape = "WAV + TXT pairs"
        for wav in sorted(root.rglob("*.wav")):
            if wav.name.lower() == "ref.wav":
                continue
            txt = wav.with_suffix(".txt")
            if txt.is_file():
                rows.append({"src": wav, "text": txt.read_text(encoding="utf-8-sig").strip(), "line": 0})
            else:
                bad.append({"line": 0, "why": f"{wav.name} has no {txt.name} beside it"})
    good, seconds, rates = [], 0.0, {}
    for r in rows:
        info = wav_info(r["src"]) if r["src"].is_file() else None
        if info is None:
            bad.append({"line": r["line"], "why": f"{r['src'].name}: missing, or not a WAV"})
            continue
        if not r["text"]:
            bad.append({"line": r["line"], "why": f"{r['src'].name}: no transcript"})
            continue
        r["seconds"] = round(info["seconds"], 2)
        seconds += info["seconds"]
        rates[info["rate"]] = rates.get(info["rate"], 0) + 1
        good.append(r)
    ref = root / "ref.wav"
    found = {"rows": len(good), "shape_say": f"voice clips ({shape})", "shapes": {"voice": len(good)},
             "minutes": round(seconds / 60, 1), "seconds_avg": round(seconds / max(1, len(good)), 1),
             "sample_rates": {str(k): v for k, v in sorted(rates.items())},
             "has_ref": ref.is_file(), "unusable": len(bad), "unusable_shown": bad[:8], "mixed": False,
             "tokens_est": 0, "chars_avg": round(sum(len(r["text"]) for r in good) / max(1, len(good)))}
    return good, {**found, "_root": str(root)}


def import_folder(src: Path, dest_tmp: Path) -> dict[str, Any]:
    """Copy a voice folder's usable clips into dest_tmp/audio and write
    dest_tmp/data.jsonl. Returns what was found (no rows: nothing written)."""
    rows, found = read_folder(src)
    root = Path(found.pop("_root"))
    if not rows:
        why = found["unusable_shown"][0]["why"] if found["unusable_shown"] else "no WAV clips with transcripts in it"
        raise VoiceDatasetError(f"nothing in it can be used ({why})")
    (dest_tmp / "audio").mkdir(parents=True)
    with (dest_tmp / "data.jsonl").open("w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            name = f"{i:05d}-{r['src'].stem[:40]}.wav"
            shutil.copyfile(r["src"], dest_tmp / "audio" / name)
            fh.write(json.dumps({"audio": f"audio/{name}", "text": r["text"], "seconds": r["seconds"]},
                                ensure_ascii=False) + "\n")
    if (root / "ref.wav").is_file():
        shutil.copyfile(root / "ref.wav", dest_tmp / "ref.wav")
        ref_txt = root / "ref.txt"
        if ref_txt.is_file():
            shutil.copyfile(ref_txt, dest_tmp / "ref.txt")
    return found


def unzip_to(raw: bytes, dest: Path) -> Path:
    """A zip of a voice folder, unpacked safely (no paths that climb out)."""
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile:
        raise VoiceDatasetError("that isn't a zip file")
    dest.mkdir(parents=True)
    for info in z.infolist():
        target = (dest / info.filename).resolve()
        if dest.resolve() not in target.parents and target != dest.resolve():
            raise VoiceDatasetError(f"the zip has a path that climbs out of it: {info.filename}")
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with z.open(info) as s, open(target, "wb") as d:
            shutil.copyfileobj(s, d)
    return dest
