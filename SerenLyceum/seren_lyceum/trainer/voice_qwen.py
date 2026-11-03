"""
seren_lyceum.trainer.voice_qwen
════════════════════════════════════════════════════════════════════════
A voice run: clips of someone speaking in, a Qwen3-TTS voice that sounds like
them out. The same five stages as a language model run, told the same way:

    prepare    the clips, a few held back as the exam, a reference clip
    download   the base model and its speech tokenizer (once; HF caches them)
    train      first the exam read by the UNTRAINED model cloning the voice
               (the no-training route, the row to beat), then the official
               Qwen3-TTS fine-tune, and the exam again after every pass:
               each line read, Whisper listens, the words it got right and
               whether it stopped by itself go in the metrics and the page
    evaluate   which pass read the exam best
    export     that pass as a voice model folder, with how to load it

The guard rails are what the first trainings taught (2 Nov 2026): a gentle
learning rate by default (2e-5 wrecked the model, worse every pass; 2e-6 read
every line right), every pass heard rather than trusted, and the run stops by
itself when the exam gets clearly worse twice running, keeping the best pass.

The training step follows QwenLM/Qwen3-TTS finetuning/sft_12hz.py (Apache-2.0), with one
fix: the text is projected (talker.text_projection) as generate() projects it. Then
the speaker embedding from the reference rides in slot 6, the talker learns
codebook 0 with the sub-talker's 15 codebooks at 0.3, and the saved model is a
custom_voice with the speaker at id 3000.

Runs in the voice training environment (local.voice_python): torch, qwen-tts,
openai-whisper, librosa, soundfile. SEREN_LYCEUM_FAKE_TRAIN=1 walks the stages
with silent clips and no model, for the tests and the page.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import struct
import time
import traceback
from pathlib import Path
from typing import Any, Optional

from .run import STAGES, Run

TOKENIZER = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
CODEC_HZ = 12.5                 # Qwen3-TTS 12Hz: about 12.5 codec frames a second
SPEAKER_ID = 3000               # where sft_12hz.py puts the new speaker
TAG = re.compile(r"[\[(][^\])]*[\])]")


def plain(text: str) -> str:
    """The words a listener should hear: cues like (laughs) and [whispers] dropped."""
    return re.sub(r"\s+", " ", TAG.sub(" ", text)).strip()


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", plain(text).lower()).split()


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d = d, [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (rw != hw))
    return d[-1] / max(1, len(r))


def token_cap(text: str) -> int:
    """Room for a slow, pausing reading (about 1.2 words a second) and no more:
    a line that hits it ran on instead of stopping."""
    return min(2048, int(len(words(text)) * 10 + 48))


# ── prepare ─────────────────────────────────────────────────────────────────
def prepare(r: Run) -> dict[str, Any]:
    data = r.d / "data"
    rows = [json.loads(x) for x in (data / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(rows) < 8:
        raise ValueError(f"a voice needs more clips than {len(rows)}; aim for 100 or more (10-20 minutes)")
    rng = random.Random(int(r.params.get("seed", 42)))
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["id"] = Path(row["audio"]).stem
        row["path"] = str(data / row["audio"])
    # the exam: clean, plain lines of a readable length, the same for every pass
    n_exam = max(2, min(int(r.params.get("exam_clips", 4)), len(rows) // 10))
    fit = [x for x in rows if not TAG.search(x["text"]) and 2.0 <= float(x.get("seconds") or 0) <= 12.0]
    exam = (fit or rows)[:n_exam]
    ids = {x["id"] for x in exam}
    train = [x for x in rows if x["id"] not in ids]
    ref_wav, ref_text = _reference(r, train)
    real = r.out / "samples" / "real"
    real.mkdir(parents=True, exist_ok=True)
    for x in exam:
        shutil.copyfile(x["path"], real / f"{x['id']}.wav")
    minutes = sum(float(x.get("seconds") or 0) for x in train) / 60
    r.set(rows_train=len(train), rows_eval=len(exam), data_kind="voice", minutes=round(minutes, 1))
    r.say("METRIC", {"rows_train": len(train), "rows_eval": len(exam)})
    print(f"{len(train)} clips ({minutes:.1f} minutes) to learn from, {len(exam)} held back as the exam.", flush=True)
    return {"train": train, "exam": exam, "ref_wav": ref_wav, "ref_text": ref_text}


def _reference(r: Run, train: list[dict]) -> tuple[str, str]:
    """The voice's reference: the dataset's ref.wav, or about 20 seconds
    stitched from its cleanest plain clips, at the 24 kHz the speaker encoder
    reads (a 44.1 kHz reference fails its check)."""
    data, out = r.d / "data", r.work / "ref.wav"
    if (data / "ref.wav").is_file():
        src, text = [str(data / "ref.wav")], (data / "ref.txt").read_text(encoding="utf-8").strip() \
            if (data / "ref.txt").is_file() else ""
        picked = []
    else:
        cand = sorted((x for x in train if not TAG.search(x["text"]) and 1.5 <= float(x.get("seconds") or 0) <= 9.0),
                      key=lambda x: -float(x.get("seconds") or 0))
        picked, total = [], 0.0
        for x in cand:
            picked.append(x)
            total += float(x.get("seconds") or 0)
            if total >= 18 or len(picked) >= 6:
                break
        if not picked:
            picked = train[:3]
        src, text = [x["path"] for x in picked], " ".join(plain(x["text"]) for x in picked)
    if r.fake:
        _silence(out, 2.0)
    else:
        import librosa
        import numpy as np
        import soundfile as sf
        parts = []
        for p in src:
            a, sr = sf.read(p, dtype="float32", always_2d=True)
            a = a.mean(axis=1)
            if sr != 24000:
                a = librosa.resample(a, orig_sr=sr, target_sr=24000)
            parts += [a, np.zeros(int(0.4 * 24000), dtype="float32")]
        sf.write(out, np.concatenate(parts), 24000)
    (r.work / "ref.txt").write_text(text, encoding="utf-8")
    print(f"reference: {'the dataset ref.wav' if not picked else f'{len(picked)} clips stitched'}"
          f"{' (transcript: ' + text[:80] + '...)' if text else ''}", flush=True)
    return str(out), text


def _silence(path: Path, seconds: float, rate: int = 24000) -> None:
    n = int(seconds * rate)
    with open(path, "wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", 36 + n * 2) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
                 + b"data" + struct.pack("<I", n * 2) + b"\x00\x00" * n)


# ── download ────────────────────────────────────────────────────────────────
def download(r: Run) -> tuple[str, str]:
    base, tok = r.spec["base_model"], str(r.params.get("tokenizer") or TOKENIZER)
    if r.fake:
        return base, tok
    from huggingface_hub import snapshot_download
    paths = []
    for repo in (base, tok):
        paths.append(repo if Path(repo).is_dir() else snapshot_download(repo_id=repo))
    print(f"model at {paths[0]}\nspeech tokenizer at {paths[1]}", flush=True)
    return paths[0], paths[1]


# ── the exam ────────────────────────────────────────────────────────────────
class Ears:
    """Whisper, loaded once, to hear what the voice actually said."""

    def __init__(self, name: str):
        import whisper
        self.m = whisper.load_model(name)

    def hear(self, wav, sr: int) -> str:
        import librosa
        import numpy as np
        a = np.asarray(wav, dtype="float32").reshape(-1)
        if sr != 16000:
            a = librosa.resample(a, orig_sr=sr, target_sr=16000)
        return self.m.transcribe(a, language="en")["text"].strip()


def exam(r: Run, model_dir: str, exam_rows: list[dict], label: str, tag: str, ears: Optional[Ears],
         clone: Optional[tuple[str, str]] = None) -> dict[str, Any]:
    """Every exam line read by one model; what Whisper heard, the words it got
    right, whether it stopped by itself. clone=(ref_wav, ref_text) reads with
    the untrained model cloning the voice; otherwise the trained speaker."""
    folder = r.out / "samples" / tag
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    tts = None
    if not r.fake:
        import torch
        from qwen_tts import Qwen3TTSModel
        tts = Qwen3TTSModel.from_pretrained(model_dir, device_map="cuda:0", dtype=torch.bfloat16,
                                            attn_implementation="sdpa")
        if clone:
            prompt = tts.create_voice_clone_prompt(ref_audio=clone[0], ref_text=clone[1]) \
                if hasattr(tts, "create_voice_clone_prompt") else None
    for x in exam_rows:
        cap = token_cap(x["text"])
        t0 = time.monotonic()
        if r.fake:
            secs, heard = 1.0 + len(words(x["text"])) / 3, plain(x["text"])
            _silence(folder / f"{x['id']}.wav", min(secs, 3.0))
        else:
            import soundfile as sf
            import torch
            torch.manual_seed(int(r.params.get("seed", 42)))
            if clone:
                kw = {"voice_clone_prompt": prompt} if prompt is not None else {"ref_audio": clone[0], "ref_text": clone[1]}
                wavs, sr = tts.generate_voice_clone(text=plain(x["text"]), language="English", max_new_tokens=cap, **kw)
            else:
                wavs, sr = tts.generate_custom_voice(text=plain(x["text"]), speaker=r.params["speaker"], max_new_tokens=cap)
            wav = wavs[0]
            sf.write(folder / f"{x['id']}.wav", wav, sr)
            secs = len(wav) / sr
            heard = ears.hear(wav, sr) if ears else ""
        wall = time.monotonic() - t0
        ran_on = secs >= cap / CODEC_HZ * 0.95
        w = wer(x["text"], heard)
        rows.append({"asked": plain(x["text"]), "expected": "", "got": heard, "epoch": tag, "label": label,
                     "audio": f"samples/{tag}/{x['id']}.wav", "real": f"samples/real/{x['id']}.wav",
                     "wer": round(w, 3), "ran_on": ran_on, "seconds": round(secs, 1),
                     "speed": round(secs / wall, 2) if wall > 0 else None})
        print(f"  {label}: {x['id']} {secs:4.1f}s, words wrong {w:.2f}{', RAN ON' if ran_on else ''}  heard: {heard[:70]!r}",
              flush=True)
    if tts is not None:
        import gc
        import torch
        del tts
        gc.collect()
        torch.cuda.empty_cache()
    with (r.out / "samples.jsonl").open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    mean = sum(x["wer"] for x in rows) / max(1, len(rows))
    ran = sum(1 for x in rows if x["ran_on"])
    speed = [x["speed"] for x in rows if x["speed"]]
    r.set(samples=sum(1 for _ in (r.out / "samples.jsonl").open(encoding="utf-8")))
    return {"label": label, "tag": tag, "exam_wer": round(mean, 3), "exam_ran_on": ran,
            "speed": round(sum(speed) / len(speed), 2) if speed else None}


# ── train ───────────────────────────────────────────────────────────────────
def encode(r: Run, tok_path: str, rows: list[dict]) -> None:
    """The clips as the codes the model learns (prepare_data.py's step)."""
    if r.fake:
        for x in rows:
            x["audio_codes"] = []
        return
    from qwen_tts import Qwen3TTSTokenizer
    tok = Qwen3TTSTokenizer.from_pretrained(tok_path, device_map="cuda:0")
    for i in range(0, len(rows), 16):
        part = rows[i:i + 16]
        enc = tok.encode([x["path"] for x in part])
        for x, codes in zip(part, enc.audio_codes):
            x["audio_codes"] = codes.cpu().tolist()
        r.set(message=f"turning the clips into the codes it learns: {min(i + 16, len(rows))} of {len(rows)}")
    del tok
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def save_checkpoint(base: str, dest: Path, unwrapped, speaker: str, spk_emb) -> None:
    """A custom_voice model folder: the base's files, the new weights, the
    speaker at id 3000 (sft_12hz.py's save, minus the base weights copy)."""
    import torch
    from safetensors.torch import save_file
    root = Path(base)

    def skip(d, names):
        return [n for n in names if Path(d) == root and (n.endswith(".safetensors") or n.endswith(".safetensors.index.json"))]
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(root, dest, ignore=skip)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    cfg["tts_model_type"] = "custom_voice"
    talker = cfg.get("talker_config", {})
    talker["spk_id"] = {speaker: SPEAKER_ID}
    talker["spk_is_dialect"] = {speaker: False}
    cfg["talker_config"] = talker
    (dest / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    state = {k: v.detach().to("cpu") for k, v in unwrapped.state_dict().items() if not k.startswith("speaker_encoder")}
    w = state["talker.model.codec_embedding.weight"]
    w[SPEAKER_ID] = spk_emb[0].detach().to(w.device).to(w.dtype)
    save_file(state, str(dest / "model.safetensors"))
    del state
    torch.cuda.empty_cache()


def train(r: Run, base: str, tok_path: str, prep: dict[str, Any], ears: Optional[Ears]) -> list[dict[str, Any]]:
    p = r.params
    epochs, bs, ga, lr = int(p["epochs"]), int(p["batch_size"]), int(p["grad_accum"]), float(p["learning_rate"])
    results = []
    r.set(message="hearing the untrained model clone the voice first: the row training has to beat")
    print("Before training: the base model cloning the voice from the reference.", flush=True)
    before = exam(r, base, prep["exam"], "before training (cloning, no training)", "before", ears,
                  clone=(prep["ref_wav"], prep["ref_text"]))
    before["epoch"] = 0
    results.append(before)
    r.metric({"step": 0, "exam_wer": before["exam_wer"], "exam_ran_on": before["exam_ran_on"], "pass": 0})
    if r.stopping():
        return results
    r.set(message="turning the clips into the codes it learns")
    rows = [{"audio": x["path"], "text": x["text"], "ref_audio": prep["ref_wav"], "id": x["id"], "path": x["path"]}
            for x in prep["train"]]
    encode(r, tok_path, rows)
    steps_per = math.ceil(len(rows) / bs)
    total = steps_per * epochs
    r.set(step=0, total=total, epoch=0)
    if r.fake:
        return results + _fake_passes(r, prep, epochs, steps_per, total)

    import torch
    from accelerate import Accelerator
    from qwen_tts import Qwen3TTSModel
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from transformers import AutoConfig
    from .qwen_tts_ft.dataset import TTSDataset

    torch.manual_seed(int(p.get("seed", 42)))
    acc = Accelerator(gradient_accumulation_steps=ga, mixed_precision="bf16")
    qwen = Qwen3TTSModel.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa")
    config = AutoConfig.from_pretrained(base)
    data = TTSDataset(rows, qwen.processor, config)
    loader = DataLoader(data, batch_size=bs, shuffle=True, collate_fn=data.collate_fn)
    opt = AdamW(qwen.model.parameters(), lr=lr, weight_decay=0.01)
    model, opt, loader = acc.prepare(qwen.model, opt, loader)
    model.train()
    spk_emb = None
    step, t0 = 0, time.monotonic()
    best, worse = None, 0
    thr = float(p.get("stop_when_worse", 0.15))
    for epoch in range(1, epochs + 1):
        for batch in loader:
            with acc.accumulate(model):
                input_ids, codec_ids = batch["input_ids"], batch["codec_ids"]
                emb = model.speaker_encoder(batch["ref_mels"].to(model.device).to(model.dtype)).detach()
                if spk_emb is None:
                    spk_emb = emb
                # the text goes through text_projection, as it does when the model speaks
                # (generate() always projects; upstream's sft_12hz.py does not, which crashes
                # the 0.6B, whose text is 2048 wide and its talker 1024, and trains the 1.7B on
                # inputs it never sees in use - Wren, 2 Nov 2026)
                text_e = model.talker.text_projection(model.talker.model.text_embedding(input_ids[:, :, 0]))                     * batch["text_embedding_mask"]
                codec_e = model.talker.model.codec_embedding(input_ids[:, :, 1]) * batch["codec_embedding_mask"]
                codec_e[:, 6, :] = emb
                x = text_e + codec_e
                for i in range(1, 16):
                    ci = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                    x = x + ci * batch["codec_mask"].unsqueeze(-1)
                out = model.talker(inputs_embeds=x[:, :-1, :], attention_mask=batch["attention_mask"][:, :-1],
                                   labels=batch["codec_0_labels"][:, 1:], output_hidden_states=True)
                hidden = out.hidden_states[0][-1]
                _, sub_loss = model.talker.forward_sub_talker_finetune(codec_ids[batch["codec_mask"]],
                                                                       hidden[batch["codec_mask"][:, :-1]])
                loss = out.loss + 0.3 * sub_loss
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            step += 1
            el = time.monotonic() - t0
            eta = el / step * (total - step)
            if step % 5 == 0 or step == total:
                r.metric({"step": step, "total": total, "epoch": round(step / steps_per, 3), "loss": round(loss.item(), 4),
                          "learning_rate": lr})
            r.set(step=step, total=total, epoch=round(step / steps_per, 3), loss=round(loss.item(), 4),
                  eta_seconds=round(eta), message=f"pass {epoch} of {epochs}")
            if r.stopping():
                break
        if r.stopping():
            print("stopping when asked; keeping the best pass so far", flush=True)
            break
        # every pass is heard, not trusted
        ck = r.work / f"pass-{epoch}"
        r.set(message=f"pass {epoch} done: saving it and hearing it read the exam")
        if acc.is_main_process:
            save_checkpoint(base, ck, acc.unwrap_model(model), p["speaker"], spk_emb)
        res = exam(r, str(ck), prep["exam"], f"after pass {epoch}", f"pass-{epoch}", ears)
        res["epoch"], res["dir"] = epoch, str(ck)
        results.append(res)
        r.metric({"step": step, "exam_wer": res["exam_wer"], "exam_ran_on": res["exam_ran_on"], "pass": epoch})
        print(f"pass {epoch}: {res['exam_wer']:.3f} of the words wrong, {res['exam_ran_on']} ran on", flush=True)
        key = (res["exam_wer"], res["exam_ran_on"], -epoch)
        if best is None or key < (best["exam_wer"], best["exam_ran_on"], -best["epoch"]):
            if best is not None and best.get("dir") and Path(best["dir"]).exists():
                shutil.rmtree(best["dir"], ignore_errors=True)          # 4 GB each: keep only the best
            best, worse = res, 0
        else:
            shutil.rmtree(ck, ignore_errors=True)
            worse = worse + 1 if res["exam_wer"] > best["exam_wer"] + thr or res["exam_ran_on"] > best["exam_ran_on"] else 0
            if worse >= 2:
                msg = (f"stopped after pass {epoch}: the exam got worse twice running (best was pass {best['epoch']}); "
                       f"it is probably learning too hard")
                print(msg, flush=True)
                r.set(warning=msg)
                break
        model.train()
    r.best = best
    return results


def _fake_passes(r: Run, prep, epochs, steps_per, total) -> list[dict[str, Any]]:
    out, step = [], 0
    for epoch in range(1, epochs + 1):
        for _ in range(steps_per):
            step += 1
            r.set(step=step, total=total, epoch=round(step / steps_per, 3), loss=round(5.0 / (1 + step / 3), 4))
            r.metric({"step": step, "total": total, "loss": round(5.0 / (1 + step / 3), 4)})
            if r.stopping():
                return out
        res = exam(r, "", prep["exam"], f"after pass {epoch}", f"pass-{epoch}", None)
        res["epoch"], res["dir"] = epoch, ""
        out.append(res)
        r.metric({"step": step, "exam_wer": res["exam_wer"], "exam_ran_on": res["exam_ran_on"], "pass": epoch})
    r.best = out[-1] if out else None
    return out


# ── export ──────────────────────────────────────────────────────────────────
def export(r: Run, results: list[dict[str, Any]], base: str) -> list[str]:
    best = getattr(r, "best", None)
    before = results[0] if results else None
    card = {"kind": "seren-lyceum-voice", "speaker": r.params["speaker"], "base_model": r.spec["base_model"],
            "passes": [{k: v for k, v in x.items() if k != "dir"} for x in results],
            "before_training": before and {k: before[k] for k in ("exam_wer", "exam_ran_on", "speed")}}
    made = []
    if best:
        card["best_pass"] = best["epoch"]
        card["exam_wer"], card["exam_ran_on"] = best["exam_wer"], best["exam_ran_on"]
        if before and best["exam_wer"] > before["exam_wer"]:
            card["note"] = ("training did not beat cloning on the exam: the untrained model reading from the reference "
                            "got more words right. Listen to both before you pick.")
            r.set(warning=card["note"])
        dest = r.out / "voice-model"
        if best.get("dir") and Path(best["dir"]).is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(best["dir"], dest)
            made.append("voice-model")
    shutil.copyfile(r.work / "ref.wav", r.out / "reference.wav")
    (r.out / "reference.txt").write_text((r.work / "ref.txt").read_text(encoding="utf-8"), encoding="utf-8")
    made += ["reference.wav", "voice-card.json", "HOW-TO-USE.txt"]
    (r.out / "voice-card.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    (r.out / "HOW-TO-USE.txt").write_text(f"""Your voice: the folder voice-model/ (a Qwen3-TTS custom_voice model).

    import torch, soundfile as sf
    from qwen_tts import Qwen3TTSModel
    tts = Qwen3TTSModel.from_pretrained("voice-model", device_map="cuda:0", dtype=torch.bfloat16)
    wavs, sr = tts.generate_custom_voice(text="Hello there.", speaker="{r.params['speaker']}")
    sf.write("hello.wav", wavs[0], sr)

No training needed for a quick voice: the base model ({r.spec['base_model']}) can clone it from
reference.wav and reference.txt with generate_voice_clone(text=..., ref_audio=..., ref_text=...).
The exam in voice-card.json says which read the held-back lines better.
""", encoding="utf-8")
    return made


def run_voice_job(d: Path) -> int:
    r = Run(d)
    r.set(state="running", started_at=time.time(), fake=r.fake, pid=os.getpid(), kind="voice")
    if r.fake:
        print("FAKE RUN (SEREN_LYCEUM_FAKE_TRAIN=1): the stages are walked, no voice is trained.", flush=True)
    try:
        r.stage("prepare", "reading the clips, holding a few back as the exam, making the reference")
        prep = prepare(r)
        r.stage("download", f"getting the base model ({r.spec.get('base_model')}) and its speech tokenizer")
        base, tok = download(r)
        ears = None if r.fake else Ears(str(r.params.get("whisper_model") or "turbo"))
        r.stage("train", "learning the voice")
        results = train(r, base, tok, prep, ears)
        if r.stopping() and not getattr(r, "best", None):
            r.say("STATUS", "stopped")
            r.finish("stopped", "stopped when asked, before any pass was done")
            return 0
        r.stage("evaluate", "picking the pass that read the exam best")
        best = getattr(r, "best", None)
        if best:
            print(f"best: pass {best['epoch']}, {best['exam_wer']:.3f} of the words wrong, {best['exam_ran_on']} ran on",
                  flush=True)
            r.set(eval_wer=best["exam_wer"], best_pass=best["epoch"])
        r.stage("export", "saving the voice")
        made = export(r, results, base)
        r.say("COMPLETE", "out/voice-model" if "voice-model" in made else "out/voice-card.json")
        r.finish("stopped" if r.stopping() else "done",
                 "stopped when asked; the best pass so far was kept" if r.stopping() else "done",
                 artifacts=made, stage_index=len(STAGES))
        return 0
    except Exception as e:  # noqa: BLE001 - every failure is said, in the status and the log
        traceback.print_exc()
        r.say("ERROR", f"{type(e).__name__}: {e}")
        r.finish("failed", f"{type(e).__name__}: {e}")
        return 1
