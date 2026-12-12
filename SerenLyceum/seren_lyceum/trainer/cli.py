"""
seren-lyceum-train - train one job, from its directory.

    seren-lyceum-train /path/to/job          run it: prepare, download, train,
                                             evaluate, export
    seren-lyceum-train --check               what this environment can do, as
                                             one line of JSON (the service's
                                             "is this box ready" question)

The job directory is the whole interface (see seren_lyceum.jobs): read
job.yaml and data/, write status.json, metrics.jsonl, out/, and print the
[SEREN:...] protocol lines to stdout, which the service sends to train.log.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _module_version(mod: str) -> Any:
    """The module's version, "present" when it has none to give, None when
    it is absent - or present and broken, which means the same here."""
    try:
        m = __import__(mod)
    except Exception:  # noqa: BLE001
        return None
    return str(getattr(m, "__version__", "") or "present")


def check(modules: list[str] | None = None) -> dict[str, Any]:
    """What this environment has, without raising: torch and the GPU, the
    training libraries, and the modules the extras need (seren_lyceum.extras:
    the service names them). ok means a job can run here."""
    rep: dict[str, Any] = {"python": sys.version.split()[0], "missing": []}
    import os
    if modules is None:
        from ..extras import BUILTIN
        modules = sorted({e.needs for e in BUILTIN if e.needs})
    if os.environ.get("SEREN_LYCEUM_FAKE_TRAIN") == "1":
        # SEREN_LYCEUM_FAKE_EXTRAS names modules a fake box pretends to have
        have = set(filter(None, os.environ.get("SEREN_LYCEUM_FAKE_EXTRAS", "").split(",")))
        return {**rep, "ok": True, "fake": True, "gpu": "a pretend GPU (SEREN_LYCEUM_FAKE_TRAIN=1)",
                "gpu_memory_gb": 0, "extras": {m: {"version": "fake" if m in have else None} for m in modules}}
    try:
        import torch
        rep["torch"] = torch.__version__
        rep["cuda"] = bool(torch.cuda.is_available())
        if rep["cuda"]:
            props = torch.cuda.get_device_properties(0)
            rep["gpu"] = props.name
            rep["gpu_memory_gb"] = round(props.total_memory / 2**30)
            rep["bf16"] = bool(torch.cuda.is_bf16_supported())
    except Exception as e:  # noqa: BLE001
        rep["missing"].append(f"torch ({type(e).__name__})")
    for mod in ("transformers", "peft", "trl", "datasets", "accelerate"):
        try:
            rep[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            rep["missing"].append(mod)
    # What the box has that a training may choose to use, or not: none of
    # these is required. Each can be present and still unwanted - a
    # flash_attn wheel built for another torch crashes at the first step,
    # and MsMoEMaker learned bitsandbytes the hard way.
    rep["extras"] = {m: {"version": _module_version(m)} for m in modules}
    rep["ok"] = not rep["missing"]
    if not rep["ok"]:
        rep["why"] = "missing in the training environment: " + ", ".join(rep["missing"])
    return rep


def check_voice() -> dict[str, Any]:
    """What the voice training environment has: torch and the GPU, qwen-tts
    (the model and its own fine-tuning pieces), whisper (to hear what it says),
    and the audio libraries. ok means a voice job can run here."""
    import os
    rep: dict[str, Any] = {"python": sys.version.split()[0], "missing": []}
    if os.environ.get("SEREN_LYCEUM_FAKE_TRAIN") == "1":
        return {**rep, "ok": True, "fake": True, "gpu": "a pretend GPU (SEREN_LYCEUM_FAKE_TRAIN=1)",
                "qwen_tts": "fake", "whisper": "fake"}
    try:
        import torch
        rep["torch"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            rep["gpu"], rep["gpu_memory_gb"] = props.name, round(props.total_memory / 2**30)
    except Exception as e:  # noqa: BLE001
        rep["missing"].append(f"torch ({type(e).__name__})")
    for mod, label in (("qwen_tts", "qwen_tts"), ("whisper", "whisper"), ("accelerate", "accelerate"),
                       ("soundfile", "soundfile"), ("librosa", "librosa")):
        v = _module_version(mod)
        if v is None:
            rep["missing"].append({"qwen_tts": "qwen-tts", "whisper": "openai-whisper"}.get(mod, mod))
        rep[label] = v
    rep["ok"] = not rep["missing"]
    if not rep["ok"]:
        rep["why"] = "missing in the voice training environment: " + ", ".join(rep["missing"])
    return rep


def check_image() -> dict[str, Any]:
    """What the picture training environment has: torch and the GPU,
    ai-toolkit's checkout (SEREN_LYCEUM_AI_TOOLKIT, where run.py is) and what
    it imports, and whether the caption helper can see (transformers with
    AutoModelForImageTextToText, Pillow; PyAV for clips)."""
    import os
    rep: dict[str, Any] = {"python": sys.version.split()[0], "missing": []}
    if os.environ.get("SEREN_LYCEUM_FAKE_TRAIN") == "1":
        return {**rep, "ok": True, "fake": True, "gpu": "a pretend GPU (SEREN_LYCEUM_FAKE_TRAIN=1)",
                "ai_toolkit": "fake", "captions": True,
                "vision_types": ["llava", "qwen3_vl", "gemma3", "florence2", "smolvlm"]}
    try:
        import torch
        rep["torch"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            rep["gpu"], rep["gpu_memory_gb"] = props.name, round(props.total_memory / 2**30)
    except Exception as e:  # noqa: BLE001
        rep["missing"].append(f"torch ({type(e).__name__})")
    aitk = Path(os.environ.get("SEREN_LYCEUM_AI_TOOLKIT") or "")
    if (aitk / "run.py").is_file():
        rep["ai_toolkit"] = str(aitk)
        try:
            import subprocess
            rep["ai_toolkit_commit"] = subprocess.run(["git", "-C", str(aitk), "log", "-1", "--format=%h %cs"],
                                                      capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    else:
        rep["missing"].append(f"ai-toolkit (no run.py at {aitk or 'local.ai_toolkit, which is empty'})")
    for mod in ("diffusers", "transformers", "safetensors", "yaml"):
        v = _module_version(mod)
        if v is None:
            rep["missing"].append({"yaml": "pyyaml"}.get(mod, mod))
        rep[mod] = v
    try:
        from transformers import AutoModelForImageTextToText  # noqa: F401
        import PIL  # noqa: F401
        rep["captions"] = True
        # the families of seeing models this transformers can load: what an
        # added captioner is checked against before it is downloaded
        from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
        rep["vision_types"] = sorted(MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES)
    except Exception as e:  # noqa: BLE001
        rep["captions"], rep["captions_why"] = False, f"{type(e).__name__}: {e}"[:200]
    rep["video_frames"] = _module_version("av") is not None
    rep["ok"] = not rep["missing"]
    if not rep["ok"]:
        rep["why"] = "missing in the picture training environment: " + ", ".join(rep["missing"])
    return rep


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="seren-lyceum-train",
                                description="Train one SerenLyceum job from its directory.")
    p.add_argument("job_dir", nargs="?", help="the job's directory (job.yaml, data/)")
    p.add_argument("--check", action="store_true", help="report what this environment can do, as JSON")
    p.add_argument("--modules", default=None, help="with --check: the modules to look for, comma-separated")
    p.add_argument("--voice", action="store_true", help="with --check: the voice training environment")
    p.add_argument("--image", action="store_true", help="with --check: the picture training environment")
    a = p.parse_args(argv)
    if a.check and a.voice:
        print(json.dumps(check_voice()))
        sys.exit(0)
    if a.check and a.image:
        print(json.dumps(check_image()))
        sys.exit(0)
    if a.check:
        print(json.dumps(check([m for m in a.modules.split(",") if m] if a.modules is not None else None)))
        sys.exit(0)
    if not a.job_dir:
        p.error("give a job directory, or --check")
    import yaml
    spec = yaml.safe_load((Path(a.job_dir) / "job.yaml").read_text(encoding="utf-8")) or {}
    if spec.get("kind") == "voice":
        from .voice_qwen import run_voice_job
        sys.exit(run_voice_job(Path(a.job_dir)))
    if spec.get("kind") == "image":
        from .image_aitk import run_image_job
        sys.exit(run_image_job(Path(a.job_dir)))
    if spec.get("kind") == "caption":
        from .caption import run_caption_job
        sys.exit(run_caption_job(Path(a.job_dir)))
    if spec.get("kind") == "fetch":
        from .fetch import run_fetch_job
        sys.exit(run_fetch_job(Path(a.job_dir)))
    from .run import run_job
    sys.exit(run_job(Path(a.job_dir)))


if __name__ == "__main__":
    main()
