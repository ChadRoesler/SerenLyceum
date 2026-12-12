"""
seren_lyceum.captioners
════════════════════════════════════════════════════════════════════════
The vision models the caption helper can look with: two that ship, the
config's own (`captioners:`), and the ones a person adds from the page (Chad,
10 Dec 2026: "if someone wants to expand it they can with other models").
Added ones are kept in the state folder, so no restart and no YAML.

A model is checked BEFORE it is downloaded, because "image-text-to-text" on
Hugging Face covers a lot that cannot do this job, and finding out 17 GB
later is no way to find out. It must:

    load       a family this box's transformers knows, as safetensors
    be safe    no code of its own: a model that ships Python wants to run it
               here (trust_remote_code), and a pasted name is no reason to
    listen     have a chat template. The helper works by instruction ("leave
               out the face"); Florence-2 and the taggers can see but cannot
               be told anything, so every caption would ignore the LoRA's kind
    be yours   a gated model's licence accepted by this box's login

The download itself is a job (seren_lyceum.trainer.fetch): a log, a Stop
button, safe across a restart, and it does not wait behind a training.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

from . import hf
from .image import CAPTIONERS
from .jobs import _read_json, _write_json

HUB = "https://huggingface.co"
REPO = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")
# what a download takes (trainer.fetch uses these): weights and words, from the
# top of the repo, and nothing that could run
ALLOW = ["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"]
IGNORE = ["*/*", "consolidated*"]


class CaptionerError(ValueError):
    pass


def clean_id(text: str) -> str:
    """What a person pastes, as a name: a page's address works too."""
    t = (text or "").strip().strip("\"'")
    m = re.match(r"^(?:https?://)?(?:www\.)?huggingface\.co/([^/\s?#]+/[^/\s?#]+)", t)
    return m.group(1) if m else t


def is_folder(model_id: str) -> bool:
    return model_id.startswith(("/", "~")) or bool(re.match(r"^[A-Za-z]:[\\/]", model_id))


# ── asking Hugging Face ──────────────────────────────────────────────────────
class _StayHome(urllib.request.HTTPRedirectHandler):
    """Follow redirects (renames, the resolve cache) only on huggingface.co:
    urllib would carry the login's header anywhere it was sent."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlparse(newurl).hostname != "huggingface.co":
            raise CaptionerError("Hugging Face sent the question somewhere else; not following it there")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _ask(path: str, token: str = "") -> tuple[int, bytes]:
    req = urllib.request.Request(HUB + path, headers={"User-Agent": "seren-lyceum",
                                                      **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.build_opener(_StayHome).open(req, timeout=20) as r:
            return r.status, r.read(30_000_000)
    except urllib.error.HTTPError as e:
        return e.code, b""
    except (urllib.error.URLError, OSError) as e:
        raise CaptionerError(f"couldn't reach Hugging Face to ask about it ({type(e).__name__})")


def _ask_json(path: str, token: str = "") -> tuple[int, dict[str, Any]]:
    code, raw = _ask(path, token)
    try:
        d = json.loads(raw) if code == 200 else {}
    except ValueError:
        d = {}
    return code, d if isinstance(d, dict) else {}


# ── is it any good for this ──────────────────────────────────────────────────
def _verdict(model_type: str, auto_map: Any, has_template: bool, weights: bool, others: list[str],
             vision_types: Optional[list[str]]) -> str:
    """Why a model can't be the caption helper's eyes; "" when it can."""
    if not weights and any(f.endswith(".gguf") for f in others):
        return "it's GGUF files, which are for llama.cpp; look for the original model they were made from"
    if not model_type:
        return ("it isn't a model that can be talked to (a tagger or a plain image classifier, by the look of it); "
                "the helper needs one that takes instructions")
    if auto_map and model_type not in (vision_types or []):
        return "it runs its own downloaded code to work, and the Lyceum doesn't run strangers' code"
    if vision_types and model_type not in vision_types:
        return (f"this box's picture environment can't load its kind ({model_type}) as a model that sees: it is "
                f"either text-only or newer than the transformers installed there")
    if not has_template:
        return ("it can see, but it can't be told anything (no chat template), so it would ignore what a "
                "character's or a style's captions must leave out")
    if not weights:
        return "it has no safetensors weights, and the older kind can hide code in them"
    return ""


def check(model_id: str, hf_home: str = "", vision_types: Optional[list[str]] = None,
          gpu_gb: Optional[float] = None) -> dict[str, Any]:
    """Can this model be the caption helper's eyes? Nothing is downloaded.
    {"id", "ok", "why", "gb", "warnings"}; raises CaptionerError only when the
    question itself could not be asked."""
    mid = clean_id(model_id)
    if not mid:
        raise CaptionerError("give it a model: owner/name from Hugging Face, or a folder on this box")
    if is_folder(mid):
        return _check_folder(mid, vision_types, gpu_gb)
    if not REPO.match(mid):
        raise CaptionerError(f"{mid!r} isn't a Hugging Face name; they look like owner/model-name")
    token = hf.token(hf_home)
    code, info = _ask_json(f"/api/models/{mid}?blobs=true", token)
    if code in (401, 403, 404):
        return _report(mid, why="Hugging Face has no model by that name (or it's private to somebody else)")
    if code != 200:
        raise CaptionerError(f"Hugging Face answered {code} about it; try again in a minute")
    mid = str(info.get("id") or mid)         # a renamed model says its new name
    files = {str(s.get("rfilename")): int(s.get("size") or 0) for s in info.get("siblings") or []}
    top = {f: n for f, n in files.items() if "/" not in f and not f.startswith("consolidated")}
    size = sum(n for f, n in top.items() if f.endswith(".safetensors"))
    gated = bool(info.get("gated"))
    code, conf = _ask_json(f"/{mid}/resolve/main/config.json", token)
    if code in (401, 403):
        who = ("this box's Hugging Face login hasn't accepted" if token
               else "this box has no Hugging Face login (Config tab), and somebody has to accept")
        return _report(mid, size, why=f"it's gated: {who} its licence. Do that at huggingface.co/{mid}, then try again",
                       gated=True)
    template = any(f.startswith("chat_template") for f in top)
    for f in ("tokenizer_config.json", "processor_config.json"):
        if not template and f in top:
            template = bool(_ask_json(f"/{mid}/resolve/main/{f}", token)[1].get("chat_template"))
    why = _verdict(str(conf.get("model_type") or ""), conf.get("auto_map"), template,
                   any(f.endswith(".safetensors") for f in top), list(files), vision_types)
    if not why and not vision_types and info.get("pipeline_tag") not in ("image-text-to-text", "any-to-any"):
        why = f"Hugging Face says it does {info.get('pipeline_tag') or 'something else'}, not looking at pictures"
    return _report(mid, size, why, gated, gpu_gb)


def _check_folder(mid: str, vision_types: Optional[list[str]], gpu_gb: Optional[float]) -> dict[str, Any]:
    d = Path(mid).expanduser()
    if not (d / "config.json").is_file():
        return _report(mid, why=f"no model in {d} on this box (a model's folder has a config.json in it)")
    conf = _read_json(d / "config.json") or {}
    names = [p.name for p in d.iterdir() if p.is_file()]
    template = any(n.startswith("chat_template") for n in names) or any(
        (_read_json(d / f) or {}).get("chat_template") for f in ("tokenizer_config.json", "processor_config.json"))
    size = sum(p.stat().st_size for p in d.glob("*.safetensors"))
    why = _verdict(str(conf.get("model_type") or ""), conf.get("auto_map"), template, size > 0, names, vision_types)
    return _report(str(d), size, why, False, gpu_gb)


def _report(mid: str, size: int = 0, why: str = "", gated: bool = False,
            gpu_gb: Optional[float] = None) -> dict[str, Any]:
    gb = round(size / 1e9, 1)
    warn = []
    if gpu_gb and gb > gpu_gb * 0.9:
        warn.append(f"it's {gb:g} GB and this box's GPU has {gpu_gb:g}; it may not fit")
    return {"id": mid, "ok": not why, "why": why, "bytes": size, "gb": gb, "gated": gated, "warnings": warn}


# ── is it here ───────────────────────────────────────────────────────────────
def on_box(model_id: str, hf_home: str = "") -> bool:
    """Whether the whole model is on this box's disk (every shard its index
    names), so a half-finished download doesn't count."""
    if is_folder(model_id):
        return (Path(model_id).expanduser() / "config.json").is_file()
    snaps = hf.hf_home(hf_home) / "hub" / ("models--" + model_id.replace("/", "--")) / "snapshots"
    for d in snaps.iterdir() if snaps.is_dir() else []:
        if not (d / "config.json").exists():
            continue
        index = _read_json(d / "model.safetensors.index.json")
        want = set((index or {}).get("weight_map", {}).values()) if index else set()
        if want and all((d / f).exists() for f in want):
            return True
        if not index and any(p.exists() for p in d.glob("*.safetensors")):
            return True
    return False


class Registry:
    """The built-ins, the config's, and the ones added on the page."""

    def __init__(self, custom: list[dict[str, Any]], state_dir: Path, hf_home: str = ""):
        self.state, self.hf_home = Path(state_dir) / "captioners.json", hf_home
        self.fixed: dict[str, dict[str, Any]] = {c["id"]: {**c, "from": "built in"} for c in CAPTIONERS}
        self.problems: list[str] = []
        for c in custom or []:
            if isinstance(c, dict) and str(c.get("id") or "").strip():
                cid = str(c["id"]).strip()
                self.fixed[cid] = {"name": cid.split("/")[-1], "say": "", **c, "id": cid, "from": "config"}
            else:
                self.problems.append(f"a captioner needs an id: {c!r}")

    def added(self) -> list[dict[str, Any]]:
        rows = (_read_json(self.state) or {}).get("added")
        return [r for r in rows if isinstance(r, dict) and r.get("id")] if isinstance(rows, list) else []

    def all(self) -> list[dict[str, Any]]:
        return list(self.fixed.values()) + [{**r, "from": "yours"} for r in self.added() if r["id"] not in self.fixed]

    def get(self, model_id: str) -> Optional[dict[str, Any]]:
        return next((c for c in self.all() if c["id"] == model_id), None)

    def describe(self) -> list[dict[str, Any]]:
        return [{**c, "on_box": on_box(c["id"], self.hf_home)} for c in self.all()]

    def add(self, report: dict[str, Any], name: str = "", say: str = "") -> dict[str, Any]:
        mid = report["id"]
        if self.get(mid):
            raise CaptionerError(f"{mid} is already on the list")
        row = {"id": mid, "name": (name.strip() or Path(mid).name)[:60], "say": say.strip()[:200], "gb": report["gb"]}
        _write_json(self.state, {"added": self.added() + [row]})
        return {**row, "from": "yours"}

    def remove(self, model_id: str) -> None:
        """Off the list. The files stay: the Hugging Face cache is shared with
        everything else on the box, and deleting another tool's model is not
        the Lyceum's to do."""
        if model_id in self.fixed:
            raise CaptionerError("that one is built in or in the config; only ones added here can be taken off here")
        if not self.get(model_id):
            raise KeyError(model_id)
        _write_json(self.state, {"added": [r for r in self.added() if r["id"] != model_id]})
