"""
seren_lyceum.backends.local
════════════════════════════════════════════════════════════════════════
Training on this box. The trainer is forked in the training environment
(local.python: a venv with seren-lyceum[train] and a torch built for this
GPU), detached so it outlives a service restart, its output written straight
into the run directory's train.log. The service never holds the only copy of
anything: after a restart it finds the run by its pid and its folder.

describe() asks the training environment what it has - torch, the GPU, its
memory - by running the trainer's own `--check`, once every ten minutes at
most, so the UI can say "the Spark: NVIDIA GB10, ready" or exactly what is
missing, before anyone presses Start.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import sys
import time
from pathlib import Path
from typing import Any, Optional

from . import pid_alive

CHECK_TTL = 600.0


class LocalBackend:
    name = "local"
    kind = "local"

    def __init__(self, cfg):
        self.cfg = cfg
        self.local = cfg.local
        self._check: Optional[dict[str, Any]] = None
        self._checked_at = 0.0
        self._vcheck: Optional[dict[str, Any]] = None
        self._vchecked_at = 0.0
        self._icheck: Optional[dict[str, Any]] = None
        self._ichecked_at = 0.0
        self._procs: dict[int, subprocess.Popen] = {}
        self.modules: list[str] = []      # what the extras need; the app sets it from the registry
        self._refreshing: set[str] = set()
        self._looking = {k: threading.Lock() for k in ("text", "voice", "image")}

    def warm(self) -> None:
        """Look at the box once as the service comes up, behind everything
        else (28 Dec 2026). A box never looked at is waited for, and after a
        restart that was the first page anybody opened: three cold checks in a
        row, over ten seconds on the Spark. Started here, they are usually done
        before the page asks; a page that asks while they run waits for the
        look already going and does not start its own."""
        for key, there, held, check in (("text", self.local.python, self._check, self.check),
                                        ("voice", self.local.voice_python, self._vcheck, self.check_voice),
                                        ("image", self.local.image_python, self._icheck, self.check_image)):
            if there and held is None:
                self._again(key, check)

    def _again(self, key: str, check) -> None:
        """Look at the box again in the background, once at a time (28 Dec
        2026). A check starts a Python that imports torch, and while the box
        is training that takes a long while: the page asked for its overview,
        the overview asked for a check whose ten minutes had run out, and a
        refresh in the middle of a training sat blank until three of them
        finished. What the box could do ten minutes ago is still the best
        answer there is, so that is what is served, and the new one replaces
        it when it arrives. Only a box never looked at, or a person pressing
        Check again, waits."""
        if key in self._refreshing:
            return
        self._refreshing.add(key)

        def run() -> None:
            try:
                check(True)
            finally:
                self._refreshing.discard(key)
        threading.Thread(target=run, name=f"lyceum-check-{key}", daemon=True).start()

    # -- what the UI says -----------------------------------------------------
    def check(self, fresh: bool = False) -> dict[str, Any]:
        """The training environment's own report (torch, CUDA, the GPU), or
        why there is none."""
        if not self.local.python:
            return {"ok": False, "why": "this box has no training environment set up (local.python is empty)"}
        if not fresh and self._check is not None:
            if time.time() - self._checked_at >= CHECK_TTL:
                self._again("text", self.check)
            return self._check
        with self._looking["text"]:
            if not fresh and self._check is not None:
                return self._check             # somebody looked while this one waited its turn
            try:
                env = {**os.environ, **({"HF_HOME": self.local.hf_home} if self.local.hf_home else {})}
                out = subprocess.run([self.local.python, "-m", "seren_lyceum.trainer.cli", "--check",
                                      "--modules", ",".join(self.modules)],
                                     capture_output=True, text=True, timeout=180, env=env)
                rep = json.loads((out.stdout or "").strip().splitlines()[-1]) if out.stdout.strip() else None
                if rep is None:
                    rep = {"ok": False, "why": (out.stderr or "the check printed nothing").strip()[-400:]}
            except FileNotFoundError:
                rep = {"ok": False, "why": f"the training environment is not there: {self.local.python}"}
            except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
                rep = {"ok": False, "why": f"the check did not answer: {type(e).__name__}"}
            self._check, self._checked_at = rep, time.time()
            return rep

    def check_voice(self, fresh: bool = False) -> dict[str, Any]:
        """The voice training environment's report (qwen-tts, whisper, the GPU)."""
        if not self.local.voice_python:
            return {"ok": False, "why": "this box has no voice training environment (local.voice_python is empty)"}
        if not fresh and self._vcheck is not None:
            if time.time() - self._vchecked_at >= CHECK_TTL:
                self._again("voice", self.check_voice)
            return self._vcheck
        with self._looking["voice"]:
            if not fresh and self._vcheck is not None:
                return self._vcheck
            try:
                out = subprocess.run([self.local.voice_python, "-m", "seren_lyceum.trainer.cli", "--check", "--voice"],
                                     capture_output=True, text=True, timeout=180)
                rep = json.loads((out.stdout or "").strip().splitlines()[-1]) if out.stdout.strip() else None
                if rep is None:
                    rep = {"ok": False, "why": (out.stderr or "the check printed nothing").strip()[-400:]}
            except FileNotFoundError:
                rep = {"ok": False, "why": f"the voice training environment is not there: {self.local.voice_python}"}
            except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
                rep = {"ok": False, "why": f"the voice check did not answer: {type(e).__name__}"}
            self._vcheck, self._vchecked_at = rep, time.time()
            return rep

    def check_image(self, fresh: bool = False) -> dict[str, Any]:
        """The picture training environment's report (ai-toolkit, the GPU,
        whether the caption helper can see)."""
        if not self.local.image_python:
            return {"ok": False, "why": "this box has no picture training environment (local.image_python is empty)"}
        if not fresh and getattr(self, "_icheck", None) is not None:
            if time.time() - self._ichecked_at >= CHECK_TTL:
                self._again("image", self.check_image)
            return self._icheck
        with self._looking["image"]:
            if not fresh and self._icheck is not None:
                return self._icheck
            try:
                out = subprocess.run([self.local.image_python, "-m", "seren_lyceum.trainer.cli", "--check", "--image"],
                                     capture_output=True, text=True, timeout=180, env=self._image_env())
                rep = json.loads((out.stdout or "").strip().splitlines()[-1]) if out.stdout.strip() else None
                if rep is None:
                    rep = {"ok": False, "why": (out.stderr or "the check printed nothing").strip()[-400:]}
            except FileNotFoundError:
                rep = {"ok": False, "why": f"the picture training environment is not there: {self.local.image_python}"}
            except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
                rep = {"ok": False, "why": f"the picture check did not answer: {type(e).__name__}"}
            self._icheck, self._ichecked_at = rep, time.time()
            return rep

    def _image_env(self) -> dict[str, str]:
        env = {**os.environ}
        if self.local.ai_toolkit:
            env["SEREN_LYCEUM_AI_TOOLKIT"] = self.local.ai_toolkit
        if self.local.hf_home:
            env["HF_HOME"] = self.local.hf_home
        return env

    def describe(self) -> dict[str, Any]:
        c = self.check()
        v = self.check_voice()
        im = self.check_image()
        label = self.local.label or "this box"
        gpu = c.get("gpu")
        if c.get("ok") and gpu:
            say = f"Train here, on {label}: {gpu}" + (f", {c['gpu_memory_gb']} GB" if c.get("gpu_memory_gb") else "") + \
                  ". Free, and your data never leaves the house."
        elif c.get("ok"):
            say = f"{label} has a training environment but no GPU it can use; training would be very slow."
        else:
            say = f"{label} cannot train yet: {c.get('why')}"
        return {"name": self.name, "kind": self.kind, "label": label, "ready": bool(c.get("ok") and gpu),
                "say": say, "check": c, "cost": "free", "parallel": self.local.max_parallel,
                "voice": {"ready": bool(v.get("ok") and v.get("gpu")), "check": v,
                          "say": (f"Voices train here too: qwen-tts {v.get('qwen_tts')}, whisper to check what it says."
                                  if v.get("ok") else f"No voice training here: {v.get('why')}")},
                "image": {"ready": bool(im.get("ok") and im.get("gpu")), "check": im,
                          "captions": bool(im.get("ok") and im.get("captions")),
                          "say": (f"Pictures train here too: image and video LoRAs through ai-toolkit"
                                  f"{' (' + im['ai_toolkit_commit'] + ')' if im.get('ai_toolkit_commit') else ''}"
                                  f"{', and the caption helper can see' if im.get('captions') else ''}."
                                  if im.get("ok") else f"No picture training here: {im.get('why')}")}}

    # -- running ---------------------------------------------------------------
    def start(self, job_dir: Path, spec: Any) -> dict[str, Any]:
        kind = getattr(spec, "kind", "model")
        if not self.local.python and kind not in ("image", "caption", "fetch"):
            raise RuntimeError("this box has no training environment (local.python)")
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        if self.local.ai_toolkit:
            env["SEREN_LYCEUM_AI_TOOLKIT"] = self.local.ai_toolkit
        if self.local.llama_cpp:
            env["SEREN_LYCEUM_LLAMA_CPP"] = self.local.llama_cpp
        if self.local.hf_home:
            env["HF_HOME"] = self.local.hf_home
        log = open(job_dir / "train.log", "ab")
        kw: dict[str, Any] = {"cwd": str(job_dir), "stdout": log, "stderr": subprocess.STDOUT,
                              "stdin": subprocess.DEVNULL, "env": env}
        if os.name == "nt":
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000008   # DETACHED_PROCESS
        else:
            kw["start_new_session"] = True
        python = self.local.python
        if kind == "voice":
            if not self.local.voice_python:
                raise RuntimeError("this box has no voice training environment (local.voice_python)")
            python = self.local.voice_python
        elif kind in ("image", "caption", "fetch"):
            if not self.local.image_python:
                raise RuntimeError("this box has no picture training environment (local.image_python)")
            python = self.local.image_python
        p = subprocess.Popen([python, "-m", "seren_lyceum.trainer.cli", str(job_dir)], **kw)
        log.close()
        self._procs[p.pid] = p
        return {"backend": self.name, "pid": p.pid, "started_at": time.time(), "host": _host()}

    def poll(self, job_dir: Path, info: dict[str, Any]) -> str:
        pid = info.get("pid")
        p = self._procs.get(pid) if pid else None
        if p is not None:
            if p.poll() is None:
                return "running"
            self._procs.pop(pid, None)
            return "exited"
        if info.get("host") and info["host"] != _host():
            return "lost"          # started from another box's service: not ours to judge
        return "running" if pid_alive(pid) else "exited"

    def stop(self, job_dir: Path, info: dict[str, Any], force: bool = False) -> None:
        (job_dir / "STOP").write_text(str(time.time()), encoding="utf-8")
        if not force:
            return
        pid = info.get("pid")
        if not pid or not pid_alive(pid):
            return
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            else:
                os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass


def _host() -> str:
    import socket
    return socket.gethostname()


def python_here() -> str:
    """The interpreter running this service - what a single-box install
    with [train] in the same venv points local.python at."""
    return sys.executable
