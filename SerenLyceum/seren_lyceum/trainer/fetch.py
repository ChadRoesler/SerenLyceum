"""
seren_lyceum.trainer.fetch
════════════════════════════════════════════════════════════════════════
Getting a model onto this box, as a job: how far along it is in words, and a
Stop button that works mid-file. Files that finished are kept for next time;
a half-done one starts over, and is cleaned up (Hugging Face's downloader
writes each try to its own part file and leaves it lying there when it is
stopped: 4 GB of them after one stopped run, 9 Dec 2026).

Only weights and words are taken (seren_lyceum.captioners ALLOW / IGNORE):
safetensors, JSON, tokenizer files. Nothing that runs.

The caption helper calls get_model too, so a model nobody fetched first is
fetched the same careful way.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from ..captioners import ALLOW, IGNORE
from .run import STAGES, Run

_FETCH = ("import sys, json; from huggingface_hub import snapshot_download; "
          "a = json.loads(sys.argv[1]); "
          "print('SNAPSHOT ' + snapshot_download(a['repo'], allow_patterns=a['allow'], ignore_patterns=a['ignore']))")


class Stopped(Exception):
    """The person pressed Stop during a download."""


ABANDONED = 3600.0      # a part file nobody has written to for this long is nobody's


def _parts(blobs: Path) -> set[Path]:
    return set(blobs.glob("*.incomplete")) if blobs.is_dir() else set()


def _sweep(parts: set[Path], older_than: float = 0.0) -> None:
    for p in parts:
        try:
            if time.time() - p.stat().st_mtime >= older_than:
                p.unlink()
        except OSError:
            pass


def _bytes_in(folder: Path, skip: frozenset | set = frozenset()) -> int:
    total = 0
    for p in folder.glob("*") if folder.is_dir() else []:
        try:
            total += 0 if p in skip else p.stat().st_size
        except OSError:      # a part file renamed under us
            pass
    return total


def get_model(r: Run, repo: str, total: int = 0) -> str:
    """The model's folder on this box, downloading what is missing."""
    import json
    if Path(repo).expanduser().is_dir():
        return str(Path(repo).expanduser())
    if r.fake:
        r.set(got_bytes=total, total_bytes=total)
        return repo
    from huggingface_hub import constants
    blobs = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "blobs"
    _sweep(_parts(blobs), ABANDONED)
    others = _parts(blobs)          # somebody else's, still being written: not ours to count or clean
    said = r.work / "fetch.txt"
    with said.open("w", encoding="utf-8") as fh:
        p = subprocess.Popen([sys.executable, "-c", _FETCH, json.dumps({"repo": repo, "allow": ALLOW, "ignore": IGNORE})],
                             stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    told = 0.0
    while p.poll() is None:
        if r.stopping():
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            _sweep(_parts(blobs) - others)
            raise Stopped()
        got = _bytes_in(blobs, others)
        if total:
            got = min(got, total)
        msg = f"downloading: {got / 1e9:.1f}" + (f" of {total / 1e9:.1f}" if total else "") + " GB"
        r.set(got_bytes=got, total_bytes=total, message=msg)
        if time.time() - told > 15:
            told = time.time()
            print(msg, flush=True)
        time.sleep(2)
    lines = said.read_text(encoding="utf-8", errors="replace").splitlines()
    path = next((ln[len("SNAPSHOT "):] for ln in reversed(lines) if ln.startswith("SNAPSHOT ")), "")
    if p.returncode != 0 or not path:
        print("\n".join(lines[-30:]), flush=True)
        last = next((ln.strip() for ln in reversed(lines) if ln.strip()), "it said nothing")
        raise RuntimeError(f"couldn't download {repo}: {last[:300]}")
    return path


def run_fetch_job(d: Path) -> int:
    r = Run(d)
    repo = str(r.spec.get("base_model") or "")
    r.set(state="running", started_at=time.time(), fake=r.fake, pid=os.getpid(), kind="fetch")
    try:
        r.stage("download", f"getting {repo}")
        path = get_model(r, repo, int(r.params.get("bytes") or 0))
        print(f"it's here: {path}", flush=True)
        r.say("COMPLETE", repo)
        r.finish("done", "it's on this box now", stage_index=len(STAGES), got_bytes=int(r.params.get("bytes") or 0))
        return 0
    except Stopped:
        r.say("STATUS", "stopped")
        r.finish("stopped", "stopped; the files that finished are kept for next time")
        return 0
    except Exception as e:  # noqa: BLE001 - every failure is said, in the status and the log
        traceback.print_exc()
        r.say("ERROR", f"{type(e).__name__}: {e}")
        r.finish("failed", f"{e}")
        return 1
