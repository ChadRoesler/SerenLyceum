"""
The box's check never holds a page (28 Dec 2026).

A check starts a Python that imports torch. While the box trains that is slow,
and the overview used to wait for it whenever its ten minutes had run out, so a
refresh in the middle of a training sat blank. Pinned:

- a box never looked at is looked at, and waited for
- inside the ten minutes nothing runs again
- past them, the answer in hand is served AT ONCE and a new look starts behind
  it, once however many pages ask, and replaces it when it arrives
- Check again (fresh) always waits for a new look
"""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

from seren_lyceum.backends import local as local_mod
from seren_lyceum.backends.local import LocalBackend


class Box:
    """A stand-in training environment: counts its checks, and can be slow."""
    def __init__(self):
        self.runs = 0
        self.gate = threading.Event()
        self.gate.set()

    def run(self, cmd, **kw):
        self.runs += 1
        n = self.runs
        self.gate.wait(5)
        return SimpleNamespace(stdout=json.dumps({"ok": True, "gpu": "a GPU", "gpu_memory_gb": 24, "look": n}) + "\n", stderr="")


def _backend(monkeypatch):
    box = Box()
    monkeypatch.setattr(local_mod.subprocess, "run", box.run)
    cfg = SimpleNamespace(local=SimpleNamespace(python="py", voice_python="", image_python="", hf_home="", label="the box",
                                               max_parallel=1, ai_toolkit=""))
    return LocalBackend(cfg), box


def _settle(be, timeout=5.0):
    end = time.time() + timeout
    while be._refreshing and time.time() < end:
        time.sleep(0.01)
    assert not be._refreshing, "the look behind did not finish"


def test_a_box_never_looked_at_is_waited_for_and_then_remembered(monkeypatch):
    be, box = _backend(monkeypatch)
    assert be.check()["look"] == 1
    assert be.check()["look"] == 1 and box.runs == 1, "inside its ten minutes nothing runs again"


def test_a_stale_answer_is_served_at_once_and_replaced_behind(monkeypatch):
    be, box = _backend(monkeypatch)
    be.check()
    be._checked_at -= local_mod.CHECK_TTL + 1              # its ten minutes have run out
    box.gate.clear()                                       # and the box is busy: a look takes a long while
    t0 = time.time()
    assert be.check()["look"] == 1, "what the box could do ten minutes ago, now"
    assert time.time() - t0 < 1.0, "the page is not held"
    assert be.check()["look"] == 1 and be.check()["look"] == 1
    box.gate.set()
    _settle(be)
    assert box.runs == 2, "one look behind, however many pages asked"
    assert be.check()["look"] == 2, "and its answer is the one served from then on"


def test_the_box_is_looked_at_as_the_service_comes_up_and_a_page_waits_for_that_look(monkeypatch):
    be, box = _backend(monkeypatch)
    box.gate.clear()                                       # a cold look takes a while
    be.warm()
    asked = []
    pages = [threading.Thread(target=lambda: asked.append(be.check()["look"])) for _ in range(3)]
    for p in pages:
        p.start()
    time.sleep(0.2)
    assert not asked, "a box never looked at is still waited for"
    box.gate.set()
    for p in pages:
        p.join(5)
    _settle(be)
    assert asked == [1, 1, 1] and box.runs == 1, "three pages and the warm-up: one look between them"
    be.warm()
    assert box.runs == 1, "a box already looked at is not looked at again for coming up"


def test_check_again_waits_for_a_new_look(monkeypatch):
    be, box = _backend(monkeypatch)
    be.check()
    assert be.check(True)["look"] == 2 and box.runs == 2


def test_a_look_behind_that_fails_leaves_the_box_usable(monkeypatch):
    be, box = _backend(monkeypatch)
    be.check()
    be._checked_at -= local_mod.CHECK_TTL + 1

    def broken(cmd, **kw):
        raise ValueError("the check printed rubbish")
    monkeypatch.setattr(local_mod.subprocess, "run", broken)
    be.check()                                             # served at once; the broken look runs behind it
    _settle(be)
    said = be.check()
    assert said["ok"] is False and "did not answer" in said["why"], "the new look's answer, as a check always reports it"
    assert not be._refreshing
