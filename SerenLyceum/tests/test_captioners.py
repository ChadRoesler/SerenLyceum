"""The caption helper's models (10 Dec 2026): adding one from Hugging Face or
a folder, what is turned away and why before a byte is downloaded, and the
download as a job that does not wait behind a training."""
from __future__ import annotations

import json
import sys

import pytest

from seren_lyceum import captioners, image
from seren_lyceum.config import LocalConfig, LyceumConfig, StorageConfig
from seren_lyceum.jobs import JobSpec
from seren_lyceum.trainer.caption import Eyes

from conftest import wait_for

SEES = ["llava", "qwen3_vl", "gemma3", "florence2", "smolvlm"]


def hub(models):
    """A pretend Hugging Face: {id: {files, config, template, gated, locked}}."""
    def ask(path, token=""):
        if path.startswith("/api/models/"):
            m = models.get(path[len("/api/models/"):].split("?")[0])
            if m is None:
                return 401, b""
            files = m.get("files", {"model.safetensors": 4_000_000_000, "config.json": 1, "tokenizer_config.json": 1})
            return 200, json.dumps({"id": m.get("id", path.split("/models/")[1].split("?")[0]), "gated": m.get("gated", False),
                                    "pipeline_tag": m.get("tag", "image-text-to-text"),
                                    "siblings": [{"rfilename": f, "size": n} for f, n in files.items()]}).encode()
        mid, f = path[1:].split("/resolve/main/")
        m = models[mid]
        if m.get("locked"):
            return 401, b""
        if f == "config.json":
            return 200, json.dumps(m.get("config", {"model_type": "llava"})).encode()
        return 200, json.dumps({"chat_template": "x"} if m.get("template", True) else {}).encode()
    return ask


WORLD = {"good/eyes": {}, "ms/florence": {"config": {"model_type": "florence2"}, "template": False},
         "odd/moon": {"config": {"model_type": "moondream1", "auto_map": {"AutoModel": "x.py"}}},
         "just/text": {"config": {"model_type": "qwen3"}, "tag": "text-generation"},
         "a/tagger": {"config": {}}, "some/gguf": {"files": {"m.Q4.gguf": 9}},
         "old/bin": {"files": {"pytorch_model.bin": 9, "tokenizer_config.json": 1}},
         "gated/one": {"gated": "manual", "locked": True}}


@pytest.fixture
def hf_world(monkeypatch):
    monkeypatch.setattr(captioners, "_ask", hub(WORLD))


@pytest.fixture
def cclient(tmp_path, fake_train, hf_world):
    from fastapi.testclient import TestClient
    from seren_lyceum.app import create_app
    cfg = LyceumConfig(storage=StorageConfig(state_dir=str(tmp_path / "lyceum")),
                       local=LocalConfig(python=sys.executable, image_python=sys.executable, hf_home=str(tmp_path / "hf")),
                       captioners=[{"id": "house/eyes", "name": "House eyes"}], refresh_seconds=0.2)
    with TestClient(create_app(cfg)) as c:
        yield c


def test_a_pasted_address_is_a_name():
    assert captioners.clean_id(" https://huggingface.co/good/eyes/tree/main?x=1 ") == "good/eyes"
    assert captioners.clean_id("good/eyes") == "good/eyes"


@pytest.mark.parametrize("model,why", [("ms/florence", "told"), ("odd/moon", "code"), ("just/text", "can't load"),
                                       ("a/tagger", "instructions"), ("some/gguf", "GGUF"), ("old/bin", "safetensors"),
                                       ("gated/one", "gated"), ("no/body", "no model by that name")])
def test_what_cannot_do_the_job_is_turned_away_with_why(hf_world, model, why, tmp_path):
    r = captioners.check(model, str(tmp_path), SEES)
    assert not r["ok"] and why in r["why"], r


def test_a_good_one_passes_and_a_name_that_is_no_name_is_said(hf_world, tmp_path):
    r = captioners.check("good/eyes", str(tmp_path), SEES, gpu_gb=4)
    assert r["ok"] and r["gb"] == 4.0 and "may not fit" in r["warnings"][0]
    with pytest.raises(captioners.CaptionerError):
        captioners.check("../../etc/passwd", str(tmp_path), SEES)


def test_the_login_is_only_ever_shown_to_hugging_face():
    import urllib.request
    h = captioners._StayHome()
    req = urllib.request.Request("https://huggingface.co/x", headers={"Authorization": "Bearer secret"})
    with pytest.raises(captioners.CaptionerError):
        h.redirect_request(req, None, 302, "", {}, "https://elsewhere.example/x")
    assert h.redirect_request(req, None, 302, "", {}, "https://huggingface.co/y") is not None


def test_half_a_download_is_not_here(tmp_path):
    d = tmp_path / "hub" / "models--good--eyes" / "snapshots" / "abc"
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    assert not captioners.on_box("good/eyes", str(tmp_path))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "1.safetensors", "b": "2.safetensors"}}))
    (d / "1.safetensors").write_bytes(b"x")
    assert not captioners.on_box("good/eyes", str(tmp_path))
    (d / "2.safetensors").write_bytes(b"x")
    assert captioners.on_box("good/eyes", str(tmp_path))


def test_one_is_added_downloaded_used_and_taken_off(cclient, tmp_path):
    listed = lambda: {c["id"]: c for c in cclient.get("/api/overview").json()["image"]["captioners"]}
    assert listed()["house/eyes"]["from"] == "config" and "good/eyes" not in listed()
    r = cclient.post("/api/captioners", json={"id": "https://huggingface.co/good/eyes"})
    assert r.status_code == 200 and r.json()["job"], r.text
    jid = r.json()["job"]
    j = wait_for(lambda: (x := cclient.get(f"/api/jobs/{jid}").json())["status"].get("state") in ("done", "failed") and x)
    assert j["status"]["state"] == "done" and j["spec"]["kind"] == "fetch", j["log"]
    assert listed()["good/eyes"]["from"] == "yours"
    assert cclient.post("/api/captioners", json={"id": "good/eyes"}).status_code == 400          # twice
    assert cclient.post("/api/captioners", json={"id": "ms/florence"}).status_code == 400        # can't listen
    assert cclient.delete(f"/api/captioners/{image.CAPTIONERS[0]['id']}").status_code == 400     # built in
    assert cclient.delete("/api/captioners/good/eyes").status_code == 200
    assert "good/eyes" not in listed()


def test_a_folder_on_this_box_works_and_needs_no_download(cclient, tmp_path):
    d = tmp_path / "my-eyes"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "llava"}))
    (d / "chat_template.jinja").write_text("x")
    (d / "model.safetensors").write_bytes(b"x")
    r = cclient.post("/api/captioners", json={"id": str(d)})
    if not captioners.is_folder(str(d)):
        pytest.skip("not an absolute path here")
    assert r.status_code == 200 and r.json()["job"] is None, r.text


def test_a_run_wants_a_model_that_was_checked(cclient, tmp_path):
    from test_image import folder
    ds = cclient.post("/api/datasets/images", data={"name": "me", "path": str(folder(tmp_path))}).json()["dataset"]
    r = cclient.post("/api/jobs", json={"dataset": ds["id"], "kind": "caption", "base_model": "stranger/model"})
    assert r.status_code == 400 and "list" in r.json()["detail"]


def test_a_download_does_not_wait_behind_a_training(quiet_client):
    from seren_lyceum.runner import Runner

    class Place:
        kind, local, started = "local", LocalConfig(max_parallel=1), []
        def start(self, d, spec): self.started.append(spec.kind); return {}
        def poll(self, d, info): return "running"
    jobs, be = quiet_client.app.state.jobs, Place()
    busy = jobs.create(JobSpec(name="t", base_model="x", dataset=""), None)
    jobs.set_status(busy, state="running")
    jobs.create(JobSpec(name="wait", base_model="x", dataset=""), None)
    jobs.create(JobSpec(name="get", base_model="x", dataset="", kind="fetch"), None)
    Runner(jobs, {"local": be}).tick()
    assert be.started == ["fetch"]


class Proc:
    """A pretend processor. parts / plain say what each shape gives back:
    "ok", "blind" (pixels, but no place for them in the text) or "boom"."""
    image_token_id = 99

    def __init__(self, parts, plain):
        self.parts, self.plain, self.seen = parts, plain, []

    class tokenizer:
        def __new__(cls, text): return {"input_ids": text.split()}

    def _give(self, how):
        if how == "boom":
            raise TypeError("no")
        return {"input_ids": [[1, 99, 2] if how == "ok" else [1, 2]], "pixel_values": [0]}

    def apply_chat_template(self, msgs, tokenize=False, **kw):
        self.seen.append(msgs)
        return self._give(self.parts) if tokenize else "text"

    def __call__(self, text, images, **kw):
        return self._give(self.plain)


def eyes(parts, plain):
    e = Eyes.__new__(Eyes)
    e.proc = Proc(parts, plain)
    return e


@pytest.mark.parametrize("parts,plain,shape", [("ok", "ok", "parts"), ("boom", "ok", "plain"), ("blind", "ok", "plain")])
def test_the_shape_that_carries_the_picture_is_found_and_kept(parts, plain, shape):
    e = eyes(parts, plain)
    e._ask("img", "say what you see")
    assert e.shape == shape


def test_a_model_is_never_asked_about_a_picture_it_was_not_shown():
    """Pixels beside a question with no place for them is a blind model."""
    for parts, plain in (("blind", "blind"), ("boom", "blind"), ("blind", "boom")):
        with pytest.raises(RuntimeError, match="couldn't show this model a picture"):
            eyes(parts, plain)._ask("img", "say what you see")


def test_every_message_is_parts_when_asking_in_parts():
    e = eyes("ok", "ok")
    e._ask("img", "say")
    assert all(isinstance(m["content"], list) for m in e.proc.seen[0])


def test_abandoned_part_files_are_swept_and_live_ones_left(tmp_path):
    import os
    import time
    from seren_lyceum.trainer import fetch
    for n in ("done", "dead.incomplete", "live.incomplete"):
        (tmp_path / n).write_bytes(b"12345")
    os.utime(tmp_path / "dead.incomplete", (time.time() - 9000,) * 2)
    fetch._sweep(fetch._parts(tmp_path), fetch.ABANDONED)
    assert {p.name for p in tmp_path.iterdir()} == {"done", "live.incomplete"}
    assert fetch._bytes_in(tmp_path, fetch._parts(tmp_path)) == 5
