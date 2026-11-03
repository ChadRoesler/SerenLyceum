"""Voices (2 Nov 2026): clips in as a dataset (a folder on the box or a zip),
a voice run walked end to end in fake mode - the untrained exam first, then
every pass, each clip playable from the run's folder - and the refusals that
keep a voice run from repeating the first trainings' mistakes."""
from __future__ import annotations

import io
import json
import struct
import sys
import zipfile

import pytest

from seren_lyceum import voice
from seren_lyceum.config import LocalConfig, LyceumConfig, StorageConfig

from conftest import wait_for

BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def wav_bytes(seconds=3.0, rate=24000):
    n = int(seconds * rate)
    return (b"RIFF" + struct.pack("<I", 36 + n * 2) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", n * 2) + b"\x00\x00" * n)


def corpus(tmp_path, n=12):
    d = tmp_path / "corpus"
    (d / "audio").mkdir(parents=True)
    rows = []
    for i in range(n):
        (d / "audio" / f"c{i:02d}.wav").write_bytes(wav_bytes(3.0 if i % 2 else 4.5))
        rows.append({"audio": f"audio/c{i:02d}.wav", "text": f"Line number {i}, read plainly.", "passed": True})
    rows.append({"audio": "audio/missing.wav", "text": "not there"})
    rows.append({"audio": "audio/c00.wav", "text": "failed the check", "passed": False})
    (d / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return d


@pytest.fixture
def vclient(tmp_path, fake_train):
    from fastapi.testclient import TestClient
    from seren_lyceum.app import create_app
    cfg = LyceumConfig(storage=StorageConfig(state_dir=str(tmp_path / "lyceum")),
                       local=LocalConfig(python=sys.executable, voice_python=sys.executable, label="the test box"),
                       refresh_seconds=0.2)
    with TestClient(create_app(cfg)) as c:
        yield c


def test_a_voice_folder_is_read_and_its_bad_rows_said(tmp_path):
    rows, found = voice.read_folder(corpus(tmp_path))
    assert len(rows) == 12 and found["rows"] == 12
    assert found["unusable"] == 2 and {b["why"].split(":")[0] for b in found["unusable_shown"]} >= {"marked passed"}
    assert found["minutes"] == round((6 * 3.0 + 6 * 4.5) / 60, 1) and found["sample_rates"] == {"24000": 12}
    assert voice.wav_info(tmp_path / "corpus" / "audio" / "c01.wav")["seconds"] == pytest.approx(3.0)


def test_a_zip_of_pairs_becomes_a_voice_dataset(vclient):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(10):
            z.writestr(f"clips/{i}.wav", wav_bytes(2.5))
            z.writestr(f"clips/{i}.txt", f"pair {i}")
        z.writestr("clips/ref.wav", wav_bytes(5))
    r = vclient.post("/api/datasets/voice", data={"name": "pairs", "note": "test"},
                     files={"file": ("v.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 200, r.text
    d = r.json()["dataset"]
    assert d["use"] == "voice" and d["rows"] == 10 and d["has_ref"] and "pairs" in d["shape_say"]
    assert vclient.get(f"/api/datasets/{d['id']}/audio/00000-0.wav").status_code == 200
    assert vclient.get(f"/api/datasets/{d['id']}/audio/..%2Fdataset.json").status_code == 404


def test_a_zip_that_climbs_out_is_refused(vclient):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.wav", wav_bytes(1))
    r = vclient.post("/api/datasets/voice", data={"name": "evil", "note": "test"},
                     files={"file": ("v.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 400 and "climbs out" in r.text


def test_a_voice_trains_start_to_finish_and_every_pass_is_heard(vclient, tmp_path):
    d = vclient.post("/api/datasets/voice", data={"name": "wren-dia", "note": "test", "path": str(corpus(tmp_path))}).json()
    assert d["ok"], d
    o = vclient.get("/api/overview").json()
    local = next(b for b in o["backends"] if b["name"] == "local")
    assert local["voice"]["ready"] and o["voice"]["models"][0]["id"] == BASE
    r = vclient.post("/api/jobs", json={"base_model": BASE, "dataset": "wren-dia", "effort": "light",
                                        "advanced": {"speaker": "Wren Voice"}})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    j = vclient.get(f"/api/jobs/{jid}").json()
    assert j["spec"]["kind"] == "voice" and j["spec"]["params"]["learning_rate"] == 2e-6
    assert j["spec"]["params"]["epochs"] == 4 and j["spec"]["params"]["speaker"] == "wren_voice"
    done = wait_for(lambda: (s := vclient.get(f"/api/jobs/{jid}").json())["status"]["state"] in ("done", "failed") and s)
    assert done["status"]["state"] == "done", done["log"][-25:]
    st = done["status"]
    assert st["data_kind"] == "voice" and st["rows_eval"] == 2 and st["rows_train"] == 10
    labels = [s["label"] for s in done["samples"]]
    assert labels[0].startswith("before training") and labels[-1] == "after pass 4"
    assert len(done["samples"]) == 2 * 5, "two exam clips, read untrained and after each of four passes"
    s0 = done["samples"][0]
    assert s0["wer"] == 0 and not s0["ran_on"] and s0["real"].startswith("samples/real/")
    assert vclient.get(f"/api/jobs/{jid}/out/{s0['audio']}").status_code == 200
    assert vclient.get(f"/api/jobs/{jid}/out/{s0['real']}").status_code == 200
    card = json.loads(vclient.get(f"/api/jobs/{jid}/out/voice-card.json").text)
    assert card["speaker"] == "wren_voice" and card["best_pass"] == 4 and len(card["passes"]) == 5
    assert any(m.get("exam_wer") is not None for m in done["metrics"])
    assert {"reference.wav", "HOW-TO-USE.txt"} <= {a["path"] for a in done["artifacts"]}


def test_a_voice_run_refuses_what_broke_the_first_ones(vclient, tmp_path):
    vclient.post("/api/datasets/voice", data={"name": "v", "note": "test", "path": str(corpus(tmp_path))})
    hot = vclient.post("/api/jobs", json={"base_model": BASE, "dataset": "v", "advanced": {"learning_rate": 2e-4}})
    assert hot.status_code == 400 and "wrecks" in hot.text
    llm = vclient.post("/api/jobs", json={"base_model": "Qwen/Qwen3-4B-Instruct-2507", "dataset": "v"})
    assert llm.status_code == 400 and "Qwen3-TTS" in llm.text
    tested = vclient.post("/api/jobs", json={"base_model": BASE, "dataset": "v", "test_dataset": "v"})
    assert tested.status_code == 400


def test_no_voice_environment_says_so(client, tmp_path):
    """The usual test Lyceum has no voice_python: a voice can't start, and says why."""
    client.post("/api/datasets/voice", data={"name": "v", "note": "test", "path": str(corpus(tmp_path))})
    o = client.get("/api/overview").json()
    assert not next(b for b in o["backends"] if b["name"] == "local")["voice"]["ready"]
    r = client.post("/api/jobs", json={"base_model": BASE, "dataset": "v"})
    assert r.status_code == 400 and "voice" in r.text
