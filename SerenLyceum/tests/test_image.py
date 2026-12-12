"""Pictures (9 Dec 2026): a folder of images and captions in as a dataset,
the caption helper writing what is missing (and not what a person wrote), a
picture LoRA walked end to end in fake mode - the config ai-toolkit would
read, the sample grid copied out step by step, every checkpoint kept - and
the refusals that keep a picture run honest."""
from __future__ import annotations

import io
import struct
import sys
import zipfile
import zlib

import pytest
import yaml

from seren_lyceum import image
from seren_lyceum.config import LocalConfig, LyceumConfig, StorageConfig
from seren_lyceum.trainer import image_aitk

from conftest import wait_for


def png(w=1024, h=1536) -> bytes:
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00")) + chunk(b"IEND", b""))


def jpeg(w=800, h=600) -> bytes:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, h, w, 3) + b"\x01\x11\x00\x02\x11\x01\x03\x11\x01"
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


def folder(tmp_path, n=6, trigger="a1ic3"):
    d = tmp_path / "pics"
    d.mkdir()
    for i in range(n):
        (d / f"p{i}.png").write_bytes(png())
        (d / f"p{i}.txt").write_text(f"{trigger}, a woman in scene {i}", encoding="utf-8")
    (d / "photo.jpg").write_bytes(jpeg())                       # no caption: kept, counted
    (d / "skip.webp").write_bytes(b"RIFF....WEBP")              # refused, with why
    (d / "_latent_cache").mkdir()                               # ai-toolkit's cache: not a picture
    (d / "_latent_cache" / "x.png").write_bytes(png())
    return d


@pytest.fixture
def iclient(tmp_path, fake_train):
    from fastapi.testclient import TestClient
    from seren_lyceum.app import create_app
    cfg = LyceumConfig(storage=StorageConfig(state_dir=str(tmp_path / "lyceum")),
                       local=LocalConfig(python=sys.executable, image_python=sys.executable, label="the test box"),
                       image_models=[{"id": "house-krea", "arch": "krea2", "name": "Krea 2 Raw (on this box)",
                                      "name_or_path": "/models/krea2/raw.safetensors", "use_on": "Krea 2 Turbo",
                                      "model": {"quantize": False,
                                                "model_kwargs": {"text_encoder_path": "/models/krea2/te"}}}],
                       refresh_seconds=0.2)
    with TestClient(create_app(cfg)) as c:
        yield c


def test_headers_give_sizes_without_an_image_library(tmp_path):
    (tmp_path / "a.png").write_bytes(png(640, 480))
    (tmp_path / "b.jpg").write_bytes(jpeg(1200, 900))
    (tmp_path / "c.png").write_bytes(b"not a picture")
    assert image.image_size(tmp_path / "a.png") == (640, 480)
    assert image.image_size(tmp_path / "b.jpg") == (1200, 900)
    assert image.image_size(tmp_path / "c.png") is None


def test_a_picture_folder_is_read_and_what_it_cannot_use_is_said(tmp_path):
    rows, found = image.read_folder(folder(tmp_path))
    assert len(rows) == 7 and found["captioned"] == 6 and found["uncaptioned"] == 1
    assert found["trigger_guess"] == "a1ic3" and found["media"] == "image"
    assert found["unusable"] == 1 and "WebP" in found["unusable_shown"][0]["why"]
    assert not any("_latent_cache" in str(r["src"]) for r in rows)
    assert found["smallest"] == 600 and found["largest"] == 1536


def test_no_trigger_is_guessed_from_ordinary_captions():
    assert image.guess_trigger(["a woman", "a man", "the sea", "a dog"]) == ""
    assert image.guess_trigger(["ohwx, x", "ohwx a", "ohwx. b", "cat"]) == "ohwx"


def test_the_progress_bar_is_read():
    bar = image_aitk.parse_bar("wren_krea_v2:  10%|█         | 250/2500 [45:12<6:00:00, 11.20s/it, lr: 1.0e-04 loss: 3.512e-01]")
    assert bar["label"] == "wren_krea_v2" and bar["step"] == 250 and bar["total"] == 2500
    assert bar["loss"] == pytest.approx(0.3512) and bar["lr"] == pytest.approx(1e-4)
    assert bar["eta_s"] == 6 * 3600 and bar["s_per_step"] == pytest.approx(11.2)
    s = image_aitk.parse_bar("Generating Samples:  83%|████████▎ | 5/6 [06:57<01:23, 83.48s/it]")
    assert s["label"] == "Generating Samples" and "loss" not in s and s["step"] == 5
    assert image_aitk.parse_bar("Saved checkpoint to /x/y.safetensors") is None


def test_a_folder_becomes_a_picture_dataset_and_its_captions_can_be_edited(iclient, tmp_path):
    r = iclient.post("/api/datasets/images", data={"name": "me", "note": "renders", "path": str(folder(tmp_path))})
    assert r.status_code == 200, r.text
    d = r.json()["dataset"]
    assert d["use"] == "image" and d["rows"] == 7 and d["uncaptioned"] == 1
    rows = iclient.get(f"/api/datasets/{d['id']}/rows").json()["rows"]
    bare = next(x for x in rows if not x["caption"])
    name = bare["media"].split("/", 1)[1]
    assert iclient.get(f"/api/datasets/{d['id']}/media/{name}").status_code == 200
    assert iclient.get(f"/api/datasets/{d['id']}/media/..%2Fdataset.json").status_code == 404
    r = iclient.put(f"/api/datasets/{d['id']}/captions", json={"captions": {bare["media"]: "a1ic3,  on the deck"}})
    assert r.status_code == 200 and r.json()["changed"] == 1
    assert r.json()["dataset"]["uncaptioned"] == 0
    rows = iclient.get(f"/api/datasets/{d['id']}/rows").json()["rows"]
    assert next(x for x in rows if x["media"] == bare["media"])["caption"] == "a1ic3, on the deck"


def test_a_zip_of_pictures_works_too(iclient, tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(4):
            z.writestr(f"set/{i}.png", png(512, 512))
            z.writestr(f"set/{i}.txt", f"brushy, a lighthouse {i}")
    r = iclient.post("/api/datasets/images", data={"name": "style", "note": ""},
                     files={"file": ("s.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 200, r.text
    assert r.json()["dataset"]["rows"] == 4 and r.json()["dataset"]["trigger_guess"] == "brushy"


def test_the_caption_helper_writes_only_what_is_missing(iclient, tmp_path):
    d = iclient.post("/api/datasets/images", data={"name": "me", "path": str(folder(tmp_path))}).json()["dataset"]
    r = iclient.post("/api/jobs", json={"dataset": d["id"], "kind": "caption", "base_model": image.CAPTIONERS[0]["id"],
                                        "lora_kind": "character"})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    j = wait_for(lambda: (x := iclient.get(f"/api/jobs/{jid}").json())["status"].get("state") in ("done", "failed") and x)
    assert j["status"]["state"] == "done", j["log"][-20:]
    assert len(j["captions"]) == 1 and j["captions"][0]["caption"].startswith("a1ic3, ")
    r = iclient.post(f"/api/datasets/{d['id']}/captions/from/{jid}")
    assert r.status_code == 200 and r.json()["changed"] == 1 and r.json()["dataset"]["uncaptioned"] == 0
    # nothing left to caption: said, not queued
    r = iclient.post("/api/jobs", json={"dataset": d["id"], "kind": "caption", "base_model": image.CAPTIONERS[0]["id"]})
    assert r.status_code == 400 and "already has a caption" in r.json()["detail"]


def test_a_picture_lora_trains_start_to_finish(iclient, tmp_path):
    d = iclient.post("/api/datasets/images", data={"name": "me", "path": str(folder(tmp_path))}).json()["dataset"]
    r = iclient.post("/api/jobs", json={"dataset": d["id"], "base_model": "house-krea", "effort": "light",
                                        "lora_kind": "character", "advanced": {"steps": 200}})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    j = wait_for(lambda: (x := iclient.get(f"/api/jobs/{jid}").json())["status"].get("state") in ("done", "failed") and x)
    assert j["status"]["state"] == "done", j["log"][-30:]
    spec = j["spec"]
    assert spec["kind"] == "image" and spec["arch"] == "krea2" and spec["base_model"] == "/models/krea2/raw.safetensors"
    assert spec["params"]["trigger"] == "a1ic3"                     # from the captions, since none was given
    files = {a["path"] for a in j["artifacts"]}
    assert any(f.startswith("checkpoints/") for f in files) and "lora-card.json" in files and "HOW-TO-USE.txt" in files
    assert any(f.endswith(".safetensors") and "/" not in f for f in files)
    grid = j["grid"]
    assert "0" in grid["steps"] and "200" in grid["steps"] and grid["prompts"][0].startswith("a1ic3, ")
    cfg = yaml.safe_load(iclient.get(f"/api/jobs/{jid}/out/ai-toolkit-config.yaml").text)
    proc = cfg["config"]["process"][0]
    assert proc["trigger_word"] == "a1ic3" and proc["model"]["arch"] == "krea2" and proc["model"]["quantize"] is False
    assert proc["model"]["model_kwargs"]["text_encoder_path"] == "/models/krea2/te"
    assert proc["train"]["steps"] == 200 and proc["network"]["linear"] == 16
    assert proc["train"]["noise_scheduler"] == "flowmatch" and proc["sample"]["height"] == 1216


def test_sdxl_and_video_get_their_own_shape(tmp_path):
    from seren_lyceum.jobs import JobSpec
    from seren_lyceum.trainer.run import Run
    import json
    for arch, modality in (("sdxl", "image"), ("wan22_14b", "video")):
        d = tmp_path / arch
        (d / "data").mkdir(parents=True)
        spec = JobSpec(name=f"t {arch}", base_model="x", dataset="d", kind="image", arch=arch, effort="normal",
                       params={"modality": modality, "model": {}}).resolve({})
        (d / "job.yaml").write_text(yaml.safe_dump(spec.__dict__), encoding="utf-8")
        cfg = image_aitk.build_config(Run(d), {"folder": d / "ds", "captions": ["a"]})
        proc = cfg["config"]["process"][0]
        if arch == "sdxl":
            assert proc["train"]["noise_scheduler"] == "ddpm" and "cache_text_embeddings" not in proc["train"]
        else:
            assert proc["datasets"][0]["num_frames"] == 33 and proc["datasets"][0]["resolution"] == [480]
            assert proc["train"]["disable_sampling"] is True and proc["train"]["switch_boundary_every"] == 10
            assert proc["train"]["steps"] == 1000
        json.dumps(cfg)


def test_a_picture_run_refuses_what_does_not_fit(iclient, tmp_path):
    d = iclient.post("/api/datasets/images", data={"name": "me", "path": str(folder(tmp_path))}).json()["dataset"]
    r = iclient.post("/api/jobs", json={"dataset": d["id"], "base_model": "ai-toolkit/Wan2.2-T2V-A14B-Diffusers-bf16"})
    assert r.status_code == 400 and "clips" in r.json()["detail"]
    r = iclient.post("/api/jobs", json={"dataset": d["id"], "base_model": "someone/unknown-model"})
    assert r.status_code == 400 and "arch" in r.json()["detail"]
    r = iclient.post("/api/jobs", json={"dataset": d["id"], "base_model": "house-krea", "lora_kind": "vibe"})
    assert r.status_code == 400 and "character" in r.json()["detail"]
    r = iclient.post("/api/jobs", json={"dataset": d["id"], "base_model": "house-krea",
                                        "advanced": {"learning_rate": 0.01}})
    assert r.status_code == 400 and "burns" in r.json()["detail"]
    # a name nobody listed, with its family said, is fine
    r = iclient.post("/api/jobs", json={"dataset": d["id"], "base_model": "/my/checkpoint.safetensors", "arch": "sdxl"})
    assert r.status_code == 200, r.text


def test_no_picture_environment_says_so(client, tmp_path):
    d = client.post("/api/datasets/images", data={"name": "me", "path": str(folder(tmp_path))}).json()["dataset"]
    r = client.post("/api/jobs", json={"dataset": d["id"], "base_model": "krea/Krea-2-Raw"})
    assert r.status_code == 400 and "picture" in r.json()["detail"]
    assert "image" in client.get("/api/overview").json()


def test_captions_keep_one_spelling_of_the_trigger_and_no_invented_text():
    from seren_lyceum.trainer.caption import clean
    assert clean("A1ic3 is sitting. A1IC3 smiles at a1ic3's cup.", "a1ic3") == "a1ic3 is sitting. a1ic3 smiles at a1ic3's cup."
    assert clean('"A woman on a deck."', "a1ic3") == "a1ic3, A woman on a deck."
    assert clean("Here is a caption: a1ic3 reading", "a1ic3") == "a1ic3 reading"
    p = image.caption_prompt("character", "a1ic3")
    assert "watermarks" in p and "breast" in p and "a1ic3" in p
    assert "watermarks" not in image.caption_prompt("character", "a1ic3", custom="just {trigger}")
