"""Isolated contract tests. Never install a test checkpoint in the app directory."""

import hashlib
import time
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from backend.app import main, media, vision, search, store
from resnet15.model import ResNet50


def test_checkpoint(tmp_path):
    path = tmp_path / "fixture.pth"
    with pytest.raises(vision.Invalid, match="Missing"):
        vision.restore(path)
    torch.save({"model_state_dict": {"wrong": torch.ones(1)}}, path)
    with pytest.raises(vision.Invalid, match="Incompatible"):
        vision.restore(path)
    torch.save(
        {"epoch": 67, "model_state_dict": ResNet50(pretrained=False).state_dict()}, path
    )
    model = vision.restore(path)
    v = vision.validate(
        vision.embed_images(model, torch.ones(1, 3, 112, 112, device=vision.DEVICE))
    )
    assert v.shape == (1, 512)


def test_similarity():
    x = np.array([1.0, 0])
    assert vision.cosine(x, -x) == -1 and vision.cosine(x, x[::-1]) == 0
    results = []
    for i, (vid, t, score) in enumerate(
        [("a", 1, 0.2), ("a", 2, 0.8), ("b", 2, 0.7), ("b", 25, 0.9)]
    ):
        search.retain(
            results, dict(video=vid, seconds=t, id=i, score=score, box=[1, 2, 20, 30])
        )
    assert [r["id"] for r in results] == [3, 1, 2]


def test_timestamps():
    for path in Path("RetinaFace/videos").glob("*.mp4"):
        duration, origin = media.probe(path)
        times = [
            t
            for a, b in [(0, 5), (5, duration)]
            for t, _ in media.samples(path, origin, a, b, 12)
        ]
        assert len(times) == int(np.ceil(duration / 5))
        assert all(abs(t - i * 5) < 0.1 for i, t in enumerate(times))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(main, "KEY", "test" * 10)
    with TestClient(
        main.app, base_url="https://testserver", headers={"X-Trace": "1"}
    ) as c:
        assert c.get("/api/overview").status_code == 401
        assert c.post("/api/login", json={"key": "bad"}).status_code == 401
        assert c.post("/api/login", json={"key": main.KEY}).status_code == 200
        yield c
        c.post("/api/logout")
        assert c.get("/api/overview").status_code == 401


def test_upload(client, monkeypatch, tmp_path):
    c = client
    assert c.post("/api/cameras", json=dict(id="a", name="A", location="A")).is_success
    assert (
        c.post(
            "/api/videos",
            data=dict(camera="a", start="2026-01-01T00:00:00Z"),
            files={"file": ("test.mp4", b"bad")},
        ).status_code
        == 422
    )
    monkeypatch.setattr(vision, "CHECKPOINT", tmp_path / "absent")
    assert (
        c.post(
            "/api/jobs",
            data=dict(name="case", videos=["missing"], fpm=4, threshold=0.5),
            files={"reference": ("photo.jpg", b"bad")},
        ).status_code
        == 503
    )


def wait(c, url, done):
    for _ in range(300):
        j = c.get(url).json()
        if done(j):
            return j
        time.sleep(1)
    pytest.fail("Timed out")


@pytest.mark.skipif(
    not os.getenv("TRACE_INTEGRATION"), reason="Requires local RetinaFace weights"
)
def test_full(client, tmp_path, monkeypatch):
    # Explicitly synthetic weights only to exercise the I/O contract. No accuracy assertion.
    if os.getenv("TRACE_INTEGRATION") == "fixture":
        p = tmp_path / "contract.pth"
        torch.save(ResNet50(pretrained=False).state_dict(), p)
        monkeypatch.setattr(vision, "CHECKPOINT", p)
        with p.open("rb") as stream:
            monkeypatch.setattr(
                vision,
                "CHECKPOINT_SHA256",
                hashlib.file_digest(stream, "sha256").hexdigest(),
            )
    vision.engine.cache_clear()
    c = client
    ids = []
    for i, path in enumerate(sorted(Path("RetinaFace/videos").glob("*.mp4"))):
        cam = f"test{i}"
        assert c.post(
            "/api/cameras", json=dict(id=cam, name=cam, location=cam)
        ).is_success
        r = c.post(
            "/api/videos",
            data=dict(camera=cam, start="2026-01-01T00:00:00Z"),
            files={"file": (path.name, path.read_bytes())},
        )
        assert r.is_success, r.text
        ids.append(r.json()["id"])
    assert len(ids) == 2
    r = c.post(
        "/api/jobs",
        data=dict(name="Contract", videos=ids, fpm=1, threshold=-1),
        files={
            "reference": ("img.jpg", Path("RetinaFace/images/test.jpg").read_bytes())
        },
    )
    assert r.is_success, r.text
    key = r.json()["id"]
    url = "/api/jobs/" + key
    job = wait(c, url, lambda j: j["status"] in ["completed", "failed"])
    assert job["status"] == "completed", job
    assert {r["video"] for r in job["results"]} == set(ids)
    hit = job["results"][0]
    assert hit["rank"] == 1
    img = Path("RetinaFace/images/test.jpg").read_bytes()
    analysis = c.post(
        "/api/analyze",
        files={"reference": ("a.webp", img), "candidate": ("b.webp", img)},
    )
    assert analysis.is_success, analysis.text
    assert analysis.json()["faces"][0]["dimensions"] == 512
    assert analysis.json()["comparisons"][0]["cosine"] == pytest.approx(1, abs=1e-5)
    assert c.post(url + "/review/" + hit["id"], json={"status": "Rejected"}).is_success
    for name in [
        "reference.jpg",
        hit["id"] + "-crop.jpg",
        hit["id"] + "-frame.jpg",
        "review.mp4",
    ]:
        assert c.get("/api/media/" + key + "/" + name).is_success
    assert c.get("/api/media/" + key + "/" + hit["id"] + "-raw.jpg").status_code == 404
    assert c.post(url + "/export/" + ids[0]).is_success
    j = wait(c, url, lambda j: j["exports"][ids[0]] in ("ready", "failed"))
    assert j["exports"][ids[0]] == "ready"
    exported = store.DATA / key / (ids[0] + ".mp4")
    duration, origin = media.probe(exported)
    assert abs(duration - store.get("video", ids[0])["duration"]) < 0.1
    assert next(media.samples(exported, origin, 0, duration, 1))[0] == 0
    assert (
        c.get(
            "/api/media/" + key + "/" + ids[0] + ".mp4", headers={"Range": "bytes=0-50"}
        ).status_code
        == 206
    )
    assert c.delete("/api/video/" + ids[0]).status_code == 409
    assert c.delete("/api/job/" + key).is_success
    assert c.delete("/api/video/" + ids[0]).is_success
    vision.engine.cache_clear()


def test_retention(client):
    key = store.uid()
    (store.DATA / key).mkdir()
    store.put("video", {"id": key, "expires": time.time() - 1})
    store.purge()
    assert not (store.DATA / key).exists()
    with pytest.raises(KeyError):
        store.get("video", key)


def test_resume_skips_completed(tmp_path, monkeypatch):
    import threading

    monkeypatch.setattr(store, "DATA", tmp_path)
    store.init()
    key = store.uid()
    (tmp_path / key).mkdir()
    media.save(tmp_path / key / "reference.jpg", np.ones((12, 12, 3), dtype=np.uint8))

    class TestEngine:
        def reference(self, img):
            return np.ones(512)

    monkeypatch.setattr(vision, "engine", TestEngine)
    store.put("video", dict(id="second", origin=0))
    calls = []

    def samples(path, origin, start, end, fpm):
        calls.append(start)
        return []

    monkeypatch.setattr(media, "samples", samples)
    job = dict(
        id=key,
        fpm=6,
        results=[],
        chunks=[
            dict(status="done", video="first"),
            dict(status="failed", video="second", start=600, end=660),
        ],
    )
    search.process(job, threading.Event())
    assert calls == [600] and store.get("job", key)["status"] == "completed"


def test_reject_substituted_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "resnet50_epoch67.pth"
    path.write_bytes(b"other weights")
    monkeypatch.setattr(vision, "CHECKPOINT", path)
    with pytest.raises(vision.Invalid, match="checksum mismatch"):
        vision.verified_model()
