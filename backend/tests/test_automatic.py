"""Decoder and authenticated API integration tests with controlled embeddings."""
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import automatic, calibration, main


class AutomaticTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        for mock in (patch.object(main, "DATA_ROOT", root), patch.object(automatic, "ROOT", root),
                     patch.dict(os.environ, ADMIN_API_KEY="local-test")):
            mock.start()
            self.addCleanup(mock.stop)
        app = FastAPI()
        app.include_router(automatic.routes(main))
        self.client = TestClient(app)
        self.auth = {"X-Admin-Key": "local-test"}
        self.url = "/api/automatic"
        self.weights = root / "checkpoints/resnet50_epoch67.pth"
        self.weights.parent.mkdir()
        self.weights.write_bytes(b"fixture")
        self.root = root
        (root / "pilot-cutoff.json").write_text(json.dumps(dict(
            threshold=.9, sha256=calibration.digest(self.weights), accepted_negative=0, accepted_genuine=5)))
        buf = io.BytesIO()
        Image.new("RGB", (70, 70)).save(buf, format="PNG")
        self.image = buf.getvalue()

    def clip(self):
        path = self.root / "test.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=5",
                        "-t", "10", str(path)], check=True)
        return path.read_bytes()

    def submit(self, video, values, photo=None, review=False):
        samples = iter(values)

        def fake(image, reference=False):
            vector = [1., 0.] if reference else next(samples)
            return [(np.array(vector), image)] if vector else []

        with patch.object(automatic, "encoder", return_value=fake):
            result = self.client.post(self.url + "?fpm=15" + ("&review_only=true" if review else ""), headers=self.auth, files={
                "query_image": ("face.png", photo or self.image), "video": ("cam.mp4", video)})
        self.assertEqual(result.status_code, 202, result.text)
        self.job = self.url + "/" + result.json()["id"]
        return self.client.get(self.job, headers=self.auth).json()

    def test_three_hour_ranking(self):
        video = self.root / "long.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=64x48:rate=1", "-t", "10800", "-c:v", "mpeg4", str(video)], check=True)
        (self.root / "reference").write_bytes(self.image)
        snapshots = []
        def controlled(image, reference=False):
            score = 1. if reference else image.getpixel((20, 20))[0] / 255
            return [(np.array([score, (1 - score**2)**.5]), image)]
        def progress(**fields):
            snapshots.append(fields)
            self.assertLessEqual(len(fields["frames"]), 3)
            for item in fields["frames"]:
                self.assertTrue((self.root / f"frame-{item['frame']}.png").exists())
        result = automatic.analyze(self.root, video, controlled, 0., 1, progress, 3)
        self.assertEqual(result["samples"], 180)
        times = sorted(row["seconds"] for row in result["frames"])
        self.assertEqual(result["groups"], 1 + sum(b-a > 90 for a,b in zip(times,times[1:])))
        samples = [json.loads(line)["seconds"] for line in (self.root / "samples.jsonl").read_text().splitlines()]
        self.assertEqual(samples, list(range(30, 10800, 60)))
        self.assertLess(snapshots[0]["samples"], 180)
        self.assertEqual(snapshots[-1]["qualified"], 180)
        scores = [row["score"] for row in result["frames"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len(list(self.root.glob("frame-*.png"))), 3)

    def test_sparse_defaults_short_clip_and_no_low_score_images(self):
        def mixed(image, reference=False):
            return [(np.array([1., 0.] if reference else [0., 1.]), image)]
        with patch.object(automatic, "encoder", return_value=mixed):
            response = self.client.post(self.url + "?diagnostics=true", headers=self.auth, files={
                "query_image": ("face.png", self.image), "video": ("cam.mp4", self.clip())})
        self.assertEqual(response.status_code, 202)
        job = self.client.get(self.url + "/" + response.json()["id"], headers=self.auth).json()
        self.assertEqual((job["fpm"], job["top_k"], job["adaptive"]), (2, 5, False))
        self.assertEqual((job["outcome"], job["samples"], job["extra_samples"]), ("not_found",2,0))
        self.assertEqual(job["frames"], [])
        folder = self.root / "automatic" / job["id"]
        self.assertFalse(list(folder.glob("crop-*")) + list(folder.glob("frame-*")))
        stamps = [json.loads(row)["seconds"] for row in (folder / "samples.jsonl").read_text().splitlines()]
        self.assertEqual(stamps, [2.6, 7.6])

    def test_seek_includes_last_partial_minute(self):
        video = self.root / "video.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=64x48:rate=4", "-t", "145", "-g", "12", str(video)], check=True)
        samples = [(idx, t) for rows, _ in automatic.batches(video, 2, lambda rows, _:rows)
                   for idx, t, frame in rows]
        self.assertEqual(samples, list(enumerate([15, 45, 75, 105, 126.25, 138.75], 1)))

    def test_gallery(self):
        result = self.submit(self.clip(), [[1, 0]] * 3)
        self.assertEqual(result["outcome"], "review")
        self.assertEqual([x["seconds"] for x in result["frames"]], [0, 4, 8])
        self.assertEqual(result["groups"], 1)
        for name in ["query.jpg", "frame-21.png", "crop-21.jpg"]:
            url = self.job + "/" + name
            self.assertEqual(self.client.get(url).status_code, 401)
            self.assertEqual(self.client.get(url, headers=self.auth).status_code, 200)
        self.assertEqual(self.client.get(self.job + "/job.json", headers=self.auth).status_code, 404)

    def test_progress_polling_and_temporary_windows_lock(self):
        analyze, replace = automatic.analyze, Path.replace
        snapshots, writes = [], []

        def monitor(folder, video, encode, threshold, fpm, update, *args):
            def progress(**fields):
                update(**fields)
                url = self.url + "/" + folder.name
                self.assertFalse((folder / "job.json").exists())
                self.assertEqual(self.client.get(url).status_code, 401)
                live = self.client.get(url, headers=self.auth).json()
                self.assertEqual(live["status"], "processing")
                self.assertEqual(live["samples"], fields["samples"])
                snapshots.append(live["samples"])
                if live["frames"]:
                    self.assertEqual(self.client.get(url + "/frame-1.png", headers=self.auth).status_code, 200)
            return analyze(folder, video, encode, threshold, fpm, progress, *args)

        def locked(source, target):
            if source.name == "job.json.tmp":
                writes.append(json.loads(source.read_text(encoding="utf-8"))["status"])
                if len(writes) <= 2:
                    raise PermissionError("[WinError 5] Access is denied")
            return replace(source, target)

        with patch.object(automatic, "analyze", monitor), patch.object(Path, "replace", locked):
            result = self.submit(self.clip(), [[1, 0]] * 3)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["qualified"], 3)
        self.assertIn(1, snapshots)
        self.assertEqual(snapshots[-1], 3)
        self.assertEqual(writes, ["completed"] * 3)
        folder = self.root / "automatic" / result["id"]
        self.assertEqual(json.loads((folder / "job.json").read_text()), result)
        for name in ("pending.json", "job.json.tmp", "reference", "recording"):
            self.assertFalse((folder / name).exists())

    def test_persistent_lock_does_not_publish_a_result_or_leave_a_running_job(self):
        with patch.object(Path, "replace", side_effect=PermissionError("private/file")), \
                self.assertLogs("uvicorn.error", level="ERROR"):
            result = self.submit(self.clip(), [[1, 0]] * 3)
        self.assertEqual(result["status"], "failed")
        self.assertIn("permissions", result["error"])
        self.assertNotIn("private/file", str(result))
        self.assertNotIn("outcome", result)
        self.assertEqual(self.client.get(self.job + "/frame-1.png", headers=self.auth).status_code, 404)
        folder = self.root / "automatic" / result["id"]
        for name in ("job.json.tmp", "reference", "recording"):
            self.assertFalse((folder / name).exists())

    def test_interrupted_and_legacy_jobs(self):
        for index, name in enumerate(("pending.json", "job.json")):
            folder = self.root / "automatic" / f"{index:032x}"
            folder.mkdir(parents=True)
            (folder / name).write_text(json.dumps(dict(instance="old", status="queued")))
            result = self.client.get(self.url + "/" + folder.name, headers=self.auth).json()
            self.assertEqual(result["status"], "failed")
            self.assertIn("restart", result["error"])

    def test_error_message_does_not_return_raw_exception(self):
        self.assertEqual(automatic.failure_message(RuntimeError("private/file"), "Checking reference"),
                         "Checking reference failed (RuntimeError). Check the Uvicorn terminal for details.")

    def test_distinct_outcomes(self):
        clip = self.clip()
        result = self.submit(clip, [[0, 1]] * 3)
        self.assertEqual(result["outcome"], "not_found")
        self.assertEqual(result["frames"], [])
        self.assertEqual(self.submit(clip, [None] * 3)["outcome"], "no_faces")
        self.assertEqual(self.submit(clip, [[1, 0], None, [1, 0]])["groups"], 2)
        invalid = self.submit(b"invalid", [])
        self.assertIn("video decoder", invalid["error"])
        for bad in [invalid, self.submit(clip, [], b"invalid")]:
            self.assertEqual(bad["status"], "failed")
            self.assertNotIn("outcome", bad)

    def test_failed_pilot_message(self):
        (self.root / "pilot-cutoff.json").unlink()
        (self.root / "sface-comparison.json").write_text('{"epoch67":{"usable":false}}')
        response = self.client.get(self.url + "/availability", headers=self.auth)
        self.assertEqual(response.status_code, 409)
        self.assertIn("failed the saved pilot", response.json()["detail"])

    def test_review_only(self):
        (self.root / "pilot-cutoff.json").unlink()
        row = dict(cutoff=.5, genuine_accept_rate=.062, false_accept_rate=.00177)
        (self.root / "sface-comparison.json").write_text(json.dumps({"epoch67": {"usable":False,"pilot_only":[row]}}))
        self.assertTrue(self.client.get(self.url + "/availability", headers=self.auth).json()["review_only"])
        clip = self.clip()
        blocked = self.client.post(self.url, headers=self.auth, files={
            "query_image": ("face.png", self.image), "video": ("cam.mp4", clip)})
        self.assertEqual(blocked.status_code, 409)
        self.assertEqual(self.submit(clip, [[0,1]]*3, review=True)["outcome"], "no_candidates")
        result = self.submit(clip, [[1,0]]*3, review=True)
        self.assertTrue(result["review_only"])
        self.assertEqual(len(result["frames"]), 3)

    def test_review_validation_is_bound_to_checkpoint_and_never_enables_confirmation(self):
        (self.root / "pilot-cutoff.json").unlink()
        report = dict(source="epoch67-review-v1", review_only=True, sha256=calibration.digest(self.weights),
                      development={"limit":.001}, false_accept_rate=.0009, genuine_accept_rate=.1,
                      threshold=.66, heldout_negative=1200, heldout_genuine=1200)
        (self.root / "epoch67-review.json").write_text(json.dumps(report))
        response = self.client.get(self.url + "/availability", headers=self.auth)
        self.assertEqual(response.json()["threshold"], .66)
        self.assertTrue(response.json()["review_only"])
        self.weights.write_bytes(b"new weights")
        self.assertEqual(self.client.get(self.url + "/availability", headers=self.auth).status_code, 409)

    def test_private_scan_trace(self):
        result = self.submit(self.clip(), [[0,1]] * 3)
        self.assertEqual(result["qualified"], 0)
        self.assertEqual(result["max_score"], 0)
        url = self.job + "/samples.jsonl"
        self.assertEqual(self.client.get(url).status_code, 401)
        rows = self.client.get(url, headers=self.auth)
        self.assertEqual(rows.status_code, 200)
        self.assertEqual([json.loads(line)["seconds"] for line in rows.text.splitlines()], [0,4,8])
        self.assertIn("no-store", rows.headers["cache-control"])

    def test_wrong_checkpoint(self):
        self.weights.write_bytes(b"wrong checkpoint")
        self.assertEqual(self.client.get(self.url + "/availability", headers=self.auth).status_code, 409)

    def test_pilot(self):
        for split in ["gallery", "mated_probe"]:
            np.save(self.root / (split + "_ids.npy"), np.arange(20))
            np.save(self.root / (split + "_features.npy"), np.eye(20, 512))
        np.save(self.root / "unmated_probe_features.npy", np.ones((100, 512)))
        report = calibration.calibrate(self.root)
        self.assertEqual(report["accepted_negative"], 0)
        self.assertEqual(report["accepted_genuine"], 10)
