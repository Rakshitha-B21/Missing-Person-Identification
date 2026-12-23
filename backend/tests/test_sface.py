"""Regression checks for temporal evidence, failure states and model routing."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app import automatic, main
from backend.app.face_pipeline import InvalidMedia
from backend.app.sface import SFacePipeline, corroborate, verified_batches


def sample(t, vector=(1., 0.), x=10):
    item = dict(box=[x, 30, x+40, 80], size=40, qualifies=True, score=.7)
    trace = dict(seconds=t, faces=[item], ambiguous=False)
    return trace, (item, None, None, np.array(vector))


def accepted(*rows):
    stream = [([row], 30.) for row in rows]
    return [t["seconds"] for batch, _ in corroborate(stream, .5) for t, candidate in batch if candidate]


class SFaceChecks(unittest.TestCase):
    def test_requires_two_consistent_detections(self):
        self.assertEqual(accepted(sample(2)), [])
        self.assertEqual(accepted(sample(2), sample(2)), [])
        self.assertEqual(accepted(sample(2), sample(2.1, (0.,1.))), [])
        self.assertEqual(accepted(sample(2), sample(2.1, x=800)), [])
        self.assertEqual(accepted(sample(2), sample(10)), [])
        self.assertEqual(accepted(sample(2), sample(2.3), sample(2.6)), [2, 2.3, 2.6])
        gap = (dict(seconds=2.1, ambiguous=True), None)
        self.assertEqual(accepted(sample(2), gap, sample(2.2)), [])

    def test_small_faces_need_repeated_evidence_and_a_clearer_view(self):
        from PIL import Image
        frame = Image.new("RGB", (240, 160))

        def hit(t, size, vector, score, x=75):
            item = dict(box=[x, 50, x+size, 90], aligned=True, size=size, score=score,
                        limited=size < 32, qualifies=size >= 32 and score >= .5)
            trace = dict(seconds=t, faces=[item], ambiguous=False)
            return trace, (item, None, frame, np.asarray(vector))

        def pair():
            return hit(1., 31, [1, 0], .51647), hit(1.067, 30, [.8, .6], .50808)

        def clear():
            return hit(1.2, 33, [.75, .66], .382)

        a, b = pair()
        witness = clear()
        self.assertEqual(accepted(a, b, witness), [1., 1.067])
        for row, raw in ((a, .51647), (b, .50808)):
            item = row[0]["faces"][0]
            self.assertTrue(item["qualifies"] and item["limited"] and item["track_supported"])
            self.assertEqual(item["score"], raw)
        self.assertFalse(witness[1][0]["qualifies"])
        self.assertEqual(accepted(hit(.9, 33, [.75, .66], .382), *pair()), [1., 1.067])
        self.assertEqual(accepted(*pair()), [])
        self.assertEqual(accepted(pair()[0], clear()), [])
        self.assertEqual(accepted(*pair(), hit(2., 40, [1, 0], .45)), [])
        self.assertEqual(accepted(*pair(), hit(1.2, 33, [-1, 0], .45)), [])
        self.assertEqual(accepted(*pair(), hit(1.2, 33, [1, 0], .45, x=160)), [])
        self.assertEqual(accepted(*pair(), (dict(seconds=1.1, ambiguous=True), None), clear()), [])
        for other in (hit(1.06, 30, [1, 0], .51),          # repeated frozen frame
                      hit(1.06, 30, [.8, .6], .4999),    # under cutoff
                      hit(1.06, 30, [.8, .6], .51, x=0), # clipped
                      hit(1.06, 30, [.8, .6], .51, x=90),
                      hit(1.3, 30, [.8, .6], .51)):
            self.assertEqual(accepted(pair()[0], other, clear()), [])

    def test_small_pair_through_ranking_and_audit(self):
        from PIL import Image
        from types import SimpleNamespace
        from backend.app.face_pipeline import Observations
        photo = Image.new("RGB", (120, 90))

        class SimulatedSFace:
            temporal = True
            competing = False

            def __call__(self, image, reference):
                return [(np.array([1., 0., 0.]), image, {"limited":False})]

            def batch(self, images, detail):
                def face(score, x, size, angle):
                    r = np.sqrt(1-score**2)
                    vec = np.array([score, r*np.cos(angle), r*np.sin(angle)])
                    return vec, photo, dict(aligned=True, size=size, limited=size < 32,
                                            box=[x, 10, x+size, 52])
                rows = [face(.51647, 12, 31, .0), face(.50808, 11, 30, .5),
                        face(.382, 10, 33, .25)]
                other = face(.61 if self.competing else .13, 75, 40, 2.1)
                return [Observations([other, row], 2, 0) for row in rows]

        def scan(video, fpm, compare, **kwargs):
            samples = [(i, t, SimpleNamespace(to_image=lambda: photo))
                       for i, t in enumerate([1., 1.067, 1.2], 1)]
            for result in compare(samples, False):
                yield [result], 2.

        engine = SimulatedSFace()
        for competing in (False, True):
            engine.competing = competing
            with tempfile.TemporaryDirectory() as tmp, patch("backend.app.recording.batches", scan):
                folder = Path(tmp)
                photo.save(folder / "reference", "PNG")
                result = automatic.analyze(folder, "video", engine, .5, 2, lambda **k: None,
                                           top_k=1, exhaustive=True)
                log = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines()]
                self.assertEqual(len(log), 3)
                self.assertEqual(result["qualified"], 0 if competing else 2)
                self.assertEqual(len(list(folder.glob("frame-*"))), 0 if competing else 1)
                if competing:
                    self.assertEqual(result["outcome"], "ambiguous")
                    self.assertEqual(result["frames"], [])
                else:
                    self.assertEqual(result["outcome"], "review")
                    self.assertEqual(result["frames"][0]["frame"], 1)
                    self.assertTrue(result["frames"][0]["track_supported"])
                    self.assertTrue((folder / "crop-1.jpg").is_file())
                    self.assertFalse(any(f["qualifies"] for row in log for f in row["faces"][:1]))

    def test_screening_cannot_admit_a_frame(self):
        def mock_scan(*args, **kwargs):
            trace = dict(seconds=3, faces=[dict(score=.4, qualifies=False)], ambiguous=False)
            yield [(trace, None)], 100.
        with patch("backend.app.recording.batches", side_effect=mock_scan):
            chunks = verified_batches("", 2, None, .5, False, False)
            self.assertFalse(any(best for batch, _ in chunks for _, best in batch))

    def test_corrupt_weights_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "sface-2021dec.onnx"
            bad.write_bytes(b"wrong weights")
            with self.assertRaisesRegex(InvalidMedia, "checksum"):
                SFacePipeline(bad, Path(tmp))

    def test_failed_epoch_uses_sface_without_reusing_pilot_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, ADMIN_API_KEY="test", AUTOMATIC_MODEL="epoch67"):
            root = Path(tmp)
            (root / "checkpoints").mkdir()
            (root / "checkpoints/resnet50_epoch67.pth").write_bytes(b"fixture")
            row = dict(cutoff=.5, genuine_accept_rate=.062, false_accept_rate=.00177)
            (root / "sface-comparison.json").write_text(json.dumps({
                "epoch67": {"usable": False, "pilot_only":[row]}, "sface": {"usable":False}
            }))
            app = FastAPI()
            with patch.object(automatic, "ROOT", root), patch.object(main, "DATA_ROOT", root):
                app.include_router(automatic.routes(main))
                client = TestClient(app, headers={"X-Admin-Key":"test"})
                config = client.get("/api/automatic/availability").json()
                self.assertTrue(config["review_only"])
                self.assertEqual(config["pilot"], {"engine":"sface"})
                self.assertEqual(config["threshold"], .5)
                denied = client.post("/api/automatic", files={
                    "query_image": ("test.jpg", b"photo"), "video": ("test.mp4", b"video")})
                self.assertEqual(denied.status_code, 409)
