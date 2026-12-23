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
