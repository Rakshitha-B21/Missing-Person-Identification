"""No downloads. Check the live preprocessing, adaptive scan and abstention paths."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend.app import automatic
from backend.app.face_pipeline import cosine, FacePipeline, InvalidMedia, Observations
from backend.app.recording import batches


class PipelineChecks(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.img = Image.new("RGB", (32, 32), "blue")
        self.img.save(self.root / "reference", format="PNG")

    def test_geometric_cosine(self):
        self.assertAlmostEqual(cosine([2, 0], [3, 4]), .6)
        self.assertAlmostEqual(cosine([3, 0], [-1, 0]), -1.)
        for bad in ([0, 0], [float('nan'), 1], [2.]):
            with self.assertRaises(InvalidMedia):
                cosine([2., 0], bad)

    def test_schedule(self):
        import av
        from fractions import Fraction
        with av.open(str(self.root / "clip.mp4"), "w") as dst:
            stream = dst.add_stream("mpeg4", rate=10)
            stream.codec_context.width = stream.codec_context.height = 32
            for i in range(30):
                frame = av.VideoFrame.from_image(self.img)
                frame.pts = i
                frame.time_base = Fraction(1, 10)
                dst.mux(stream.encode(frame))
            dst.mux(stream.encode())
        def collect(extra, exhaustive=False):
            return [(n, round(t, 3)) for rows, _ in batches(self.root / "clip.mp4", 60,
                    lambda batch, second: batch, extra, exhaustive=exhaustive) for n, t, _ in rows]
        initial, adaptive = collect(False), collect(True)
        self.assertEqual(initial, [(1, 0.), (11, 1.), (21, 2.)])
        self.assertEqual(len(adaptive), 9)
        self.assertIn((4, .3), adaptive)
        self.assertFalse(set(initial) & set(adaptive))
        self.assertEqual(sorted(n for n,_ in initial + collect(True,True)), list(range(1,31)))

    def exercise(self, extra_hit, early_hit=False):
        class View:
            def to_image(inner):
                return self.img
        class Embeddings:
            def __call__(inner, image, reference):
                return [(np.array([1., 0.]), image)]
            def batch(inner, images, detail=False):
                hit = extra_hit if detail else early_hit
                return [Observations([([1.,0.], self.img, {"limited":True}),
                                      ([4.,3.] if hit else [0.,1.], self.img, {})], 3, 1)]
        def mock_batches(video, fpm, compare, extra, **kwargs):
            yield compare([(2 if extra else 1, .25 if extra else 0, View())], extra), 1.
        with patch.object(automatic, "batches", side_effect=mock_batches):
            return automatic.analyze(self.root, "", Embeddings(), .7, 60, lambda **kw:None,
                                     top_k=1, adaptive=True)

    def test_compares_all_faces_and_keeps_limited_out_of_confirmation(self):
        result = self.exercise(True)
        self.assertEqual(result["outcome"], "review")
        self.assertEqual(result["qualified"], 1)
        self.assertEqual(result["usable"], 4)
        self.assertEqual(result["rejected"], 2)
        self.assertEqual(result["frames"][0]["frame"], 2)
        self.assertAlmostEqual(result["frames"][0]["score"], .8)
        self.assertFalse((self.root / "frame-1.png").exists())
        rows = [json.loads(row) for row in (self.root / "samples.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[-1]["seconds"], .25)
        self.assertFalse(rows[-1]["faces"][0]["qualifies"])
        self.assertTrue(rows[-1]["faces"][1]["qualifies"])

    def test_no_qualification_and_early_stop(self):
        missed = self.exercise(False)
        self.assertEqual(missed["outcome"], "not_found")
        self.assertEqual(missed["frames"], [])
        self.assertFalse(list(self.root.glob("crop-*")))
        self.assertEqual(self.exercise(True, True)["extra_samples"], 0)

    def test_ambiguous_and_limited_only_frames_are_inconclusive(self):
        def sample(video, fpm, compare, extra, **kwargs):
            from types import SimpleNamespace
            yield compare([(1, 0., SimpleNamespace(to_image=lambda:self.img))], False), 1.
        for expected, faces in (
            ("ambiguous", [([1.,0.], self.img), ([4.,3.], self.img)]),
            ("no_faces", [([1.,0.], self.img, {"limited":True})]),
        ):
            def encode(image, reference=False):
                return [([1.,0.], image)] if reference else faces
            with patch.object(automatic, "batches", sample):
                result = automatic.analyze(self.root, "", encode, .7, 2, lambda **kw:None)
            self.assertEqual(result["outcome"], expected)
            self.assertEqual(result["frames"], [])
            self.assertFalse(list(self.root.glob("frame-*")))

    def test_limited_reference_stops_before_scanning(self):
        def unaligned(image, reference):
            return [([1.,0.], image, {"limited":True})]
        with patch.object(automatic, "batches") as stream:
            with self.assertRaisesRegex(InvalidMedia, "align the reference"):
                automatic.analyze(self.root, "", unaligned, .7, 2, lambda **kw:None)
            stream.assert_not_called()

    def test_real_model_shared_transform_and_strict_loading(self):
        import torch
        from types import SimpleNamespace
        from resnet15.model import ResNet50
        from run_missing_person_search import load_model
        from RetinaFace.src.aligner import align_face
        from RetinaFace.src.cropper import crop_face
        points = dict(right_eye=(38,52), left_eye=(74,52), nose=(56,72),
                      mouth_left=(42,92), mouth_right=(71,92))
        det = SimpleNamespace(bounding_box=(10,10,100,106), landmarks=points)
        model = ResNet50(1, pretrained=False)
        path = self.root / "resnet50_epoch67.pth"
        torch.save(dict(architecture="resnet50", epoch=67, identity_to_label={"x":0},
                        model_state_dict=model.state_dict()), path)
        with self.assertRaises(ValueError):
            load_model(path, expected_epoch=68)
        def detector(bgr, threshold):
            self.assertEqual(bgr[0,0].tolist(), [30, 60, 180])
            return [det]
        with patch("run_missing_person_search.load_retinaface_functions",
                   return_value=(detector, None, crop_face, None, align_face)), patch("torch.cuda.is_available",return_value=False):
            pipeline = FacePipeline(path, None)
        self.assertTrue(torch.equal(model.embedding.weight, pipeline.model.embedding.weight))
        self.assertFalse(pipeline.model.training)
        rgb = np.full((112,112,3), [180,60,30], dtype=np.uint8)
        rgb[40:60,40:60] = 100
        image = Image.fromarray(rgb)
        ref = pipeline(image, True)[0]
        pair = pipeline.batch([image,image])
        self.assertEqual(ref[0].shape, (512,))
        self.assertEqual(ref[1].size, (112,112))
        self.assertTrue(ref[2]["aligned"])
        self.assertAlmostEqual(np.linalg.norm(ref[0]), 1, places=5)
        self.assertAlmostEqual(cosine(ref[0], pair[1].rows[0][0]), 1, places=5)
        np.testing.assert_allclose(pipeline.transform(ref[1])[:,30,30].numpy(),
                                  np.array([180,60,30])/127.5 - 1, atol=1e-6)
