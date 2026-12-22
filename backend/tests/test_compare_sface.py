import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.app.compare_sface import extract, develop, SPLITS


class SFaceTests(unittest.TestCase):
    def test_same_order_and_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "cache"
            out.mkdir()
            for split in SPLITS:
                names = "1_a.jpg\n2_a.jpg" if split == "gallery" else "2_b.jpg\n1_b.jpg"
                if split == "unmated_probe":
                    names = "3_c.jpg"
                (root / (split + "_filenames.txt")).write_text(names)
            extract(out, root, root, lambda p: np.eye(128)[int(p.name[0])])
            report = {}
            develop(out, report, dimensions=128)
            self.assertEqual(report["equal_limits"][0]["genuine"], 1)
            self.assertEqual(report["impostor_count"], 4)
            with self.assertRaises(ValueError):
                develop(out, {})
