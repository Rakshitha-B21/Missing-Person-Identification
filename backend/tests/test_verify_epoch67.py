import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from backend.app.verify_epoch67 import develop, evaluate, pairs, unit


class PairTests(unittest.TestCase):
    def test_disjoint_pairs_and_rates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, ids in [('gallery', [1, 2]), ('mated_probe', [1, 2]), ('unmated_probe', [3])]:
                (root / (name + '_filenames.txt')).write_text(''.join(f'{i}_cam1.jpg\n' for i in ids))
                np.save(root / (name + '_features.npy'), np.eye(4, 512)[ids])
            threshold, exclude = develop(root)
            self.assertEqual(exclude, {1, 2, 3})
            exclude.add(4)
            for key, rows in [('positive_pairs_names', [(1, 1), (5, 5)]),
                              ('negative_pairs_names', [(4, 5), (5, 6)])]:
                values = np.array([[f'{a}_1.jpg', f'{b}_2.jpg'] for a, b in rows], dtype=object)
                savemat(root / (key + '.mat'), {key: values})
            selected = pairs(root, exclude)
            self.assertEqual(selected['positive'], [('5_1.jpg', '5_2.jpg')])
            self.assertEqual(selected['negative'], [('5_1.jpg', '6_2.jpg')])
            vectors = {'5_1.jpg': np.array([1., 0.]), '5_2.jpg': np.array([1., 0.]),
                       '6_2.jpg': np.array([0., 1.])}
            report = evaluate(selected, vectors, threshold)
            self.assertEqual(report['genuine_accept_rate'], 1)
            self.assertEqual(report['false_accept_rate'], 0)
            vectors['6_2.jpg'] = vectors['5_1.jpg']
            self.assertEqual(evaluate(selected, vectors, threshold)['accepted_negative'], 1)

    def test_anonymous_unmated_probe(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("gallery", "mated_probe"):
                (root / f"{split}_filenames.txt").write_text("1_cam1.jpg\n2_cam2.jpg")
                np.save(root / f"{split}_features.npy", np.eye(2, 512))
            (root / "unmated_probe_filenames.txt").write_text("distractors_10022.jpg\n3_cam1.jpg")
            vectors = np.eye(4, 512)[2:]
            vectors[0, :3] = [.6, .8, 0]
            np.save(root / "unmated_probe_features.npy", vectors)
            threshold, excluded = develop(root)
            self.assertAlmostEqual(threshold, .800001)
            self.assertEqual(excluded, {1, 2, 3})
            (root / "gallery_filenames.txt").write_text("distractors_10022.jpg\n2_cam2.jpg")
            with self.assertRaises(ValueError):
                develop(root)

    def test_rate_limits(self):
        from backend.app.verify_epoch67 import compare_rates
        rates = compare_rates(np.array([.8, .4]), np.array([.6] * 1000))
        for row in rates:
            self.assertLessEqual(row["false"], row["limit"])
            self.assertEqual(row["genuine"], .5)

    def test_invalid_embeddings(self):
        with self.assertRaises(ValueError):
            unit(np.zeros((2, 512)))
