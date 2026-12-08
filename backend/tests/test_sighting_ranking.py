import unittest

from backend.app.main import rank_distinct_sightings


class SightingRankingTests(unittest.TestCase):
    def test_suppresses_nearby_candidates_on_same_camera(self):
        rows = [
            {"timestamp": "00:00:10.000", "camera_id": "cam1", "fusion_score": 0.02, "frame": 10},
            {"timestamp": "00:00:18.000", "camera_id": "cam1", "fusion_score": 0.03, "frame": 18},
            {"timestamp": "00:00:15.000", "camera_id": "cam2", "fusion_score": 0.01, "frame": 15},
        ]
        result = rank_distinct_sightings(rows, 5)
        self.assertEqual([row["frame"] for row in result], [18, 15])

    def test_keeps_same_camera_candidates_outside_window(self):
        rows = [
            {"timestamp": "00:00:10.000", "camera_id": "cam1", "fusion_score": 0.03},
            {"timestamp": "00:01:00.000", "camera_id": "cam1", "fusion_score": 0.02},
        ]
        result = rank_distinct_sightings(rows, 5)
        self.assertEqual(len(result), 2)
        self.assertEqual([row["rank"] for row in result], [1, 2])

    def test_respects_top_k(self):
        rows = [
            {"timestamp": f"00:0{i}:00.000", "camera_id": f"cam{i}", "fusion_score": 0.01}
            for i in range(1, 6)
        ]
        self.assertEqual(len(rank_distinct_sightings(rows, 3)), 3)


if __name__ == "__main__":
    unittest.main()
