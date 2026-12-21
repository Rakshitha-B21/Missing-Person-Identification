import os
import unittest
from unittest.mock import patch
from backend.app.main import review_outcome, minimum_similarity, HTTPException


class ReviewTests(unittest.TestCase):
    def test_review_states(self):
        part = dict(status="completed", usable=0, candidates=[])
        self.assertEqual(review_outcome([]), "incomplete")
        self.assertEqual(review_outcome([part]), "no_faces")
        part["usable"] = 2
        self.assertEqual(review_outcome([part]), "not_found")
        part["candidates"] = [{"frame": 1}]
        self.assertEqual(review_outcome([part]), "review")
        self.assertEqual(review_outcome([part, dict(status="failed")]), "incomplete")

    def test_invalid_threshold(self):
        for value in ["", "0", "nan", "1.01"]:
            with patch.dict(os.environ, MINIMUM_SIMILARITY=value):
                with self.assertRaises(HTTPException):
                    minimum_similarity()
