"""Privacy regression tests using only synthetic, non-biometric content."""
import importlib.util
import sys
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient


class PrivacyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.env = patch.dict(os.environ, {
            "MISSING_PERSON_DATA": cls.temp.name,
            "ADMIN_API_KEY": "test-only-key",
        })
        cls.env.start()
        # Isolate test-authentication fixtures from backend modules that another
        # test may have imported before the temporary data environment was set.
        spec = importlib.util.spec_from_file_location(
            "_trace_privacy_test_api", Path(__file__).resolve().parents[1] / "app" / "main.py"
        )
        cls.api = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.api
        spec.loader.exec_module(cls.api)
        cls.job_id = "a" * 32
        job_dir = cls.api.JOBS_ROOT / cls.job_id
        job_dir.mkdir()
        cls.api.write_job(job_dir, {
            "job_id": cls.job_id, "status": "failed",
            "query_path": "/secret/reference.jpg", "video_path": "/secret/video.mp4",
            "output_summary": "private process output",
            "error": "private stack trace",
            "chunks": [{"index": 0, "status": "failed", "error": "private detail"}],
        })
        (cls.api.RESULTS_ROOT / "fixture.txt").write_text("synthetic fixture")

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("_trace_privacy_test_api", None)
        cls.env.stop()
        cls.temp.cleanup()

    def setUp(self):
        self.client = TestClient(self.api.app, base_url="http://localhost")
        self.headers = {"X-Admin-Key": "test-only-key"}

    def tearDown(self):
        self.client.close()

    def test_artifacts_require_authentication(self):
        r = self.client.get("/artifacts/fixture.txt")
        self.assertEqual(r.status_code, 401)
        self.assertIn("no-store", r.headers["cache-control"])

    def test_login_and_logout_protect_evidence(self):
        login = self.client.post("/api/auth/verify", headers=self.headers)
        self.assertEqual(login.status_code, 200)
        self.assertIn("HttpOnly", login.headers["set-cookie"])
        self.assertIn("SameSite=strict", login.headers["set-cookie"])
        result = self.client.get("/artifacts/fixture.txt")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.text, "synthetic fixture")
        self.assertIn("no-store", result.headers["cache-control"])
        self.assertEqual(self.client.post("/api/auth/logout", headers=self.headers).status_code, 200)
        self.assertEqual(self.client.get("/artifacts/fixture.txt").status_code, 401)

    def test_search_availability_requires_auth_and_reports_unconfigured(self):
        url = "/api/search/availability"
        self.assertEqual(self.client.get(url).status_code, 401)
        with patch.dict(os.environ):
            os.environ.pop("MINIMUM_SIMILARITY", None)
            result = self.client.get(url, headers=self.headers)
        self.assertEqual(result.status_code, 200)
        self.assertFalse(result.json()["configured"])
        self.assertIn("Manual review", result.json()["message"])
        self.assertIn("no-store", result.headers["cache-control"])
        self.assertNotIn("minimum_similarity", result.json())

    def test_invalid_admin_key_does_not_issue_cookie(self):
        r = self.client.post("/api/auth/verify", headers={"X-Admin-Key": "wrong"})
        self.assertEqual(r.status_code, 401)
        self.assertNotIn("set-cookie", r.headers)

    def test_expired_or_tampered_cookie_is_rejected(self):
        payload = f"{int(time.time()) - 60}." + "a" * 32
        signature = self.api.sign_evidence_session(payload, "test-only-key")
        for token in (payload + "." + signature, self.api.issue_evidence_session("different-key")):
            r = self.client.get("/artifacts/fixture.txt", headers={"Cookie": f"{self.api.EVIDENCE_COOKIE}={token}"})
            self.assertEqual(r.status_code, 401)

    def test_job_status_does_not_disclose_internal_paths_or_logs(self):
        url = f"/api/jobs/{self.job_id}"
        self.assertEqual(self.client.get(url).status_code, 401)
        result = self.client.get(url, headers=self.headers)
        self.assertEqual(result.status_code, 200)
        for secret in ("/secret", "private process output", "private stack trace", "private detail"):
            self.assertNotIn(secret, result.text)
        self.assertEqual(result.json()["chunks"], [{"index": 0, "status": "failed"}])

    def test_https_evidence_cookie_is_secure(self):
        with TestClient(self.api.app, base_url="https://example.test") as client:
            result = client.post("/api/auth/verify", headers=self.headers)
            self.assertEqual(result.status_code, 200)
            self.assertIn("Secure", result.headers["set-cookie"])
            self.assertEqual(client.get("/artifacts/fixture.txt").status_code, 200)

    def test_non_loopback_http_login_rejected(self):
        with TestClient(self.api.app, base_url="http://example.test") as client:
            self.assertEqual(client.post("/api/auth/verify", headers=self.headers).status_code, 400)


if __name__ == "__main__":
    unittest.main()
