"""Browser integration smoke test with synthetic video and isolated servers.

Run from the repository root with Python Playwright, Chromium, FFmpeg,
backend Python dependencies, and frontend npm dependencies installed.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
KEY = "synthetic-local-test-key"
FRONTEND_PORT = 5174
API_PORT = 8014


def wait_for(url, process):
    for _ in range(80):
        if process.poll() is not None:
            raise RuntimeError(f"Server stopped: {url}")
        try:
            with urlopen(url, timeout=1) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(f"Server did not start: {url}")


with tempfile.TemporaryDirectory() as temp:
    scratch = Path(temp)
    clip = scratch / "synthetic.webm"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi",
        "-i", "testsrc2=size=320x180:rate=15",
        "-t", "12", "-c:v", "libvpx-vp9", "-an", str(clip),
    ], check=True)
    with (scratch / "api.log").open("w") as api_log, (scratch / "frontend.log").open("w") as ui_log:
        api = subprocess.Popen([
            sys.executable, "-m", "uvicorn", "backend.app.main:app",
            "--host", "127.0.0.1", "--port", str(API_PORT),
        ], cwd=ROOT, env={**{k: v for k, v in os.environ.items() if k != "MINIMUM_SIMILARITY"}, "ADMIN_API_KEY": KEY,
                          "MISSING_PERSON_DATA": str(scratch / "backend-data")},
            stdout=api_log, stderr=subprocess.STDOUT)
        ui = subprocess.Popen([
            "node", str(ROOT / "frontend" / "node_modules" / "vite" / "bin" / "vite.js"),
            "--host", "127.0.0.1", "--port", str(FRONTEND_PORT), "--strictPort",
        ], cwd=ROOT / "frontend", env={**os.environ,
              "VITE_API_URL": f"http://localhost:{API_PORT}"},
              stdout=ui_log, stderr=subprocess.STDOUT)
        try:
            wait_for(f"http://localhost:{API_PORT}/api/health", api)
            wait_for(f"http://localhost:{FRONTEND_PORT}", ui)
            with sync_playwright() as playwright:
                executable = os.environ.get("CHROMIUM_PATH") or shutil.which("chromium")
                browser = playwright.chromium.launch(
                    headless=True, **({"executable_path": executable} if executable else {})
                )
                page = browser.new_page(accept_downloads=True, viewport={"width": 1280, "height": 900})
                requests = []
                page.on("request", lambda request: requests.append((request.method, request.url)))
                page.goto(f"http://localhost:{FRONTEND_PORT}")
                page.get_by_placeholder("Enter access key").fill(KEY)
                page.get_by_role("button", name="Authenticate").click()
                page.get_by_role("heading", name="Review footage.").wait_for()
                page.get_by_role("button", name="Experimental search").click()
                page.get_by_role("heading", name="Experimental search unavailable").wait_for()
                assert not page.get_by_text("Reference photograph", exact=True).is_visible()
                page.get_by_role("button", name="Open Manual Review").click()
                page.get_by_label("Open local video", exact=True).set_input_files(str(clip))
                page.get_by_role("button", name="Bookmark frame").wait_for()
                page.wait_for_function("document.querySelector('.manual-review video').readyState >= 2")
                page.get_by_role("button", name="Mark review complete").click()
                with page.expect_download() as download:
                    page.get_by_role("button", name="Download notes").click()
                empty_report = json.loads(download.value.path().read_text())
                assert empty_report["notes"] == []
                assert empty_report["recordings"][0]["review_status"] == "reviewer_marked_complete"
                assert empty_report["recordings"][0]["bookmarked_frames"] == 0
                page.get_by_role("button", name="Reopen review").click()
                page.get_by_role("button", name="5s forward").click()
                page.wait_for_function("document.querySelector('.manual-review video').currentTime >= 4.9 && !document.querySelector('.manual-review video').seeking")
                page.get_by_role("button", name="Bookmark frame").click()
                page.get_by_role("img", name="Bookmarked frame at", exact=False).wait_for()
                page.get_by_role("textbox", name="Observation at", exact=False).fill("Synthetic test pattern")
                with page.expect_download() as download:
                    page.get_by_role("link", name="Image", exact=True).click()
                assert download.value.path().stat().st_size > 0
                with page.expect_download() as download:
                    page.get_by_role("button", name="Download notes").click()
                report = json.loads(download.value.path().read_text())
                assert report["notes"][0]["note"] == "Synthetic test pattern"
                assert abs(report["notes"][0]["elapsed_seconds"] - 5) < 0.2
                page.get_by_role("button", name="Mark review complete").click()
                page.get_by_role("heading", name="Review marked complete").wait_for()
                page.get_by_role("button", name="Experimental search").click()
                page.get_by_role("button", name="Manual review", exact=True).click()
                assert page.get_by_role("textbox", name="Observation at", exact=False).input_value() == "Synthetic test pattern"
                assert not any("/api/search/video" in url or "/api/jobs" in url for _, url in requests)
                assert not any("synthetic.webm" in url for _, url in requests)
                if os.environ.get("TRACE_TEST_SCREENSHOT"):
                    page.screenshot(path=os.environ["TRACE_TEST_SCREENSHOT"], full_page=True)
                page.set_viewport_size({"width": 390, "height": 844})
                assert page.get_by_role("button", name="Sign out").is_visible()
                page.get_by_role("button", name="Sign out").click()
                page.get_by_placeholder("Enter access key").fill(KEY)
                page.get_by_role("button", name="Authenticate").click()
                page.get_by_role("heading", name="Review footage.").wait_for()
                assert page.get_by_text("0 / 100 saved in this session").is_visible()
                browser.close()
            print("PASS: login, local playback, seek, frame capture, notes, image/JSON downloads, completion state, tab persistence, no search upload, sign-out cleanup.")
        finally:
            for process in (ui, api):
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
