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
    from PIL import Image
    photo = scratch / "query.png"
    Image.new("RGB", (80,80)).save(photo)
    fixture = """
import os, uvicorn, numpy as np
from pathlib import Path
from backend.app import automatic, main
automatic.ROOT = main.DATA_ROOT
file = main.DATA_ROOT / "checkpoints/resnet50_epoch67.pth"
file.parent.mkdir(parents=True, exist_ok=True)
file.write_bytes(b"test")
original = automatic.profile
automatic.profile = lambda *args: original(*args) if (main.DATA_ROOT / "sface-comparison.json").exists() else .85
def fake_encoder(*args):
    miss = (main.DATA_ROOT / "below").exists()
    return lambda image, reference=False: [(np.array([0.,1.] if miss and not reference else [1.,0.]), image)]
automatic.encoder = fake_encoder
uvicorn.run(main.app, host="127.0.0.1", port=8014)
"""
    with (scratch / "api.log").open("w") as api_log, (scratch / "frontend.log").open("w") as ui_log:
        api = subprocess.Popen([
            sys.executable, "-c", fixture,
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
                page.set_default_timeout(8000)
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
                assert not any("/api/automatic" in url for _,url in requests)
                pattern = "**/api/automatic/availability"
                page.route(pattern, lambda route: route.fulfill(status=409, json={"detail":"Pilot failed"}))
                page.get_by_role("button", name="Automatic Missing Person Detection").click()
                page.get_by_text("Pilot failed").wait_for()
                page.get_by_label("CCTV video", exact=True).set_input_files(str(clip))
                with page.expect_download() as preview:
                    page.get_by_role("button", name="Download unverified frame").click()
                assert Image.open(preview.value.path()).size == (320,180)
                assert not any(m == "POST" and "/api/automatic" in u for m,u in requests)
                page.unroute(pattern)
                page.get_by_role("button", name="Check configuration").click()
                page.get_by_label("Query image", exact=True).set_input_files(str(photo))
                page.get_by_label("CCTV video", exact=True).set_input_files(str(clip))
                assert page.get_by_label("Top frames").input_value() == "5"
                assert page.locator(".auto-detect select").input_value() == "2"
                (scratch / "backend-data/below").touch()
                page.get_by_role("button", name="Start Search").click()
                page.get_by_text("PERSON NOT FOUND · Sampled frames only").wait_for(timeout=12000)
                page.get_by_text("2 sampled frames (0 adaptive)", exact=False).wait_for()
                assert not page.locator(".auto-gallery article").count()
                (scratch / "backend-data/below").unlink()
                page.get_by_label("Top frames").fill("15")
                page.locator(".auto-detect select").select_option("120")
                page.get_by_role("button", name="Start Search").click()
                page.get_by_text("Potential match · Review required").wait_for(timeout=12000)
                page.get_by_text("Showing 15 of 24", exact=False).wait_for()
                page.get_by_role("link", name="Full frame").first.wait_for()
                with page.expect_download() as download:
                    page.locator("a[download^=frame-]").first.click()
                assert Image.open(download.value.path()).size == (320,180)
                page.get_by_role("button", name="Next", exact=True).click()
                page.get_by_text("00:00:06.000", exact=False).first.wait_for()
                page.once("dialog", lambda dialog: dialog.accept())
                page.get_by_role("button", name="Confirm sighting").first.click()
                page.get_by_text("PERSON FOUND", exact=False).wait_for()
                page.get_by_role("button", name="Manual review", exact=True).click()
                assert page.get_by_role("textbox", name="Observation at", exact=False).input_value()=="Synthetic test pattern"
                row = dict(cutoff=.5, genuine_accept_rate=.062, false_accept_rate=.00177)
                (scratch / "backend-data/sface-comparison.json").write_text(json.dumps({
                    "epoch67": {"usable": False, "pilot_only": [row]}}))
                page.get_by_role("button", name="Sign out").click()
                page.get_by_placeholder("Enter access key").fill(KEY)
                page.get_by_role("button", name="Authenticate").click()
                page.get_by_role("button", name="Automatic Missing Person Detection").click()
                page.get_by_text("Unverified candidate review").wait_for()
                page.get_by_label("Query image", exact=True).set_input_files(str(photo))
                page.get_by_label("CCTV video", exact=True).set_input_files(str(clip))
                search = page.get_by_role("button", name="Search for candidates")
                assert search.is_disabled()
                page.get_by_label("I understand these frames", exact=False).check()
                page.get_by_text("Scan options", exact=True).click()
                assert page.get_by_label("Fast scan", exact=False).is_checked()
                assert not page.get_by_label("Adaptive scan", exact=False).is_checked()
                search.click()
                page.get_by_text("Unverified candidate frames").wait_for(timeout=12000)
                page.get_by_text("Processing details").click()
                page.get_by_text("YuNet fast scan", exact=False).wait_for()
                assert page.get_by_role("button", name="Confirm sighting").count() == 0
                (scratch / "backend-data/below").touch()
                page.locator(".auto-detect select").select_option("60")
                page.get_by_label("Adaptive scan", exact=False).check()
                search.click()
                page.get_by_text("No Reliable Match Found").wait_for(timeout=20000)
                assert not page.locator(".auto-gallery article").count()
                assert not page.get_by_text("PERSON NOT FOUND",exact=False).count()
                assert page.get_by_role("button", name="Confirm sighting").count() == 0
                page.get_by_text("Processing details").click()
                with page.expect_download() as trace:
                    page.get_by_role("button", name="Download scan log").click()
                rows = [json.loads(line) for line in trace.value.path().read_text().splitlines()]
                assert len(rows) == 48 and len(set(row["frame"] for row in rows)) == 48
                assert all(row["faces"][0]["score"] == 0 for row in rows)
                browser.close()
            print("PASS: generated video, controlled embeddings, paging, download, confirmation, manual notes preserved")
        finally:
            for process in (ui, api):
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
