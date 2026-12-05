
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    os.getenv("MISSING_PERSON_DATA", ROOT / "backend" / "data")
).resolve()

JOBS_ROOT = DATA_ROOT / "jobs"
RESULTS_ROOT = DATA_ROOT / "results"

SCRIPT = ROOT / "run_missing_person_search.py"

DEFAULT_CHECKPOINTS = [
    ROOT / "checkpoints" / "latest_resnet50_epoch.pth",
    ROOT / "resnet15" / "checkpoints" / "resnet50_best_model.pth",
]

MAX_IMAGE_BYTES = int(
    os.getenv("MAX_QUERY_IMAGE_BYTES", 20 * 1024 * 1024)
)

MAX_VIDEO_BYTES = int(
    os.getenv("MAX_CCTV_VIDEO_BYTES", 200 * 1024 * 1024 * 1024)
)

CHUNK_BYTES = 1024 * 1024


# Create required directories
for directory in (JOBS_ROOT, RESULTS_ROOT):
    directory.mkdir(parents=True, exist_ok=True)


# Initialize FastAPI
app = FastAPI(
    title="Find Person API",
    version="0.1.0",
    description="Private, human-reviewed missing-person candidate search API.",
)


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Serve search result files
app.mount(
    "/artifacts",
    StaticFiles(directory=str(RESULTS_ROOT)),
    name="artifacts",
)


# Admin authentication
def require_admin(
    x_admin_key: str | None = Header(default=None),
) -> None:

    configured_key = os.getenv("ADMIN_API_KEY")

    if not configured_key:
        raise HTTPException(
            status_code=503,
            detail="Admin access is not configured. Set ADMIN_API_KEY before starting the API.",
        )

    if (
        not x_admin_key
        or not secrets.compare_digest(x_admin_key, configured_key)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid admin credentials.",
        )


# Save job information
def write_job(
    job_dir: Path,
    payload: dict[str, Any],
) -> None:

    temporary = job_dir / "job.json.tmp"

    temporary.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    temporary.replace(job_dir / "job.json")


# Read job information
def read_job(job_id: str) -> dict[str, Any]:

    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(
            status_code=404,
            detail="Job not found.",
        )

    job_file = JOBS_ROOT / job_id / "job.json"

    if not job_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Job not found.",
        )

    return json.loads(
        job_file.read_text(encoding="utf-8")
    )


# Save uploaded files
async def save_upload(
    upload: UploadFile,
    destination: Path,
    allowed: set[str],
    limit: int,
) -> int:

    suffix = Path(upload.filename or "").suffix.lower()

    if suffix not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {suffix or 'unknown'}",
        )

    total = 0

    try:
        with destination.open("wb") as output:

            while chunk := await upload.read(CHUNK_BYTES):

                total += len(chunk)

                if total > limit:
                    raise HTTPException(
                        status_code=413,
                        detail="Uploaded file exceeds the configured size limit.",
                    )

                output.write(chunk)

    except Exception:
        destination.unlink(missing_ok=True)
        raise

    finally:
        await upload.close()

    if total == 0:
        destination.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    return total


# Locate trained ResNet50 checkpoint
def choose_checkpoint() -> Path:

    configured = os.getenv("MISSING_PERSON_CHECKPOINT")

    candidates = (
        [Path(configured).expanduser()]
        if configured
        else []
    ) + DEFAULT_CHECKPOINTS

    for candidate in candidates:

        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "ResNet50 checkpoint not found. Set MISSING_PERSON_CHECKPOINT to your trained .pth file."
    )


# Process CCTV video
def run_video_job(
    job_id: str,
    query_path: Path,
    video_path: Path,
    top_k: int,
    frame_interval: int,
) -> None:

    job_dir = JOBS_ROOT / job_id
    result_dir = RESULTS_ROOT / job_id

    job = read_job(job_id)

    job.update(
        status="processing",
        started_at=datetime.now(timezone.utc).isoformat(),
    )

    write_job(job_dir, job)

    try:

        checkpoint = choose_checkpoint()

        command = [
            sys.executable,
            str(SCRIPT),
            "--query-image",
            str(query_path),
            "--video",
            str(video_path),
            "--checkpoint",
            str(checkpoint),
            "--top-k",
            str(top_k),
            "--frame-interval",
            str(frame_interval),
            "--results-dir",
            str(result_dir),
        ]

        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

        output = (
            completed.stdout or ""
        ) + "\n" + (
            completed.stderr or ""
        )

        candidates = []

        pattern = re.compile(
            r"^(\d+)\. frame=(\d+) timestamp=([^ ]+) similarity=([0-9.]+) crop=(.+)$",
            re.MULTILINE,
        )

        for match in pattern.finditer(output):

            crop_path = Path(match.group(5).strip())

            try:
                crop_url = (
                    "/artifacts/"
                    + crop_path.resolve()
                    .relative_to(RESULTS_ROOT)
                    .as_posix()
                )

            except ValueError:
                crop_url = None

            candidates.append({
                "rank": int(match.group(1)),
                "frame": int(match.group(2)),
                "timestamp": match.group(3),
                "similarity": float(match.group(4)),
                "crop_url": crop_url,
            })

        if completed.returncode != 0:
            raise RuntimeError(
                output[-12000:] or "Video search failed."
            )

        job.update(
            status="completed",
            completed_at=datetime.now(timezone.utc).isoformat(),
            candidates=candidates,
            output_summary=output[-12000:],
            annotated_video_url=(
                f"/artifacts/{job_id}/annotated_video.mp4"
                if (result_dir / "annotated_video.mp4").is_file()
                else None
            ),
            results_available=result_dir.is_dir(),
        )

    except Exception as exc:

        job.update(
            status="failed",
            error=str(exc),
        )

    write_job(job_dir, job)


# Health check
@app.get("/api/health")
def health() -> dict[str, str]:

    return {
        "status": "ok",
        "service": "find-person-api",
    }


# Admin login verification
@app.post(
    "/api/auth/verify",
    dependencies=[Depends(require_admin)],
)
def verify_admin() -> dict[str, str]:

    return {
        "status": "authenticated",
    }


# Start a video search
@app.post(
    "/api/search/video",
    dependencies=[Depends(require_admin)],
)
async def create_video_search(
    background_tasks: BackgroundTasks,
    query_image: UploadFile = File(...),
    video: UploadFile = File(...),
    top_k: int = Query(default=5, ge=5, le=10),
    frame_interval: int = Query(default=30, ge=1, le=300),
) -> dict[str, str]:

    if not SCRIPT.is_file():
        raise HTTPException(
            status_code=500,
            detail="Search engine script is missing from the repository.",
        )

    job_id = uuid.uuid4().hex

    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=False)

    query_path = job_dir / (
        "query"
        + Path(query_image.filename or "query.jpg").suffix.lower()
    )

    video_path = job_dir / (
        "recording"
        + Path(video.filename or "recording.mp4").suffix.lower()
    )

    try:

        image_size = await save_upload(
            query_image,
            query_path,
            {".jpg", ".jpeg", ".png"},
            MAX_IMAGE_BYTES,
        )

        video_size = await save_upload(
            video,
            video_path,
            {".mp4", ".avi", ".mov", ".mkv", ".m4v"},
            MAX_VIDEO_BYTES,
        )

        payload = {
            "job_id": job_id,
            "status": "queued",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "top_k": top_k,
            "frame_interval": frame_interval,
            "query_image_bytes": image_size,
            "video_bytes": video_size,
            "candidates": [],
            "note": (
                "Similarity ranks candidates for human review; "
                "it does not confirm identity."
            ),
        }

        write_job(job_dir, payload)

        background_tasks.add_task(
            run_video_job,
            job_id,
            query_path,
            video_path,
            top_k,
            frame_interval,
        )

        return {
            "job_id": job_id,
            "status": "queued",
        }

    except Exception:

        for item in job_dir.iterdir():

            if item.is_file():
                item.unlink(missing_ok=True)

        raise


# Get search job status
@app.get(
    "/api/jobs/{job_id}",
    dependencies=[Depends(require_admin)],
)
def get_job(job_id: str) -> dict[str, Any]:

    return read_job(job_id)
