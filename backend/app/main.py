
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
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
    ROOT / "checkpoints" / "resnet50_epoch67.pth",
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
ACTIVE_JOBS: set[str] = set()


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


# Process long CCTV recordings in resumable segments
def video_duration(path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(probe.stdout.strip())


def timestamp_seconds(value: str) -> float | None:
    try:
        parts = [float(x) for x in value.split(":")]
        total = 0.0
        for part in parts:
            total = total * 60 + part
        return total
    except (TypeError, ValueError):
        return None


def format_timestamp(value: float) -> str:
    hours = int(value // 3600)
    minutes = int((value % 3600) // 60)
    seconds = value % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"


def video_frame_rate(path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    numerator, denominator = probe.stdout.strip().split("/", 1)
    rate = float(numerator) / float(denominator)
    if rate <= 0:
        raise ValueError("Could not determine the CCTV video's frame rate.")
    return rate


def run_video_job(job_id: str, resume: bool = False) -> None:
    ACTIVE_JOBS.add(job_id)
    job_dir = JOBS_ROOT / job_id
    result_dir = RESULTS_ROOT / job_id
    job = read_job(job_id)
    query_path = Path(job["query_path"])
    video_path = Path(job["video_path"])
    chunk_seconds = int(job.get("chunk_seconds", 600))
    job.update(status="processing", error=None,
               started_at=datetime.now(timezone.utc).isoformat())
    write_job(job_dir, job)

    try:
        if not query_path.is_file() or not video_path.is_file():
            raise FileNotFoundError("Original query image or CCTV video is missing.")
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            raise RuntimeError("FFmpeg and FFprobe are required for large-video processing. Install FFmpeg and add it to PATH.")
        checkpoint = choose_checkpoint()
        duration = video_duration(video_path)
        source_fps = video_frame_rate(video_path)
        total_chunks = max(1, int((duration + chunk_seconds - 1) // chunk_seconds))
        chunks = job.get("chunks") or [
            {"index": i, "start_seconds": i * chunk_seconds,
             "duration_seconds": min(chunk_seconds, duration - i * chunk_seconds),
             "status": "pending", "candidates": []}
            for i in range(total_chunks)
        ]
        job.update(duration_seconds=duration, total_chunks=total_chunks,
                   chunks=chunks, completed_chunks=sum(x["status"] == "completed" for x in chunks))
        write_job(job_dir, job)
        all_logs = []
        for item in chunks:
            if item["status"] == "completed":
                continue
            index = item["index"]
            start = item["start_seconds"]
            segment_duration = item["duration_seconds"]
            chunk_dir = job_dir / "segments"
            chunk_dir.mkdir(exist_ok=True)
            segment_path = chunk_dir / f"segment_{index:05d}.mp4"
            chunk_results = result_dir / f"segment_{index:05d}"
            # Preserve partial results from failed attempts; retry in a fresh folder.
            if chunk_results.exists():
                chunk_results = result_dir / (
                    f"segment_{index:05d}_retry_{uuid.uuid4().hex[:8]}"
                )
            item["status"] = "processing"
            job.update(current_chunk=index + 1, current_chunk_start=format_timestamp(start))
            write_job(job_dir, job)
            if not segment_path.is_file():
                subprocess.run(
                    ["ffmpeg", "-y", "-ss", str(start), "-i", str(video_path),
                     "-t", str(segment_duration), "-map", "0:v:0", "-map", "0:a?",
                     "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                     "-c:a", "aac", "-movflags", "+faststart", str(segment_path)],
                    capture_output=True, text=True, check=True,
                )
            camera_id = re.sub(
                r"[^A-Za-z0-9_-]+", "_", video_path.stem
            ).strip("_") or f"camera_{index + 1}"
            command = [
                sys.executable, str(SCRIPT), "--query-image", str(query_path),
                "--video", str(segment_path), "--checkpoint", str(checkpoint),
                "--input-mode", "detect", "--camera-id", camera_id,
                "--top-k", str(job["top_k"]), "--sample-seconds",
                str(job.get("sample_seconds", 60)), "--results-dir", str(chunk_results),
            ]
            completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                                       text=True, encoding="utf-8", errors="replace")
            output = (completed.stdout or "") + "\n" + (completed.stderr or "")
            all_logs.append(f"SEGMENT {index + 1}/{total_chunks}\n{output[-5000:]}")
            if completed.returncode != 0:
                item["status"] = "failed"
                item["error"] = output[-4000:]
                job["output_summary"] = "\n".join(all_logs)[-16000:]
                write_job(job_dir, job)
                raise RuntimeError(f"Segment {index + 1} failed: {output[-1500:]}")
            candidates = []
            pattern = re.compile(
                r"^(\d+)\. frame=(\d+) timestamp=([^ ]+) "
                r"similarity=([0-9.]+) arcface_similarity=([0-9.]+) "
                r"fusion_score=([0-9.]+) camera_id=([^ ]+) crop=(.+)$",
                re.MULTILINE,
            )
            for match in pattern.finditer(output):
                relative = timestamp_seconds(match.group(3))
                crop_path = Path(match.group(8).strip())
                try:
                    crop_url = "/artifacts/" + crop_path.resolve().relative_to(RESULTS_ROOT).as_posix()
                except ValueError:
                    crop_url = None
                candidates.append({
                    "rank": int(match.group(1)),
                    "frame": int(match.group(2)) + int(round(start * source_fps)),
                    "timestamp": format_timestamp(start + relative) if relative is not None else match.group(3),
                    "similarity": float(match.group(4)),
                    "arcface_similarity": float(match.group(5)),
                    "fusion_score": float(match.group(6)),
                    "camera_id": match.group(7),
                    "crop_url": crop_url,
                    "segment": index + 1,
                })
            item.update(
                status="completed",
                candidates=candidates,
                results_dir=str(chunk_results.relative_to(RESULTS_ROOT)),
                error=None,
            )
            job["completed_chunks"] = sum(x["status"] == "completed" for x in chunks)
            job["chunks"] = chunks
            job["candidates"] = rank_distinct_sightings(
                [candidate for part in chunks for candidate in part.get("candidates", [])],
                int(job["top_k"]),
            )
            job["output_summary"] = "\n".join(all_logs)[-16000:]
            write_job(job_dir, job)

        annotated = []
        for folder in sorted(result_dir.glob("segment_*")):
            file = folder / "annotated_video.mp4"
            if file.is_file():
                annotated.append("/artifacts/" + file.resolve().relative_to(RESULTS_ROOT).as_posix())
        job.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat(),
                   candidates=rank_distinct_sightings(
                       [candidate for part in chunks for candidate in part.get("candidates", [])],
                       int(job["top_k"]),
                   ),
                   annotated_video_url=annotated[0] if annotated else None,
                   annotated_video_urls=annotated, output_summary="\n".join(all_logs)[-16000:],
                   results_available=result_dir.is_dir())
    except Exception as exc:
        job.update(status="failed", error=str(exc))
    write_job(job_dir, job)
    ACTIVE_JOBS.discard(job_id)


def rank_distinct_sightings(candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Rank fused results and suppress near-duplicate sightings on one camera.

    The 30-second window is a presentation heuristic, not persistent tracking.
    """
    ordered = sorted(candidates, key=lambda item: float(item.get("fusion_score", 0.0)), reverse=True)
    selected: list[dict[str, Any]] = []
    for candidate in ordered:
        seconds = timestamp_seconds(str(candidate.get("timestamp", "")))
        camera = str(candidate.get("camera_id", "unknown"))
        duplicate = False
        if seconds is not None:
            for existing in selected:
                if str(existing.get("camera_id", "unknown")) != camera:
                    continue
                other = timestamp_seconds(str(existing.get("timestamp", "")))
                if other is not None and abs(seconds - other) <= 30:
                    duplicate = True
                    break
        if duplicate:
            continue
        item = dict(candidate)
        item["rank"] = len(selected) + 1
        selected.append(item)
        if len(selected) >= top_k:
            break
    return selected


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
    frames_per_minute: int = Query(default=10, ge=1, le=15),
    chunk_minutes: int = Query(default=10, ge=1, le=60),
) -> dict[str, str]:

    if not SCRIPT.is_file():
        raise HTTPException(
            status_code=500,
            detail="Search engine script is missing from the repository.",
        )

    if frames_per_minute not in (1, 5, 10, 15):
        raise HTTPException(
            status_code=422,
            detail="frames_per_minute must be 1, 5, 10, or 15.",
        )

    sample_seconds = 60 // frames_per_minute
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
            "sample_seconds": sample_seconds,
            "frames_per_minute": frames_per_minute,
            "query_image_bytes": image_size,
            "video_bytes": video_size,
            "query_path": str(query_path),
            "video_path": str(video_path),
            "chunk_seconds": chunk_minutes * 60,
            "candidates": [],
            "note": (
                "Similarity ranks candidates for human review; "
                "it does not confirm identity."
            ),
        }

        write_job(job_dir, payload)

        background_tasks.add_task(run_video_job, job_id)

        return {
            "job_id": job_id,
            "status": "queued",
        }

    except Exception:

        for item in job_dir.iterdir():

            if item.is_file():
                item.unlink(missing_ok=True)

        raise


# Resume failed or interrupted search from unfinished segments
@app.post(
    "/api/jobs/{job_id}/resume",
    dependencies=[Depends(require_admin)],
)
def resume_job(job_id: str, background_tasks: BackgroundTasks) -> dict[str, str]:
    job = read_job(job_id)
    if job.get("status") == "processing" and job_id in ACTIVE_JOBS:
        raise HTTPException(status_code=409, detail="This job is already processing.")
    if job.get("status") == "completed":
        raise HTTPException(status_code=409, detail="This job is already completed.")
    job["status"] = "queued"
    write_job(JOBS_ROOT / job_id, job)
    background_tasks.add_task(run_video_job, job_id, True)
    return {"job_id": job_id, "status": "queued"}


# Get search job status
@app.get(
    "/api/jobs/{job_id}",
    dependencies=[Depends(require_admin)],
)
def get_job(job_id: str) -> dict[str, Any]:

    return read_job(job_id)
