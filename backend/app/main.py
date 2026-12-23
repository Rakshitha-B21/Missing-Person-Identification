
from __future__ import annotations

import hashlib
import hmac
import math
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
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
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse


ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    os.getenv("MISSING_PERSON_DATA", ROOT / "backend" / "data")
).resolve()

JOBS_ROOT = DATA_ROOT / "jobs"
RESULTS_ROOT = DATA_ROOT / "results"

SCRIPT = ROOT / "run_missing_person_search.py"

DEFAULT_CHECKPOINTS = [
    ROOT / "checkpoints" / "resnet50_epoch67.pth",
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


# Evidence authorization is separate from the API key used by JSON endpoints.
# A signed, short-lived, HTTP-only cookie allows browser media elements to
# authenticate without embedding the administrator key in a URL.
EVIDENCE_COOKIE = "trace_evidence_session"
EVIDENCE_TTL_SECONDS = 3600


def sign_evidence_session(payload: str, key: str) -> str:
    return hmac.new(
        key.encode("utf-8"),
        ("trace-evidence-v1:" + payload).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def issue_evidence_session(key: str) -> str:
    payload = f"{int(time.time()) + EVIDENCE_TTL_SECONDS}.{secrets.token_hex(16)}"
    return payload + "." + sign_evidence_session(payload, key)


def valid_evidence_session(token: str, key: str) -> bool:
    try:
        expires, nonce, signature = token.split(".")
        if not re.fullmatch(r"[0-9]{1,12}", expires):
            return False
        if not re.fullmatch(r"[0-9a-f]{32}", nonce):
            return False
        if not re.fullmatch(r"[0-9a-f]{64}", signature):
            return False
        if int(expires) <= int(time.time()):
            return False
        return secrets.compare_digest(
            signature, sign_evidence_session(f"{expires}.{nonce}", key)
        )
    except (ValueError, TypeError):
        return False


@app.middleware("http")
async def protect_evidence(request: Request, call_next):
    path = request.url.path
    protected = path == "/artifacts" or path.startswith("/artifacts/")
    if not protected:
        return await call_next(request)
    configured_key = os.getenv("ADMIN_API_KEY")
    token = request.cookies.get(EVIDENCE_COOKIE, "")
    if not configured_key or not valid_evidence_session(token, configured_key):
        response = JSONResponse({"detail": "Evidence access requires an active admin session."}, status_code=401)
    else:
        response = await call_next(request)
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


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
    ) or DEFAULT_CHECKPOINTS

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


def review_outcome(chunks):
    if not chunks or any(part["status"] != "completed" for part in chunks):
        return "incomplete"
    if any(part["candidates"] for part in chunks):
        return "review"
    return "not_found" if any(part["usable"] for part in chunks) else "no_faces"


def minimum_similarity():
    try:
        value = float(os.environ["MINIMUM_SIMILARITY"])
        if 0 < value <= 1:
            return value
    except (KeyError, ValueError):
        pass
    raise HTTPException(503, "Experimental search is unavailable without a valid similarity configuration. Manual review is available.")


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
        total_chunks = max(1, math.ceil(duration / chunk_seconds))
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
            chunk_results = result_dir / f"segment_{index:05d}_{uuid.uuid4().hex}"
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
            command = [
                sys.executable, str(SCRIPT), "--query-image", str(query_path),
                "--input-mode", "detect", "--minimum-similarity", str(job["minimum_similarity"]),
                "--video", str(segment_path), "--checkpoint", str(checkpoint),
                "--top-k", str(job["top_k"]), "--frame-interval",
                str(job["frame_interval"]), "--results-dir", str(chunk_results),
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
            report = json.loads((chunk_results / "review.json").read_text(encoding="utf-8"))
            if report["sampled"] < 1:
                raise ValueError("No frames sampled")
            item.update(usable=report["usable"], sampled=report["sampled"])
            for row in report["records"]:
                relative = timestamp_seconds(row["timestamp"])
                if relative is None or not job["minimum_similarity"] <= row["similarity"] <= 1.000001:
                    raise ValueError("Invalid review record")
                prefix = f"/artifacts/{job_id}/{chunk_results.name}/"
                candidates.append(dict(frame=row["frame"], segment=index + 1,
                    timestamp=format_timestamp(start + relative), similarity=row["similarity"],
                    crop_url=prefix + row["crop"], frame_url=prefix + row["original"]))
            item.update(status="completed", candidates=candidates, error=None)
            job["completed_chunks"] = sum(x["status"] == "completed" for x in chunks)
            job["chunks"] = chunks
            job["candidates"] = sorted(
                [candidate for part in chunks for candidate in part.get("candidates", [])],
                key=lambda candidate: candidate["similarity"], reverse=True,
            )[:int(job["top_k"])]
            job["output_summary"] = "\n".join(all_logs)[-16000:]
            write_job(job_dir, job)

        annotated = []
        for folder in sorted(result_dir.glob("segment_*")):
            file = folder / "annotated_video.mp4"
            if file.is_file():
                annotated.append("/artifacts/" + file.resolve().relative_to(RESULTS_ROOT).as_posix())
        job.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat(),
                   candidates=sorted([candidate for part in chunks for candidate in part.get("candidates", [])],
                                     key=lambda candidate: candidate["similarity"], reverse=True)[:int(job["top_k"])],
                   annotated_video_url=annotated[0] if annotated else None,
                   annotated_video_urls=annotated, output_summary="\n".join(all_logs)[-16000:],
                   results_available=result_dir.is_dir())
        job["outcome"] = review_outcome(chunks)
        for rank, candidate in enumerate(job["candidates"], 1):
            candidate["rank"] = rank
    except Exception as exc:
        job.update(status="failed", error=str(exc))
    write_job(job_dir, job)
    ACTIVE_JOBS.discard(job_id)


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
def verify_admin(request: Request, response: Response) -> dict[str, str]:
    # HTTPS is required outside loopback development.
    if request.url.scheme != "https" and request.url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise HTTPException(status_code=400, detail="HTTPS is required for evidence access.")
    key = os.environ["ADMIN_API_KEY"]
    response.set_cookie(
        EVIDENCE_COOKIE,
        issue_evidence_session(key),
        max_age=EVIDENCE_TTL_SECONDS,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
        path="/artifacts",
    )
    response.headers["Cache-Control"] = "no-store"
    return {
        "status": "authenticated",
    }


@app.post("/api/auth/logout", dependencies=[Depends(require_admin)])
def logout_admin(response: Response) -> dict[str, str]:
    response.delete_cookie(EVIDENCE_COOKIE, path="/artifacts", httponly=True, samesite="strict")
    response.headers["Cache-Control"] = "no-store"
    return {"status": "signed_out"}


@app.get("/api/search/availability", dependencies=[Depends(require_admin)])
def search_availability(response: Response) -> dict[str, Any]:
    """Check configuration without receiving media or running a model."""
    response.headers["Cache-Control"] = "private, no-store"
    try:
        minimum_similarity()
    except HTTPException:
        return {
            "configured": False,
            "message": "No validated similarity configuration is set. Open Manual review to inspect a recording without uploading it.",
        }
    return {
        "configured": True,
        "message": "A similarity setting is present. Its validity for identification has not been established by this check.",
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
    chunk_minutes: int = Query(default=10, ge=1, le=60),
) -> dict[str, str]:

    if not SCRIPT.is_file():
        raise HTTPException(
            status_code=500,
            detail="Search engine script is missing from the repository.",
        )

    threshold = minimum_similarity()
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
            "minimum_similarity": threshold,
            "top_k": top_k,
            "frame_interval": frame_interval,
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
    if "minimum_similarity" not in job:
        raise HTTPException(409, "Start a new search for this older job.")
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
def get_job(job_id: str, response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "private, no-store"
    # Do not expose file paths or unfiltered process stdout/stderr to clients.
    record = read_job(job_id)
    allowed = {
        "outcome", "minimum_similarity", "job_id", "status", "created_at", "started_at", "completed_at",
        "top_k", "frame_interval", "chunk_seconds", "query_image_bytes",
        "video_bytes", "duration_seconds", "total_chunks", "completed_chunks",
        "current_chunk", "current_chunk_start", "note", "candidates",
        "annotated_video_url", "annotated_video_urls", "results_available",
    }
    public = {key: value for key, value in record.items() if key in allowed}
    if record.get("error"):
        public["error"] = "Processing did not complete. Contact the administrator for details."
    public["chunks"] = [
        {key: value for key, value in chunk.items() if key in {"index", "status"}}
        for chunk in record.get("chunks", [])
    ]
    return public

# Keep new search dependencies off the manual-review startup path.
if __package__:
    from .automatic import routes as automatic_routes
else:
    from backend.app.automatic import routes as automatic_routes
app.include_router(automatic_routes(sys.modules[__name__]))
