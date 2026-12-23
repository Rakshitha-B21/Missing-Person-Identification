"""Authenticated single-recording review jobs. Heavy dependencies load on demand."""
import json
import logging
import time
import os
import re
import shutil
import threading
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from .calibration import ROOT, digest
from .face_pipeline import InvalidMedia, Observations, cosine, encoder
from .recording import batches

log = logging.getLogger("uvicorn.error")
worker = threading.Lock()
instance = uuid.uuid4().hex
STORAGE_ERROR = ("Could not save the search. Check free space and folder permissions. "
                 "If the project is in OneDrive, pause sync briefly and retry.")


def retry_locked(operation, *args, **kwargs):
    # A scanner or sync client may briefly hold even a newly created .tmp file.
    for delay in (.025, .05, .1, .2, .4, .8):
        try:
            return operation(*args, **kwargs)
        except PermissionError:
            time.sleep(delay)
    return operation(*args, **kwargs)


def failure_message(exc, stage):
    if isinstance(exc, InvalidMedia):
        return str(exc)
    if isinstance(exc, PermissionError):
        return STORAGE_ERROR
    if isinstance(exc, ImportError):
        return "Missing model or video libraries. Install the automatic detection requirements."
    if type(exc).__module__.startswith("av."):
        return "The video decoder failed. Check the recording or export a new H.264 MP4."
    # Keep raw exception text, credentials and local paths out of API responses.
    return f"{stage} failed ({type(exc).__name__}). Check the Uvicorn terminal for details."


@lru_cache(maxsize=1)
def checkpoint_hash(path, size, modified):
    return digest(path)


def profile_file(base, checkpoint):
    if checkpoint.name == "resnet50_contrastive.pth":
        return base / "contrastive-cutoff.json"
    return base / ("metric-cutoff.json" if checkpoint.name == "resnet50_metric.pth" else "pilot-cutoff.json")


def profile(base, checkpoint):
    try:
        data = json.loads(profile_file(base, checkpoint).read_text(encoding="utf-8"))
        score = float(data["threshold"])
        stat = checkpoint.stat()
        if (0 < score <= 1 and data["accepted_negative"] == 0 and data["accepted_genuine"] > 0
                and data["sha256"] == checkpoint_hash(checkpoint, stat.st_size, stat.st_mtime_ns)):
            return score
    except (OSError, ValueError, TypeError, KeyError):
        pass
    if checkpoint.name == "resnet50_contrastive.pth":
        raise HTTPException(409, "No passing contrastive profile. Check contrastive-comparison.json.")
    if checkpoint.name == "resnet50_metric.pth":
        raise HTTPException(409, "No passing candidate profile. Run python -m backend.app.finetune --verify-only")
    for filename, label in (("sface-comparison.json", "epoch67"),
                            ("contrastive-comparison.json", "epoch67_saved_pilot"),
                            ("pilot-comparison.json", "epoch67_saved_pilot")):
        try:
            report = json.loads((base / filename).read_text(encoding="utf-8"))
            if report[label]["usable"] is False:
                raise HTTPException(409, "Epoch 67 failed the saved pilot check. No cutoff accepted a genuine match while rejecting all false matches. Repeating the same check will not enable search.")
        except (OSError, ValueError, TypeError, KeyError):
            continue
    raise HTTPException(409, "Epoch 67 requires a passing calibration profile. For a new pilot run python -m backend.app.verify_epoch67.")


def analyze(directory, video, encode, threshold, fpm, update, top_k=5, adaptive=False, exhaustive=False):
    from PIL import Image, ImageOps
    try:
        with Image.open(directory / "reference") as raw:
            if raw.format not in ("JPEG", "PNG", "WEBP") or raw.width * raw.height > 24000000:
                raise InvalidMedia("Please use a JPG, PNG or WebP under 24 megapixels.")
            image = ImageOps.exif_transpose(raw).convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise InvalidMedia("Invalid reference. Choose a readable JPG, PNG or WebP.") from exc
    query = encode(image, True)
    if len(query) != 1:
        raise InvalidMedia("No usable reference face. Choose a closer, clearer photograph.")
    ref = query[0][0]
    reference = query[0][2] if len(query[0]) > 2 else {}
    if reference.get("limited"):
        raise InvalidMedia("Could not align the reference face. Choose a clear, front-facing photograph.")
    image.save(directory / "query.jpg", quality=95)
    records = []
    counters = dict(samples=0, detected=0, rejected=0, usable=0, limited=0,
                    qualified=0, ambiguous=0, chunks=0, extra_samples=0)
    best_score = None
    temporal = getattr(encode, "temporal", False)
    if temporal:
        from .sface import SCREEN, verified_batches

    def compare(batch, extra):
        images = [frame.to_image() for _, _, frame in batch]
        if hasattr(encode, "batch"):
            groups = encode.batch(images, detail=extra or fpm <= 2)
        else:
            groups = []
            for image in images:
                rows = encode(image)
                groups.append(Observations(rows, len(rows), 0))
        result = []
        for (number, seconds, _), rgb, group in zip(batch, images, groups, strict=True):
            faces = []
            candidates = []
            context = []
            for row in group.rows:
                vector, face = row[:2]
                quality = row[2] if len(row) > 2 else {}
                score = cosine(ref, vector)
                limited = bool(quality.get("limited"))
                item = dict(quality, score=score, limited=limited,
                            qualifies=not limited and score >= threshold)
                faces.append(item)
                if temporal and item.get("aligned") and not limited and score >= SCREEN:
                    # Only the in-memory descriptor can be used as context.
                    context.append((item, None, None, vector))
                if item["qualifies"] or (temporal and limited and item.get("aligned")
                                         and score >= threshold):
                    candidates.append((item, face, rgb, vector))
            # Never break a tie between different people by picking a higher score.
            ambiguous = len(candidates) > 1
            if ambiguous:
                for item, *_ in candidates:
                    item["qualifies"] = False
            trace = dict(frame=number, seconds=seconds, detected=group.detected,
                         rejected=group.rejected, extra=extra, faces=faces, ambiguous=ambiguous)
            best = candidates[0] if len(candidates) == 1 else None
            if not candidates and len(context) == 1:
                best = context[0]
            result.append((trace, best))
        return result

    def grouped():
        timeline = sorted(records, key=lambda row: row["seconds"])
        groups = 0
        previous = None
        for item in timeline:
            if previous is None or item["seconds"] - previous > 1.5 * 60 / fpm:
                groups += 1
            item["group"] = groups
            previous = item["seconds"]
        return dict(frames=[row.copy() for row in records], groups=groups,
                    max_score=best_score, reference_quality=reference, **counters)

    with (directory / "samples.jsonl").open("w", encoding="utf-8") as audit:
        for extra in ((False,) if temporal else (False, True)):
            if extra and (not adaptive or counters["qualified"]):
                break
            stage = "Checking skipped timestamps" if extra else "Ranking sampled frames"
            update(stage=stage, pass_number=2 if extra else 1, **grouped())
            if temporal:
                chunks = verified_batches(video, fpm, compare, threshold, adaptive, exhaustive)
            else:
                chunks = batches(video, fpm, compare, extra, exhaustive=exhaustive, adaptive=adaptive)
            for batch, duration in chunks:
                retired = []
                for trace, best in batch:
                    audit.write(json.dumps(trace, allow_nan=False) + "\n")
                    number, seconds = trace["frame"], trace["seconds"]
                    counters["samples"] += 1
                    counters["extra_samples"] += int(trace["extra"])
                    counters["detected"] += trace["detected"]
                    counters["rejected"] += trace["rejected"]
                    counters["usable"] += len(trace["faces"])
                    counters["limited"] += sum(row["limited"] for row in trace["faces"])
                    counters["ambiguous"] += int(trace["ambiguous"])
                    for row in trace["faces"]:
                        if best_score is None or row["score"] > best_score:
                            best_score = row["score"]
                    if best is None:
                        continue
                    item, face, rgb, _ = best
                    score = item["score"]
                    counters["qualified"] += 1
                    if len(records) == top_k and (score, -seconds) <= (
                            records[-1]["score"], -records[-1]["seconds"]):
                        continue
                    rgb.save(directory / f"frame-{number}.png", compress_level=2)
                    face.save(directory / f"crop-{number}.jpg", quality=95)
                    records.append(dict(item, frame=number, seconds=seconds, extra=trace["extra"],
                                        comparisons=trace["faces"]))
                    records.sort(key=lambda row: (-row["score"], row["seconds"]))
                    if len(records) > top_k:
                        retired.append(records.pop()["frame"])
                audit.flush()
                counters["chunks"] += 1
                checking = temporal and not trace.get("probe")
                update(stage="Verifying nearby faces" if checking else stage,
                       seconds=seconds, duration=duration, pass_number=2 if trace["extra"] else 1,
                       **grouped())
                for number in retired:
                    for name in (f"frame-{number}.png", f"crop-{number}.jpg"):
                        try:
                            (directory / name).unlink(missing_ok=True)
                        except PermissionError:
                            log.warning("Frame still open during ranking: %s", name)
    if counters["qualified"]:
        outcome = "review"
    elif counters["ambiguous"]:
        outcome = "ambiguous"
    elif counters["usable"] == counters["limited"]:
        outcome = "no_faces"
    else:
        outcome = "not_found"
    # A sparse miss must never be presented as a video-wide negative.
    fully_checked = bool(temporal and exhaustive)
    if temporal and outcome == "not_found":
        if not fully_checked or best_score is None or best_score >= SCREEN:
            outcome = "no_candidates"
    return dict(outcome=outcome, fully_checked=fully_checked, **grouped())


def routes(api):
    base = api.DATA_ROOT / "automatic"
    router = APIRouter(prefix="/api/automatic", dependencies=[Depends(api.require_admin)])
    # Only queued or running jobs need live state. Polling and frame requests must
    # never open the destination of a concurrent Windows file replacement.
    live = {}
    live_lock = threading.Lock()

    def sface_config(allow_review):
        if not allow_review:
            raise HTTPException(409, "SFace requires unverified review acknowledgement.")
        return api.DATA_ROOT / "sface-2021dec.onnx", .5, {"engine": "sface"}

    def config(allow_review=False):
        choice = os.environ.get("AUTOMATIC_MODEL", "epoch67")
        if choice == "sface":
            return sface_config(allow_review)
        if choice not in {"epoch67", "metric", "contrastive"}:
            raise HTTPException(409, "AUTOMATIC_MODEL must be epoch67, metric, contrastive or sface.")
        path = ROOT / "checkpoints" / f"resnet50_{choice}.pth"
        try:
            return path, profile(api.DATA_ROOT, path), None
        except HTTPException as failure:
            if not allow_review or choice != "epoch67" or not path.is_file():
                raise
            # An independently checked pair cutoff can only inform unverified review.
            review = api.DATA_ROOT / "epoch67-review.json"
            if review.is_file():
                try:
                    data = json.loads(review.read_text(encoding="utf-8"))
                    stat = path.stat()
                    if (data["source"] == "epoch67-review-v1" and data["review_only"] is True
                            and data["sha256"] == checkpoint_hash(path, stat.st_size, stat.st_mtime_ns)
                            and data["development"]["limit"] in (.0001, .001, .01)
                            and 0 <= data["false_accept_rate"] <= data["development"]["limit"]
                            and 0 < data["genuine_accept_rate"] <= 1 and 0 < data["threshold"] <= 1
                            and min(data["heldout_negative"], data["heldout_genuine"]) >= 1000):
                        return path, data["threshold"], data
                except (OSError, KeyError, TypeError, ValueError):
                    pass
                raise HTTPException(409, "Review profile does not match the selected checkpoint or validation data.")
            # Only use the saved diagnostic row for opt-in, unverified review.
            try:
                comparison = json.loads((api.DATA_ROOT / "sface-comparison.json").read_text(encoding="utf-8"))
                report = comparison["epoch67"]
                if report["usable"] is not False:
                    raise failure
                row = next(r for r in report["pilot_only"] if r["cutoff"] == .5)
                if not (0 < row["genuine_accept_rate"] <= 1 and 0 <= row["false_accept_rate"] <= 1):
                    raise failure
            except (OSError, ValueError, TypeError, KeyError, StopIteration):
                raise failure
            if "sface" in comparison:
                return sface_config(allow_review)
            return path, .5, row

    @router.get("/availability")
    def availability(response: Response):
        response.headers["Cache-Control"] = "no-store"
        path, cutoff, pilot = config(allow_review=True)
        if pilot is not None:
            return {"threshold": cutoff, "review_only": True, "pilot": pilot}
        result = {"threshold": cutoff}
        summary = profile_file(api.DATA_ROOT, path)
        if summary.is_file():
            data = json.loads(summary.read_text(encoding="utf-8"))
            if data.get("heldout_genuine"):
                result["recall"] = data["accepted_genuine"] / data["heldout_genuine"]
        return result

    def run(folder, video, path, info):
        started = time.monotonic()
        def update(**fields):
            fields["runtime"] = round(time.monotonic() - started, 2)
            info.update(fields)
            if info["status"] == "processing":
                # grouped() already produces a new list with copied frame records.
                with live_lock:
                    live[folder.name] = info.copy()
        try:
            with worker:
                is_sface = path.name == "sface-2021dec.onnx"
                update(status="processing", stage="Loading face detector and recognition model")
                if is_sface:
                    from .compare_sface import SHA, weights
                    try:
                        weights(api.DATA_ROOT)
                    except (OSError, ValueError) as exc:
                        raise InvalidMedia("Could not load verified OpenCV SFace weights. Check the model cache and connection.") from exc
                stat = path.stat()
                fingerprint = checkpoint_hash(path, stat.st_size, stat.st_mtime_ns)
                expected = SHA if is_sface else os.getenv("EXPECTED_CHECKPOINT_SHA256", "").strip().lower()
                if expected and expected != fingerprint:
                    raise InvalidMedia("Selected model failed its SHA-256 check. Check model selection.")
                current_path, current_threshold, current_review = config(allow_review=info["review_only"])
                if (current_path != path or current_threshold != info["threshold"] or
                        (current_review is not None) != info["review_only"]):
                    raise InvalidMedia("The checkpoint or calibration changed. Reload and retry.")
                encode = encoder(path, (stat.st_size, stat.st_mtime_ns, fingerprint),
                                 api.DATA_ROOT if info["quick"] else None)
                update(stage="Checking reference", model=path.name, sha256=fingerprint,
                       embedding="SFace · 128 dimensions" if is_sface else "ResNet-50 · 512 dimensions",
                       device=str(getattr(encode, "device", "unknown")), setup_seconds=round(time.monotonic()-started, 2))
                result = analyze(folder, video, encode, info["threshold"], info["fpm"], update, info["top_k"],
                                 info["adaptive"], info["exhaustive"])
                if info["review_only"] and not result.get("fully_checked") and result["outcome"] == "not_found":
                    result["outcome"] = "no_candidates"
                update(status="completed", device=str(getattr(encode, "device", "unknown")), **result)
        except Exception as exc:
            log.exception("Automatic job %s failed", folder.name)
            update(status="failed", error=failure_message(exc, info.get("stage", "Search")))
        finally:
            cleanup = [video, folder / "reference"]
            try:
                if info["status"] in {"completed", "failed"}:
                    retry_locked(api.write_job, folder, info)
                    cleanup.append(folder / "pending.json")
            except OSError:
                # The pending marker lets the API report a failed save even
                # when the directory can no longer be written to.
                log.exception("Could not save automatic job %s", folder.name)
                cleanup.append(folder / "job.json.tmp")
            finally:
                with live_lock:
                    live.pop(folder.name, None)
                for item in cleanup:
                    try:
                        retry_locked(item.unlink, missing_ok=True)
                    except OSError:
                        log.exception("Could not remove temporary file for %s", folder.name)

    @router.post("", status_code=202)
    async def start(tasks: BackgroundTasks, query_image: UploadFile = File(...),
                    video: UploadFile = File(...), fpm: int = Query(2), review_only: bool = Query(False),
                    top_k: int = Query(5, ge=1, le=100), quick: bool | None = Query(None),
                    adaptive: bool = Query(False),
                    exhaustive: bool = Query(False)):
        if quick and not review_only:
            raise HTTPException(422, "Fast scan requires unverified candidate review.")
        if fpm not in (1, 2, 5, 10, 15, 30, 60, 120):
            raise HTTPException(422, "Choose 1, 2, 5, 10, 15, 30, 60 or 120 frames per minute.")
        path, threshold, pilot = config(allow_review=review_only)
        if review_only and pilot is None:
            raise HTTPException(409, "Search configuration changed. Refresh before starting.")
        if quick is None:
            quick = bool(pilot and pilot.get("engine") == "sface")
        folder = base / uuid.uuid4().hex
        folder.mkdir(mode=0o700, parents=True)
        source = folder / "recording"
        try:
            await api.save_upload(query_image, folder / "reference", {".jpg", ".jpeg", ".png", ".webp"}, api.MAX_IMAGE_BYTES)
            await api.save_upload(video, source, {".avi", ".mp4", ".mov", ".mkv", ".webm"}, api.MAX_VIDEO_BYTES)
            info = dict(id=folder.name, instance=instance, status="queued", filename=Path(video.filename.replace(chr(92), "/")).name,
                        threshold=threshold, fpm=fpm, quick=quick, top_k=top_k,
                        adaptive=adaptive or exhaustive, exhaustive=exhaustive,
                        samples=0, review_only=review_only)
            # A separate restart marker keeps job.json write-once. Nothing
            # reads this marker during a live scan.
            (folder / "pending.json").write_text(json.dumps(info), encoding="utf-8")
            tasks.add_task(run, folder, source, path, info.copy())
            with live_lock:
                live[folder.name] = info.copy()
            return info
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def read(job_id):
        if not re.fullmatch("[a-f0-9]{32}", job_id):
            raise HTTPException(404, "Unknown search.")
        folder = base / job_id
        with live_lock:
            snapshot = live.get(job_id)
        if snapshot is not None:
            return folder, snapshot
        for name in ("job.json", "pending.json"):
            try:
                record = json.loads(retry_locked((folder / name).read_text, encoding="utf-8"))
            except FileNotFoundError:
                continue
            except PermissionError:
                raise HTTPException(503, "Search status temporarily locked. Retry status.")
            if name == "pending.json" and record.get("instance") == instance:
                record.update(status="failed", error=STORAGE_ERROR)
            return folder, record
        raise HTTPException(404, "Unknown search.")

    @router.get("/{job_id}")
    def status(job_id: str, response: Response):
        response.headers["Cache-Control"] = "private, no-store"
        job = read(job_id)[1]
        if job["status"] in ("processing", "queued") and job.get("instance") != instance:
            job.update(status="failed", error="Search interrupted by a server restart. Please resubmit.")
        return job

    @router.get("/{job_id}/{name}")
    def media(job_id: str, name: str):
        folder, job = read(job_id)
        if name == "samples.jsonl" and job["status"] == "completed" and (folder / name).is_file():
            return FileResponse(folder / name, filename="samples.jsonl", media_type="application/x-ndjson",
                                headers={"Cache-Control": "private, no-store"})
        if (job["status"] not in {"completed", "processing"} or
                (name != "query.jpg" and name not in {item for row in job.get("frames", [])
                 for item in (f"frame-{row['frame']}.png", f"crop-{row['frame']}.jpg")}) or
                not re.fullmatch(r"query\.jpg|frame-\d+\.png|crop-\d+\.jpg", name)
                or not (folder / name).is_file()):
            raise HTTPException(404, "Unavailable evidence.")
        return FileResponse(folder / name, headers={"Cache-Control": "private, no-store"})

    return router
