"""Authenticated single-recording review jobs. Heavy dependencies load on demand."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
import time
import os
import re
import shutil
import sys
import threading
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from .calibration import ROOT, digest

log = logging.getLogger("uvicorn.error")
worker = threading.Lock()
instance = uuid.uuid4().hex


class InvalidMedia(Exception):
    pass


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


@lru_cache(maxsize=1)
def encoder(checkpoint, signature, quick_base=None):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import torch
    import numpy as np
    from PIL import Image
    from run_missing_person_search import (load_model, load_retinaface_functions,
                                           build_transform, extract_face_crop, embed_images)
    if quick_base is None:
        detect, _, crop, _, align = load_retinaface_functions()
    else:
        from RetinaFace.src.aligner import align_face as align
        from RetinaFace.src.cropper import crop_face as crop
        from .quick_detector import build_detector
        try:
            detect = build_detector(quick_base)
        except (OSError, ValueError, AttributeError) as exc:
            raise InvalidMedia("Fast scan could not load YuNet. Check your connection or turn off Fast scan.") from exc
    transform = build_transform()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint).to(device)
    log.info("Automatic ResNet embedding device %s", device)

    def encode(image, reference=False):
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        faces = detect(bgr, 0.8)
        if reference and len(faces) != 1:
            raise InvalidMedia("Choose a reference with exactly one clear face.")
        crops = []
        for face in faces:
            x, y, right, bottom = face.bounding_box
            if min(right - x, bottom - y) < 32:
                continue
            aligned = extract_face_crop(bgr, face, crop, align, .30, .30)
            if aligned is not None:
                crops.append(Image.fromarray(aligned[:, :, ::-1].copy()))
        rows = []
        for start in range(0, len(crops), 16):
            batch = crops[start:start + 16]
            vectors = embed_images(model, torch.stack([transform(im) for im in batch]).to(device)).cpu().numpy()
            for vector, im in zip(vectors, batch):
                norm = np.linalg.norm(vector)
                if not np.isfinite(norm) or norm < 1e-8:
                    raise InvalidMedia("Invalid model output. Check checkpoint compatibility.")
                rows.append((vector / norm, im))
        return rows
    return encode


def analyze(directory, video, encode, threshold, fpm, update, top_k=25):
    import av
    from PIL import Image, ImageOps
    try:
        with Image.open(directory / "reference") as raw:
            if raw.format not in ("JPEG", "PNG") or raw.width * raw.height > 24000000:
                raise InvalidMedia("Please use a JPG or PNG under 24 megapixels.")
            image = ImageOps.exif_transpose(raw).convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise InvalidMedia("Invalid reference. Choose a readable JPG or PNG.") from exc
    query = encode(image, True)
    if len(query) != 1:
        raise InvalidMedia("No usable reference face. Choose a closer, clearer photograph.")
    ref = query[0][0]
    image.save(directory / "query.jpg", quality=95)
    records = []
    sampled = usable = group = 0
    previous = None
    step = 60 / fpm
    chunks = qualified = 0
    pending = deque()
    workers = max(1, min(2, int(os.getenv("CCTV_CHUNK_WORKERS", "2"))))
    # Only sample frames are queued. Decode once to preserve variable-rate timestamps.
    def compare(batch):
        results = []
        for number, seconds, frame in batch:
            rgb = frame.to_image()
            rows = encode(rgb)
            best = None
            for vector, face in rows:
                score = float(ref @ vector)
                if not math.isfinite(score):
                    raise InvalidMedia("Invalid score. Check the model.")
                if score >= threshold and (best is None or score > best[0]):
                    best = (min(1, score), face, rgb)
            results.append((number, seconds, len(rows), best))
        return results

    def publish():
        nonlocal sampled, usable, group, previous, chunks, qualified
        # Merge in timeline order so groups span chunk boundaries.
        retired = []
        for number, seconds, faces, best in pending.popleft().result():
            sampled += 1
            usable += faces
            if best is None:
                continue
            qualified += 1
            if previous is None or seconds - previous > step * 1.5:
                group += 1
            previous = seconds
            score, crop, rgb = best
            if len(records) == top_k and score <= records[-1]["score"]:
                continue
            rgb.save(directory / f"frame-{number}.png", compress_level=2)
            crop.save(directory / f"crop-{number}.jpg", quality=95)
            records.append(dict(frame=number, seconds=seconds, score=score, group=group))
            records.sort(key=lambda row: (-row["score"], row["frame"]))
            if len(records) > top_k:
                retired.append(records.pop()["frame"])
        chunks += 1
        update(stage="Ranking sampled frames", samples=sampled, seconds=seconds,
               duration=duration, usable=usable, chunks=chunks, frames=records.copy(),
               groups=group, qualified=qualified)
        for number in retired:
            for name in (f"frame-{number}.png", f"crop-{number}.jpg"):
                try:
                    (directory / name).unlink(missing_ok=True)
                except PermissionError:
                    log.warning("Frame still open during ranking: %s", name)

    with ThreadPoolExecutor(max_workers=workers) as pool, av.open(str(video), options={"protocol_whitelist": "file", "format_whitelist": "mov,avi,matroska,webm"}) as source:
        if not source.streams.video:
            raise InvalidMedia("No video stream. Select another recording.")
        stream = source.streams.video[0]
        stream.codec_context.thread_count = 3
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.options = {"err_detect": "explode"}
        duration = float(stream.duration * stream.time_base) if stream.duration else None
        start = last = None
        next_sample = 0
        count = 0
        batch = []
        for count, frame in enumerate(source.decode(stream), 1):
            if frame.is_corrupt or frame.time is None or not math.isfinite(frame.time):
                raise InvalidMedia("Corrupt video or missing timestamps. Re-export the recording.")
            if start is None:
                start = frame.time
            elapsed = frame.time - start
            if last is not None and elapsed < last:
                raise InvalidMedia("Recording timestamps are out of order.")
            last = elapsed
            if pending and pending[0].done():
                publish()
            if elapsed + 1e-6 < next_sample:
                continue
            next_sample = (math.floor((elapsed + 1e-6) / step) + 1) * step
            batch.append((count, elapsed, frame))
            # Publish the first sample promptly. Limit memory for high resolutions.
            size = max(1, min(4, 10_000_000 // (frame.width * frame.height)))
            if (sampled == 0 and not pending) or len(batch) >= size or elapsed - batch[0][1] >= 15:
                pending.append(pool.submit(compare, batch))
                batch = []
            if pending and (len(pending) >= workers + 1 or pending[0].done()):
                publish()
        if batch:
            pending.append(pool.submit(compare, batch))
        while pending:
            publish()
        if not count or (stream.frames and count < stream.frames) or (
                duration and last + max(.25, 1.5 / float(stream.average_rate or 1)) < duration):
            raise InvalidMedia("Recording ended early or contained no readable video. Try another file.")
    return dict(outcome="review" if records else "not_found" if usable else "no_faces",
                frames=records, groups=group, samples=sampled, usable=usable)


def routes(api):
    base = api.DATA_ROOT / "automatic"
    router = APIRouter(prefix="/api/automatic", dependencies=[Depends(api.require_admin)])

    def config(allow_review=False):
        choice = os.environ.get("AUTOMATIC_MODEL", "epoch67")
        if choice not in {"epoch67", "metric", "contrastive"}:
            raise HTTPException(409, "AUTOMATIC_MODEL must be epoch67, metric or contrastive.")
        path = ROOT / "checkpoints" / f"resnet50_{choice}.pth"
        try:
            return path, profile(api.DATA_ROOT, path), None
        except HTTPException as failure:
            if not allow_review or choice != "epoch67" or not path.is_file():
                raise
            # Only use the saved diagnostic row for opt-in, unverified review.
            try:
                report = json.loads((api.DATA_ROOT / "sface-comparison.json").read_text(encoding="utf-8"))["epoch67"]
                if report["usable"] is not False:
                    raise failure
                row = next(r for r in report["pilot_only"] if r["cutoff"] == .5)
                if not (0 < row["genuine_accept_rate"] <= 1 and 0 <= row["false_accept_rate"] <= 1):
                    raise failure
            except (OSError, ValueError, TypeError, KeyError, StopIteration):
                raise failure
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
            api.write_job(folder, info)
        try:
            with worker:
                update(status="processing", stage="Loading detector and ResNet")
                stat = path.stat()
                encode = encoder(path, (stat.st_size, stat.st_mtime_ns),
                                 api.DATA_ROOT if info["quick"] else None)
                update(stage="Checking reference", setup_seconds=round(time.monotonic()-started, 2))
                result = analyze(folder, video, encode, info["threshold"], info["fpm"], update, info["top_k"])
                if info["review_only"] and result["outcome"] == "not_found":
                    result["outcome"] = "no_candidates"
                update(status="completed", **result)
        except Exception as exc:
            log.exception("Automatic job %s failed", folder.name)
            message = "Processing failed. Check the recording, model dependencies and server log."
            if isinstance(exc, InvalidMedia):
                message = str(exc)
            elif isinstance(exc, ImportError):
                message = "Missing model or video libraries. Install the automatic detection requirements."
            update(status="failed", error=message)
        finally:
            video.unlink(missing_ok=True)
            (folder / "reference").unlink(missing_ok=True)

    @router.post("", status_code=202)
    async def start(tasks: BackgroundTasks, query_image: UploadFile = File(...),
                    video: UploadFile = File(...), fpm: int = Query(10), review_only: bool = Query(False),
                    top_k: int = Query(25, ge=1, le=100), quick: bool = Query(False)):
        if quick and not review_only:
            raise HTTPException(422, "Fast scan requires unverified candidate review.")
        if fpm not in (1, 5, 10, 15, 30, 60, 120):
            raise HTTPException(422, "Choose 1, 5, 10, 15, 30, 60 or 120 frames per minute.")
        path, threshold, pilot = config(allow_review=review_only)
        if review_only and pilot is None:
            raise HTTPException(409, "Search configuration changed. Refresh before starting.")
        folder = base / uuid.uuid4().hex
        folder.mkdir(mode=0o700, parents=True)
        source = folder / "recording"
        try:
            await api.save_upload(query_image, folder / "reference", {".jpg", ".jpeg", ".png"}, api.MAX_IMAGE_BYTES)
            await api.save_upload(video, source, {".avi", ".mp4", ".mov", ".mkv", ".webm"}, api.MAX_VIDEO_BYTES)
            info = dict(id=folder.name, instance=instance, status="queued", filename=Path(video.filename.replace(chr(92), "/")).name,
                        threshold=threshold, fpm=fpm, quick=quick, top_k=top_k, samples=0, review_only=review_only)
            api.write_job(folder, info)
            tasks.add_task(run, folder, source, path, info.copy())
            return info
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def read(job_id):
        if not re.fullmatch("[a-f0-9]{32}", job_id):
            raise HTTPException(404, "Unknown search.")
        folder = base / job_id
        try:
            return folder, json.loads((folder / "job.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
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
        if (job["status"] not in {"completed", "processing"} or
                (name != "query.jpg" and name not in {item for row in job.get("frames", [])
                 for item in (f"frame-{row['frame']}.png", f"crop-{row['frame']}.jpg")}) or
                not re.fullmatch(r"query\.jpg|frame-\d+\.png|crop-\d+\.jpg", name)
                or not (folder / name).is_file()):
            raise HTTPException(404, "Unavailable evidence.")
        return FileResponse(folder / name, headers={"Cache-Control": "private, no-store"})

    return router
