import json
import logging
import threading
import time

import cv2

from . import media, vision
from . import store as st


def overlaps(a, b):
    x, y, r, h = a
    u, v, w, z = b
    area = max(0, min(r, w) - max(x, u)) * max(0, min(h, z) - max(y, v))
    return area / max(1, min((r - x) * (h - y), (w - u) * (z - v))) > 0.35


def retain(results, hit, limit=100):
    # Suppress nearby observations at the same position, never across recordings.
    similar = [
        r
        for r in results
        if r["video"] == hit["video"]
        and abs(r["seconds"] - hit["seconds"]) < 15
        and overlaps(r["box"], hit["box"])
    ]
    if any(r["score"] >= hit["score"] for r in similar):
        return False
    for r in similar:
        results.remove(r)
    results.append(hit)
    results.sort(key=lambda r: (-r["score"], r["seconds"], r["id"]))
    del results[limit:]
    return hit in results


def render(job, folder):
    def frames():
        for rank, r in enumerate(job["results"], 1):
            r["rank"] = rank
            img = cv2.imread(str(folder / (r["id"] + "-raw.jpg")))
            t = r["seconds"]
            label = f"{r['camera']}   {int(t // 3600):02}:{int(t // 60 % 60):02}:{t % 60:06.3f}   #{rank}   HUMAN REVIEW REQUIRED"
            frame = media.annotated(img, r["boxes"], r["box"], label)
            media.save(folder / (r["id"] + "-frame.jpg"), frame)
            yield frame

    if job["results"]:
        media.reel(folder / "review.mp4", frames())


def process(job, stop):
    folder = st.DATA / job["id"]
    job.update(status="running", error="")
    st.put("job", job)
    try:
        with vision.inference_lock:
            model = vision.engine()
            query = model.reference(media.photo(folder / "reference.jpg"))
        for chunk in job["chunks"]:
            if chunk["status"] == "done":
                continue
            chunk["status"] = "running"
            st.put("job", job)
            video = st.get("video", chunk["video"])
            pending = job["results"].copy()
            last = time.monotonic()
            with marks(folder, chunk).open("w") as log:
                for t, img in media.samples(
                    st.DATA / video["id"] / "source",
                    video["origin"],
                    chunk["start"],
                    chunk["end"],
                    job["fpm"],
                ):
                    if stop.is_set():
                        return
                    if time.time() >= job["expires"]:
                        raise vision.Invalid("Retention expired.")
                    with vision.inference_lock:
                        faces = list(model.faces(img))
                    if faces:
                        log.write(json.dumps([t, [f[0] for f in faces]]) + "\n")
                    for box, crop, weak, vec in faces:
                        score = vision.cosine(query, vec)
                        if score < job["threshold"]:
                            continue
                        hit = dict(
                            id=st.uid(),
                            box=box,
                            boxes=[f[0] for f in faces],
                            video=video["id"],
                            camera=video["camera"],
                            location=video["location"],
                            seconds=t,
                            when=video["start"] + t,
                            score=score,
                            weak=weak,
                            status="Needs Review" if weak else "Potential Match",
                        )
                        if retain(pending, hit):
                            media.save(folder / (hit["id"] + "-raw.jpg"), img)
                            media.save(folder / (hit["id"] + "-crop.jpg"), crop)
                    if time.monotonic() - last > 2:
                        chunk["position"] = t
                        st.put("job", job)
                        last = time.monotonic()
                        clean(folder, pending + job["results"])
            chunk.update(status="done", position=chunk["end"])
            job["results"] = pending
            st.put("job", job)
            clean(folder, pending)
        render(job, folder)
        job["status"] = "completed"
    except Exception as e:
        logging.exception("Search failed %s", job["id"])
        job.update(
            status="failed",
            error=str(e)
            if isinstance(e, vision.Invalid)
            else "Processing failed. Check detector installation, recording integrity and server logs.",
        )
        for chunk in job["chunks"]:
            if chunk["status"] == "running":
                chunk["status"] = "failed"
    st.put("job", job)
    st.audit(job["status"], job["id"])


def clean(folder, results):
    keep = {r["id"] for r in results}
    for path in folder.glob("*-*.jpg"):
        if path.name.split("-")[0] not in keep:
            path.unlink(missing_ok=True)


def worker(stop: threading.Event):
    while not stop.is_set():
        try:
            st.purge()
            jobs = sorted(st.all_docs("job"), key=lambda j: j["created"])
            job = next((j for j in jobs if j["status"] in ("queued", "running")), None)
            export = next(
                (
                    (j, v)
                    for j in jobs
                    for v, status in j.get("exports", {}).items()
                    if status in ("queued", "running")
                ),
                None,
            )
            if export:
                export_job(*export, stop)
                continue
            if job:
                process(job, stop)
                continue
        except Exception:
            logging.exception("Worker error")
        stop.wait(2)


def marks(folder, chunk):
    return folder / f"{chunk['video']}_{chunk['start']}.jsonl"


def export_job(job, vid, stop):
    def status(value):
        with st.lock:
            current = st.get("job", job["id"])
            current["exports"][vid] = value
            st.put("job", current)

    status("running")
    folder = st.DATA / job["id"]

    def observations():
        for chunk in job["chunks"]:
            if chunk["video"] == vid:
                with marks(folder, chunk).open() as log:
                    for line in log:
                        yield json.loads(line)

    hits = {}
    for hit in job["results"]:
        if hit["video"] == vid:
            hits.setdefault(hit["seconds"], []).append(hit)
    try:
        media.export_video(
            st.DATA / vid / "source",
            folder / (vid + ".mp4"),
            st.get("video", vid),
            observations(),
            hits,
            stop,
            job["expires"],
        )
        status("ready")
        st.audit("exported", vid)
    except Exception:
        logging.exception("Video export failed")
        status("failed")
