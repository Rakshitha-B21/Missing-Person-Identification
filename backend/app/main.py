import logging, math
import hashlib
import os
import secrets
import shutil
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import media, search, vision
from . import store as st

KEY = os.getenv("ADMIN_API_KEY", "")
LIMIT = int(os.getenv("MAX_CCTV_VIDEO_BYTES", "214748364800"))
SECURE = os.getenv("COOKIE_SECURE", "true").lower() == "true"


@asynccontextmanager
async def lifespan(app):
    if len(KEY) < 32:
        raise RuntimeError(
            "Set ADMIN_API_KEY to a random secret of at least 32 characters."
        )
    st.init()
    stop = threading.Event()
    thread = threading.Thread(target=search.worker, args=(stop,), daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def protect(request, call_next):
    if request.method not in ("GET", "HEAD") and request.headers.get("x-trace") != "1":
        return JSONResponse({"detail": "Missing request header."}, 403)
    if request.url.path.startswith("/api/") and request.url.path not in (
        "/api/login",
        "/api/health",
    ):
        # Authorize before Starlette spools any multipart data.
        try:
            auth(request)
        except HTTPException as e:
            return JSONResponse({"detail": e.detail}, e.status_code)
    if request.method == "POST":
        cap = {
            "/api/videos": LIMIT,
            "/api/jobs": 20 * 1024**2,
            "/api/analyze": 40 * 1024**2,
        }.get(request.url.path, 8192)
        if int(request.headers.get("content-length", "0")) > cap + 65536:
            return JSONResponse({"detail": "Upload exceeds configured limit."}, 413)
    response = await call_next(request)
    response.headers.update(
        {
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
            "Referrer-Policy": "no-referrer",
        }
    )
    return response


@app.exception_handler(KeyError)
def missing(req, err):
    return JSONResponse({"detail": "Record not found."}, 404)


@app.exception_handler(vision.Invalid)
def invalid(req, err):
    return JSONResponse({"detail": str(err)}, 422)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def auth(request: Request):
    token = digest(request.cookies.get("trace", ""))
    with st.db() as c:
        if not c.execute(
            "select 1 from sessions where token=? and expires>?", (token, time.time())
        ).fetchone():
            raise HTTPException(401, "Sign in again.")
    return token


api = APIRouter(prefix="/api", dependencies=[Depends(auth)])


@app.get("/api/health")
def health():
    return {"status": "online"}


class Login(BaseModel):
    key: str = Field(max_length=512)


@app.post("/api/login")
def login(data: Login, request: Request, response: Response):
    client = digest(request.client.host)[:16]
    with st.lock, st.db() as c:
        if (
            c.execute(
                "select count(*) from events where action='denied' and ts>? and subject=?",
                (time.time() - 300, client),
            ).fetchone()[0]
            >= 6
        ):
            raise HTTPException(429, "Try again in five minutes.")
        if not secrets.compare_digest(data.key.encode(), KEY.encode()):
            st.audit("denied", client)
            raise HTTPException(401, "Invalid access key.")
        value = secrets.token_urlsafe(40)
        c.execute(
            "insert into sessions values(?,?)", (digest(value), time.time() + 28800)
        )
    response.set_cookie(
        "trace",
        value,
        max_age=28800,
        secure=SECURE,
        httponly=True,
        samesite="strict",
        path="/api",
    )
    st.audit("login")
    return {"ok": True}


@api.post("/logout")
def logout(response: Response, token=Depends(auth)):
    with st.db() as c:
        c.execute("delete from sessions where token=?", (token,))
    response.delete_cookie("trace", path="/api")
    st.audit("logout")
    return {"ok": True}


@api.get("/overview")
def overview():
    with st.db() as c:
        events = c.execute("select * from events order by ts desc limit 50").fetchall()
    jobs = [
        {
            k: j[k]
            for k in (
                "id",
                "name",
                "created",
                "expires",
                "status",
                "error",
                "fpm",
                "threshold",
            )
        }
        | {
            "count": len(j["results"]),
            "videos": j["videos"],
            "total": len(j["chunks"]),
            "done": sum(x["status"] == "done" for x in j["chunks"]),
        }
        for j in st.all_docs("job")
    ]
    return dict(
        cameras=st.all_docs("camera"),
        videos=st.all_docs("video"),
        jobs=sorted(jobs, key=lambda j: -j["created"]),
        events=events,
        device=vision.DEVICE,
        checkpoint=vision.CHECKPOINT.is_file(),
        days=st.DAYS,
    )


class Camera(BaseModel):
    id: str = Field(pattern="^[A-Za-z0-9_-]{1,32}$")
    name: str = Field(min_length=1, max_length=80)
    location: str = Field(min_length=1, max_length=150)


@api.post("/cameras")
def camera(data: Camera):
    with st.lock:
        if any(c["id"] == data.id for c in st.all_docs("camera")):
            raise HTTPException(409, "Camera ID already registered.")
        st.put("camera", data.model_dump())
        st.audit("registered", data.id)
    return data


def store_file(upload, path, limit):
    with path.open("xb") as out:
        while block := upload.file.read(1024 * 1024):
            if out.tell() + len(block) > limit:
                raise HTTPException(413, "Upload exceeds configured limit.")
            out.write(block)


@api.post("/videos")
def upload(camera: str = Form(), start: datetime = Form(), file: UploadFile = Form()):
    if not start.tzinfo:
        raise vision.Invalid("Include the recording time zone.")
    cam = st.get("camera", camera)
    key = st.uid()
    folder = st.DATA / key
    folder.mkdir(mode=0o700)
    try:
        store_file(file, folder / "source", LIMIT)
        duration, origin = media.probe(folder / "source")
        with media.open_video(folder / "source") as container:
            mime = {"avi": "video/x-msvideo", "matroska": "video/x-matroska"}.get(
                container.format.name.split(",")[0], "video/mp4"
            )
        item = dict(
            mime=mime,
            id=key,
            camera=camera,
            location=cam["location"],
            name=(file.filename or "Recording")[:200],
            duration=duration,
            origin=origin,
            start=start.timestamp(),
            expires=time.time() + 86400 * st.DAYS,
        )
        with st.lock:
            st.get("camera", camera)
            st.put("video", item)
    except Exception as e:
        logging.exception("Upload failure")
        shutil.rmtree(folder, ignore_errors=True)
        if isinstance(e, (HTTPException, vision.Invalid, KeyError)):
            raise
        raise vision.Invalid(
            "Could not read recording. Check storage or provide a valid MP4, AVI or MKV."
        ) from e
    st.audit("uploaded", key)
    return item


@api.post("/jobs")
def create(
    reference: UploadFile = Form(),
    videos: list[str] = Form(),
    name: str = Form(min_length=1, max_length=80),
    fpm: int = Form(ge=1, le=600),
    threshold: float = Form(ge=-1, le=1),
):
    if not vision.CHECKPOINT.is_file():
        raise HTTPException(
            503, "Missing checkpoints/resnet50_epoch67.pth. Search disabled."
        )
    ids = list(dict.fromkeys(videos))
    if not 1 <= len(ids) <= 64:
        raise vision.Invalid("Select 1 to 64 recordings.")
    key = st.uid()
    folder = st.DATA / key
    folder.mkdir(mode=0o700)
    try:
        store_file(reference, folder / "upload", 20 * 1024**2)
        media.save(folder / "reference.jpg", media.photo(folder / "upload"))
        (folder / "upload").unlink()
        with st.lock:
            items = [st.get("video", i) for i in ids]
            chunks = [
                dict(
                    video=v["id"],
                    start=t,
                    end=min(t + 600, v["duration"]),
                    position=t,
                    status="queued",
                )
                for v in items
                for t in range(0, math.ceil(v["duration"]), 600)
            ]
            job = dict(
                id=key,
                name=name,
                created=time.time(),
                expires=min(v["expires"] for v in items),
                status="queued",
                videos=ids,
                chunks=chunks,
                results=[],
                error="",
                threshold=threshold,
                fpm=fpm,
            )
            st.put("job", job)
    except Exception as e:
        logging.exception("Upload failure")
        shutil.rmtree(folder, ignore_errors=True)
        if isinstance(e, (HTTPException, vision.Invalid, KeyError)):
            raise
        raise vision.Invalid(
            "Could not save reference. Use a valid JPG, PNG or WebP."
        ) from e
    st.audit("requested", key)
    return {"id": key}


@api.get("/jobs/{key}")
def job(key: str):
    data = st.get("job", key)
    if data["status"] != "completed":
        data["results"] = []
    return data


@api.post("/jobs/{key}/resume")
def resume(key: str):
    with st.lock:
        j = st.get("job", key)
        if j["status"] != "failed":
            raise HTTPException(409, "Only failed jobs may resume.")
        j.update(status="queued", error="")
        st.put("job", j)
        st.audit("resumed", key)
    return {"id": key}


class Decision(BaseModel):
    status: Literal["Approved lead", "Rejected", "Needs Review"]


@api.post("/jobs/{key}/review/{candidate}")
def review(key: str, candidate: str, data: Decision):
    with st.lock:
        j = st.get("job", key)
        if j["status"] != "completed":
            raise HTTPException(409, "Search unfinished.")
        hit = next((r for r in j["results"] if r["id"] == candidate), None)
        if not hit:
            raise KeyError(candidate)
        hit["status"] = data.status
        st.put("job", j)
        st.audit(data.status, key + "/" + candidate)
    return hit


@api.post("/jobs/{key}/export/{vid}")
def export(key: str, vid: str):
    with st.lock:
        j = st.get("job", key)
        if j["status"] != "completed" or vid not in j["videos"]:
            raise HTTPException(409, "Choose a completed search and its recording.")
        exports = j.setdefault("exports", {})
        if exports.get(vid) not in (None, "failed"):
            raise HTTPException(409, "Export already requested.")
        exports[vid] = "queued"
        st.put("job", j)
        st.audit("export requested", vid)
    return {"ok": True}


@api.delete("/{kind}/{key}")
def delete(kind: Literal["camera", "video", "job"], key: str):
    with st.lock:
        if kind == "camera" and any(v["camera"] == key for v in st.all_docs("video")):
            raise HTTPException(409, "Remove linked recordings first.")
        if kind == "video" and any(key in j["videos"] for j in st.all_docs("job")):
            raise HTTPException(409, "Remove linked searches first.")
        if kind == "job" and st.get(kind, key)["status"] in ("queued", "running"):
            raise HTTPException(409, "Search in progress.")
        if kind == "job" and any(
            v in ("queued", "running")
            for v in st.get(kind, key).get("exports", {}).values()
        ):
            raise HTTPException(409, "Export in progress.")
        st.remove(kind, key)
    return {"ok": True}


@api.get("/media/{key}/{name}")
def evidence(key: str, name: str):
    video = name == "source"
    item = st.get("video" if video else "job", key)
    if time.time() >= item["expires"]:
        raise HTTPException(410, "Retention expired.")
    allowed = {"source"} if video else {"reference.jpg"}
    if not video and item["status"] == "completed":
        allowed.add("review.mp4")
        allowed.update(
            v + ".mp4"
            for v, status in item.get("exports", {}).items()
            if status == "ready"
        )
        allowed.update(
            r["id"] + suffix
            for r in item["results"]
            for suffix in ("-crop.jpg", "-frame.jpg")
        )
    path = st.DATA / key / name
    if name not in allowed or not path.is_file():
        raise KeyError(name)
    st.audit("opened", key + "/" + name)
    return FileResponse(
        path, media_type=item.get("mime", "video/mp4") if video else None
    )


@api.post("/analyze")
def analyze(
    reference: UploadFile = Form(), candidate: UploadFile | None = Form(default=None)
):
    """Run the same detection, extraction and optional comparison without storing vectors."""
    if not vision.CHECKPOINT.is_file():
        raise HTTPException(503, "Missing checkpoints/resnet50_epoch67.pth.")

    def read(file):
        if file.size is None or file.size > 20 * 1024**2:
            raise HTTPException(413, "Image exceeds 20 MB.")
        try:
            return media.photo(file.file)
        except Exception as e:
            raise vision.Invalid("Invalid reference or candidate image.") from e

    st.audit("image analysis")
    with vision.inference_lock:
        model = vision.engine()
        faces = list(model.faces(read(reference)))
        result = {
            "faces": [
                {"box": box, "low_quality": weak, "dimensions": len(vec)}
                for box, _, weak, vec in faces
            ]
        }
        if candidate:
            if len(faces) != 1:
                raise vision.Invalid("Comparison requires one reference face.")
            result["comparisons"] = [
                {
                    "box": box,
                    "low_quality": weak,
                    "cosine": vision.cosine(faces[0][-1], vec),
                }
                for box, _, weak, vec in model.faces(read(candidate))
            ]
        return result


app.include_router(api)
dist = vision.ROOT / "frontend/dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True))
