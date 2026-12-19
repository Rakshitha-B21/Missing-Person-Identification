"""Only local, single-file media. Times are relative to the video stream's first PTS."""

import math

import av
import cv2
import numpy as np
from PIL import Image, ImageOps

from .vision import Invalid


def photo(path):
    with Image.open(path, formats=["JPEG", "PNG", "WEBP"]) as im:
        if im.width * im.height > 24000000:
            raise Invalid("Image exceeds 24 megapixels.")
        return cv2.cvtColor(
            np.asarray(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2BGR
        )


def open_video(path):
    return av.open(
        str(path),
        options={
            "protocol_whitelist": "file",
            "format_whitelist": "mov,matroska,webm,avi",
        },
    )


def probe(path):
    with open_video(path) as c:
        s = c.streams.video[0]
        duration = float(
            s.duration * s.time_base if s.duration else (c.duration or 0) / av.time_base
        )
        if (
            not 0 < duration <= 604800
            or s.codec_context.width * s.codec_context.height > 16777216
        ):
            raise Invalid(
                "Check duration (maximum 7 days) and resolution (maximum 16 MP)."
            )
        frame = next(c.decode(s))
        if frame.pts is None:
            raise Invalid("Missing frame timestamps.")
        return duration, frame.pts


def samples(path, origin, start, end, fpm):
    with open_video(path) as c:
        s = c.streams.video[0]
        if start:
            c.seek(origin + int(start / s.time_base), stream=s, backward=True)
        step = 60 / fpm
        target = math.ceil(start / step - 1e-8) * step
        last = None
        for frame in c.decode(s):
            if frame.pts is None or frame.is_corrupt:
                raise Invalid("Damaged frame or missing timestamp.")
            t = float((frame.pts - origin) * s.time_base)
            last = t
            if t >= end:
                return
            if t + 1e-8 >= target:
                yield t, frame.to_ndarray(format="bgr24")
                target = (math.floor(t / step + 1e-8) + 1) * step
        if last is None or last < end - max(1, 2 / float(s.average_rate or 1)):
            raise Invalid("Video ended before the expected duration.")


def save(path, img):
    if not cv2.imwrite(str(path), img):
        raise OSError("Could not write evidence.")


def annotated(frame, boxes, selected, label):
    out = frame.copy()
    for box in boxes:
        x, y, r, b = box
        cv2.rectangle(
            out,
            (x, y),
            (r, b),
            (65, 207, 253) if box == selected else (176, 162, 144),
            3,
        )
    out = cv2.copyMakeBorder(
        out, 44, 0, 0, max(0, 760 - out.shape[1]), cv2.BORDER_CONSTANT
    )
    cv2.putText(
        out,
        label,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (223, 235, 242),
        1,
        cv2.LINE_AA,
    )
    return out


def reel(path, frames):
    # A one-second hold per sampled sighting. Never interpolate boxes across unsampled frames.
    with av.open(str(path), "w", format="mp4") as c:
        s = c.add_stream("libx264", rate=1)
        s.width, s.height, s.pix_fmt = 1280, 720, "yuv420p"
        for img in frames:
            scale = min(1280 / img.shape[1], 720 / img.shape[0])
            small = cv2.resize(img, None, fx=scale, fy=scale)
            canvas = np.zeros((720, 1280, 3), np.uint8)
            h, w = small.shape[:2]
            canvas[
                (720 - h) // 2 : (720 - h) // 2 + h,
                (1280 - w) // 2 : (1280 - w) // 2 + w,
            ] = small
            for packet in s.encode(av.VideoFrame.from_ndarray(canvas, format="bgr24")):
                c.mux(packet)
        for packet in s.encode():
            c.mux(packet)


def export_video(source, target, video, observations, hits, stop, expires):
    """Keep original PTS differences. Draw detections only on the observed frame."""
    import time

    obs = iter(observations)
    current = next(obs, None)
    with open_video(source) as src, av.open(str(target), "w", format="mp4") as dst:
        stream = src.streams.video[0]
        enc = dst.add_stream("libx264", rate=stream.average_rate or 25)
        enc.width = max(
            760, stream.codec_context.width + stream.codec_context.width % 2
        )
        enc.height = stream.codec_context.height + stream.codec_context.height % 2 + 44
        enc.pix_fmt = "yuv420p"
        enc.codec_context.time_base = stream.time_base
        enc.time_base = stream.time_base
        enc.options = {"preset": "veryfast", "crf": "21"}
        for f in src.decode(stream):
            if stop.is_set() or time.time() >= expires:
                raise Invalid("Export interrupted.")
            pts = f.pts - video["origin"]
            t = float(pts * stream.time_base)
            boxes = []
            if current and current[0] == t:
                boxes = current[1]
                current = next(obs, None)
            matches = hits.get(t, [])
            ranks = " ".join("#" + str(r["rank"]) for r in matches)
            img = annotated(
                f.to_ndarray(format="bgr24"),
                boxes,
                None,
                f"{video['camera']}   {t:.3f}s   {ranks}",
            )
            for hit in matches:
                x, y, r, b = hit["box"]
                cv2.rectangle(img, (x, y + 44), (r, b + 44), (65, 207, 253), 3)
                cv2.putText(
                    img,
                    "#" + str(hit["rank"]),
                    (x, max(50, y + 42)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (65, 207, 253),
                    2,
                )
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.pts, frame.time_base = pts, stream.time_base
            for packet in enc.encode(frame):
                dst.mux(packet)
        for packet in enc.encode():
            dst.mux(packet)
        if current:
            raise Invalid("Could not align annotations with recording.")
