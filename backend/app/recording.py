"""Bounded streaming batches. Both passes use the same presentation-time origin."""
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os

from .face_pipeline import InvalidMedia


def batches(video, fpm, compare, extra=False, *, exhaustive=False):
    import av

    workers = max(1, min(2, int(os.getenv("CCTV_CHUNK_WORKERS", "2"))))
    pending = deque()
    options = {"protocol_whitelist": "file", "format_whitelist": "mov,avi,matroska,webm"}
    with ThreadPoolExecutor(max_workers=workers) as pool, av.open(str(video), options=options) as source:
        if not source.streams.video:
            raise InvalidMedia("No video stream. Select another recording.")
        stream = source.streams.video[0]
        stream.codec_context.thread_count = 3
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.options = {"err_detect": "explode"}
        duration = float(stream.duration * stream.time_base) if stream.duration else None
        start = last = None
        count = 0
        batch = []
        first = True
        coarse = fine = -1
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
                yield pending.popleft().result(), duration
            # First decoded frame crossing each time bin, including variable frame rates.
            tick = (elapsed + 1e-6) * fpm / 60
            base, dense = math.floor(tick), math.floor(4*tick)
            selected = ((exhaustive or dense > fine) and base == coarse) if extra else base > coarse
            coarse, fine = base, dense
            if not selected:
                continue
            batch.append((count, elapsed, frame))
            size = max(1, min(4, 10_000_000 // (frame.width * frame.height)))
            if first or len(batch) >= size or elapsed - batch[0][1] >= 15:
                pending.append(pool.submit(compare, batch, extra))
                batch = []
                first = False
            if pending and (len(pending) >= workers + 1 or pending[0].done()):
                yield pending.popleft().result(), duration
        if batch:
            pending.append(pool.submit(compare, batch, extra))
        while pending:
            yield pending.popleft().result(), duration
        if not count or (stream.frames and count < stream.frames) or (
                duration and last + max(.25, 1.5 / float(stream.average_rate or 1)) < duration):
            raise InvalidMedia("Recording ended early or contained no readable video. Try another file.")
