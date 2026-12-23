"""Bounded video sampling using timestamps relative to the first decoded frame."""
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os

from .face_pipeline import InvalidMedia


def timestamp(frame):
    if frame.is_corrupt or frame.time is None or not math.isfinite(frame.time):
        raise InvalidMedia("Corrupt video or missing timestamps. Re-export the recording.")
    return frame.time


def spaced(source, stream, duration, fpm):
    """Sample the middle of each time slot, including a short final minute."""
    import av
    cursor = source.decode(stream)
    frame = next(cursor, None)
    if frame is None:
        raise InvalidMedia("No readable video frames.")
    origin = timestamp(frame)
    previous = -1
    interval = 1 / float(stream.average_rate or 1)
    for minute in range(0, math.ceil(duration), 60):
        width = min(60, duration - minute) / fpm
        for slot in range(fpm):
            target = minute + (slot + .5) * width
            # Seek backwards to a keyframe, then decode forward to the actual PTS.
            # Short clips and unindexed streams can use the same schedule sequentially.
            if stream.duration and target - (timestamp(frame) - origin) > 3:
                try:
                    source.seek(int((origin + target) / stream.time_base), stream=stream,
                                backward=True, any_frame=False)
                except av.error.FFmpegError as exc:
                    raise InvalidMedia("Video seeking failed. Enable Adaptive scan for sequential decoding.") from exc
                cursor = source.decode(stream)
                frame = next(cursor, None)
                if frame is None:
                    raise InvalidMedia("Recording ended during a seek. Check the recording or enable Adaptive scan.")
            elapsed = timestamp(frame) - origin
            while elapsed + 1e-6 < target:
                following = next(cursor, None)
                if following is None:
                    if target - elapsed > interval + 1e-6:
                        raise InvalidMedia("Recording ended before the requested sample.")
                    break
                current = timestamp(following) - origin
                if current < elapsed:
                    raise InvalidMedia("Recording timestamps are out of order.")
                frame, elapsed = following, current
            if elapsed < previous or elapsed > target + max(1., 2 * interval):
                raise InvalidMedia("Unreliable seek timestamps. Enable Adaptive scan for sequential decoding.")
            if elapsed != previous:
                # A seek does not reveal an absolute frame number in variable-rate footage.
                yield minute // 60 * fpm + slot + 1, elapsed, frame
                previous = elapsed


def sequential(source, stream, duration, fpm, extra, exhaustive, *, every=False):
    start = last = None
    count = 0
    coarse = fine = -1
    for count, frame in enumerate(source.decode(stream), 1):
        seconds = timestamp(frame)
        if start is None:
            start = seconds
        elapsed = seconds - start
        if last is not None and elapsed < last:
            raise InvalidMedia("Recording timestamps are out of order.")
        last = elapsed
        tick = (elapsed + 1e-6) * fpm / 60
        base, dense = math.floor(tick), math.floor(4*tick)
        selected = ((exhaustive or dense > fine) and base == coarse) if extra else base > coarse
        coarse, fine = base, dense
        if every or selected:
            yield count, elapsed, frame
    if not count or (stream.frames and count < stream.frames) or (
            duration and last + max(.25, 1.5 / float(stream.average_rate or 1)) < duration):
        raise InvalidMedia("Recording ended early or contained no readable video. Try another file.")


def around(source, stream, centers, offset):
    """Decode merged verification windows. Keep native PTS and bound dense sampling."""
    first = next(source.decode(stream), None)
    if first is None:
        raise InvalidMedia("No readable frames in the recording.")
    origin = timestamp(first)
    intervals = []
    for t in sorted(centers):
        if intervals and t - 1.5 <= intervals[-1][1]:
            intervals[-1][1] = t + 1.5
        else:
            intervals.append([max(0., t-1.5), t+1.5])
    previous = -1.
    for start, end in intervals:
        source.seek(int((origin+start) / stream.time_base), stream=stream,
                    backward=True, any_frame=False)
        found = False
        for frame in source.decode(stream):
            elapsed = timestamp(frame)-origin
            if elapsed > end:
                break
            if elapsed < start or elapsed - previous < 1/30 - 1e-4:
                continue
            found = True
            offset += 1
            previous = elapsed
            yield offset, elapsed, frame
        if not found:
            raise InvalidMedia("Could not verify timestamps near a potential sighting.")


def batches(video, fpm, compare, extra=False, *, exhaustive=False, adaptive=False,
            windows=None, offset=0, all_frames=False):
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
        if windows is not None:
            samples = around(source, stream, windows, offset)
        elif all_frames:
            samples = sequential(source, stream, duration, fpm, False, False, every=True)
        elif fpm <= 2 and not (adaptive or extra or exhaustive):
            if not duration and source.duration and len(source.streams) == 1:
                duration = source.duration / av.time_base
            if duration and duration > 0:
                samples = spaced(source, stream, duration, fpm)
            else:
                samples = ((i, t, frame) for i, (_, t, frame) in enumerate(
                    sequential(source, stream, None, fpm, False, False), 1))
        else:
            samples = sequential(source, stream, duration, fpm, extra, exhaustive)
        batch = []
        first = True
        for number, elapsed, frame in samples:
            if pending and pending[0].done():
                yield pending.popleft().result(), duration
            batch.append((number, elapsed, frame))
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
