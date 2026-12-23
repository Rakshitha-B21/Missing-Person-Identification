"""OpenCV SFace for unverified review. Never mix its vectors with ResNet."""
import threading

from .face_pipeline import FacePipeline, InvalidMedia, Observations, cosine


# OpenCV's LFW retrieval point (DNN face tutorial). Used for scheduling only.
SCREEN = .363


class SFacePipeline(FacePipeline):
    device = "cpu"
    temporal = True
    minimum_size = 24

    def __init__(self, checkpoint, quick_base):
        import cv2
        from .compare_sface import SHA
        from .calibration import digest
        if digest(checkpoint) != SHA:
            raise InvalidMedia("SFace model checksum failed. Replace the invalid model file.")
        self.init_detector(quick_base)
        self.model = cv2.FaceRecognizerSF_create(str(checkpoint), "")
        self.lock = threading.Lock()

    def align_detection(self, bgr, face):
        import numpy as np
        pts = face.landmarks
        if not pts:
            return None
        eyes = sorted((pts["left_eye"], pts["right_eye"]))
        mouth = sorted((pts["mouth_left"], pts["mouth_right"]))
        x, y, right, bottom = face.bounding_box
        row = np.float32([x, y, right-x, bottom-y, *eyes[0], *eyes[1],
                          *pts["nose"], *mouth[0], *mouth[1], 1.])
        if not np.isfinite(row).all() or eyes[1][0] - eyes[0][0] < 1:
            return None
        with self.lock:
            return self.model.alignCrop(bgr, row)

    def embedding(self, crop):
        import cv2
        import numpy as np

        def unit(raw):
            vector = np.asarray(raw, dtype=np.float32).ravel()
            norm = np.linalg.norm(vector)
            if vector.shape != (128,) or not np.isfinite(norm) or norm < 1e-8:
                raise InvalidMedia("Invalid SFace embedding.")
            return vector / norm

        bgr = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR)
        # SFace expects aligned BGR pixels. Normalize each view before averaging.
        with self.lock:
            regular = unit(self.model.feature(bgr))
            mirrored = unit(self.model.feature(cv2.flip(bgr, 1)))
        return unit(regular + mirrored)

    def batch(self, images, detail=False, reference=False):
        groups = []
        for image in images:
            crops, detected = self.prepare(image, detail=True, reference=reference)
            rows = [(self.embedding(im), im, quality) for im, quality in crops if quality["aligned"]]
            groups.append(Observations(rows, detected, detected-len(rows)))
        return groups


def same_track(a, b, threshold):
    """Require two individually qualified faces with consistent appearance and motion."""
    import math
    left, right = a[0], b[0]
    dt = right["seconds"] - left["seconds"]
    if not 0 < dt <= 1.5:
        return False
    x, y, w, h = left["box"]
    xx, yy, ww, hh = right["box"]
    distance = math.hypot(x+w-xx-ww, y+h-yy-hh)/2
    scale = max(left["size"], right["size"])
    if distance > scale * (1 + 8*dt):
        return False
    return cosine(a[3], b[3]) >= threshold


def corroborate(chunks, threshold):
    # At most one unconfirmed full-resolution frame and one previous descriptor.
    pending = previous = None
    for batch, duration in chunks:
        output = []
        for trace, best in batch:
            if best is not None:
                best[0]["seconds"] = trace["seconds"]
            supported = best is not None and previous is not None and same_track(previous, best, threshold)
            if pending and (best or trace["seconds"] - pending[0]["seconds"] > 1.5 or trace["ambiguous"]):
                old, candidate = pending
                pending = None
                candidate[0]["qualifies"] = supported
                output.append((old, candidate if supported else None))
            if best:
                previous = (best[0], None, None, best[3])
                if not supported:
                    pending = (trace, best)
                    continue
            elif trace["ambiguous"]:
                previous = None
            output.append((trace, best))
        if output:
            yield output, duration
    if pending:
        trace, best = pending
        best[0]["qualifies"] = False
        yield [(trace, None)], duration


def verified_batches(video, fpm, compare, threshold, adaptive, exhaustive):
    from .recording import batches
    if exhaustive:
        yield from corroborate(batches(video, fpm, compare, all_frames=True), threshold)
        return

    # OpenCV's SFace LFW screening point only schedules closer inspection.
    # It can never admit an image into the gallery.
    offset = 0
    duration = None
    found = False
    for retry in (False, True):
        short = duration and duration <= 60 and fpm < 60
        if retry and (found or not (adaptive or short)):
            break
        centers = []
        rate = max(60 if short else 0, fpm * 4) if retry else fpm
        for batch, duration in batches(video, rate, compare, adaptive=retry):
            probes = []
            for trace, _ in batch:
                offset += 1
                trace.update(frame=offset, probe=True, extra=retry)
                for face in trace["faces"]:
                    face["qualifies"] = False
                if any(row["score"] >= SCREEN for row in trace["faces"]):
                    centers.append(trace["seconds"])
                probes.append((trace, None))
            yield probes, duration
        if centers:
            details = batches(video, fpm, compare, extra=True, windows=centers, offset=offset)
            for batch, duration in corroborate(details, threshold):
                offset += len(batch)
                found = found or any(best is not None for _, best in batch)
                yield batch, duration
