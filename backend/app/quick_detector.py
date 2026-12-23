"""Thread-local OpenCV YuNet detectors for optional, unverified review."""
from types import SimpleNamespace
import threading
import tempfile
import urllib.request

from .calibration import digest

URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
       "models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
SHA = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def weights(base):
    target = base / "yunet-2023mar.onnx"
    if not target.exists():
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            from pathlib import Path
            tmp = Path(folder) / "download"
            with urllib.request.urlopen(URL, timeout=10) as response:
                tmp.write_bytes(response.read(300000))
            if digest(tmp) != SHA:
                raise ValueError("YuNet download failed checksum verification")
            tmp.replace(target)
    if digest(target) != SHA:
        raise ValueError("YuNet weights failed checksum verification")
    return target


def build_detector(base, max_side=640):
    import cv2
    path = str(weights(base))
    # Bound nested OpenCV parallelism while two chunk workers run.
    if cv2.getNumThreads() > 2:
        cv2.setNumThreads(2)
    local = threading.local()

    def detect(bgr, threshold):
        h, w = bgr.shape[:2]
        scale = min(1., max_side / max(h, w))
        width, height = max(1, round(w*scale)), max(1, round(h*scale))
        small = cv2.resize(bgr, (width, height)) if scale < 1 else bgr
        if not hasattr(local, "model"):
            local.model = cv2.FaceDetectorYN_create(path, "", (width, height), threshold)
        detector = local.model
        detector.setInputSize((width, height))
        detector.setScoreThreshold(threshold)
        _, rows = detector.detect(small)
        if rows is None:
            return []
        names = ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")
        result = []
        for row in rows:
            x, y, bw, bh = map(float, row[:4])
            box = (max(0, round(x*w/width)), max(0, round(y*h/height)),
                   min(w, round((x+bw)*w/width)), min(h, round((y+bh)*h/height)))
            points = {key: (float(a)*w/width, float(b)*h/height)
                      for key, (a, b) in zip(names, row[4:14].reshape(5, 2))}
            result.append(SimpleNamespace(bounding_box=box, landmarks=points))
        return result
    return detect
