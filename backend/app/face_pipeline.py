"""One preprocessing and embedding path for reference images and decoded frames."""
from dataclasses import dataclass
from functools import lru_cache
import logging
import math
import sys
import threading

from .calibration import ROOT

log = logging.getLogger("uvicorn.error")


class InvalidMedia(Exception):
    pass


@dataclass
class Observations:
    rows: list
    detected: int
    rejected: int


def cosine(left, right):
    import numpy as np
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise InvalidMedia("Incompatible reference and frame embeddings.")
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not math.isfinite(scale) or scale < 1e-12:
        raise InvalidMedia("Invalid embedding. Check the checkpoint.")
    value = float(a @ b) / scale
    if not math.isfinite(value):
        raise InvalidMedia("Non-finite similarity.")
    return value


class FacePipeline:
    minimum_size = 16

    def init_detector(self, quick_base):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        if quick_base is None:
            from run_missing_person_search import load_retinaface_functions
            self.detect, _, self.crop, _, self.align = load_retinaface_functions()
            self.detail = self.detect
        else:
            from RetinaFace.src.aligner import align_face
            from RetinaFace.src.cropper import crop_face
            from .quick_detector import build_detector
            self.crop, self.align = crop_face, align_face
            try:
                self.detect = build_detector(quick_base)
                self.detail = build_detector(quick_base, max_side=1280)
            except (OSError, ValueError, AttributeError) as exc:
                raise InvalidMedia("Could not load YuNet. Check your connection or turn off Fast scan.") from exc

    def __init__(self, checkpoint, quick_base):
        import torch
        self.init_detector(quick_base)
        from run_missing_person_search import load_model, build_transform
        self.transform = build_transform()
        self.lock = threading.Lock()
        try:
            self.model = load_model(checkpoint, expected_epoch=67 if checkpoint.name == "resnet50_epoch67.pth" else None)
        except (OSError, RuntimeError, ValueError) as exc:
            raise InvalidMedia("Checkpoint failed verification. Check its epoch, architecture and state dictionary.") from exc
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.model.to(self.device)
        except torch.cuda.OutOfMemoryError:
            self.cpu()
        log.info("Loaded %s on %s, 512-D ResNet-50", checkpoint.name, self.device)

    def cpu(self):
        import torch
        self.device = torch.device("cpu")
        self.model.cpu()
        torch.cuda.empty_cache()
        log.warning("CUDA memory exhausted. Continuing on CPU.")

    def align_detection(self, bgr, face):
        return self.align(bgr, face.landmarks, output_size=112)

    def prepare(self, image, detail=False, reference=False):
        import cv2
        import numpy as np
        from PIL import Image
        bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        detect = self.detail if detail else self.detect
        faces = detect(bgr, .8)
        # Adjust contrast only for locating landmarks, never for the embedding.
        def can_align(face):
            x, y, right, bottom = face.bounding_box
            return bool(face.landmarks) and min(right - x, bottom - y) >= 32

        if (detail or reference) and len(faces) <= 1 and not any(map(can_align, faces)):
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.).apply(lab[:, :, 0])
            retry = self.detail(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), .8)
            if not faces or any(map(can_align, retry)):
                faces = retry
        if reference and len(faces) != 1:
            raise InvalidMedia("Choose a reference with exactly one clear face.")
        crops = []
        for face in faces:
            x, y, right, bottom = map(int, face.bounding_box)
            size = min(right-x, bottom-y)
            if size < self.minimum_size or (reference and size < 32):
                continue
            aligned = self.align_detection(bgr, face)
            fallback = aligned is None
            if fallback:
                if size < 32:
                    continue
                from run_missing_person_search import extract_face_crop
                aligned = extract_face_crop(bgr, face, self.crop, self.align, .30, .30)
            if aligned is None or not aligned.size:
                continue
            # Extremely small crops can still help inspection, never confirmation.
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            if gray.std() < 1:
                continue
            quality = {"size": size, "box": [x, y, right, bottom], "aligned": not fallback,
                       "limited": size < 32 or fallback,
                       "brightness": round(float(gray.mean()), 1),
                       "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)}
            crops.append((Image.fromarray(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)), quality))
        return crops, len(faces)

    def batch(self, images, detail=False, reference=False):
        import torch
        import numpy as np
        from run_missing_person_search import embed_images
        prepared = [self.prepare(image, detail, reference) for image in images]
        groups = [Observations([], n, n-len(crops)) for crops, n in prepared]
        flat = [(index, im, q) for index, (crops, _) in enumerate(prepared) for im, q in crops]
        for start in range(0, len(flat), 16):
            part = flat[start:start+16]
            tensor = torch.stack([self.transform(im) for _, im, _ in part])
            with self.lock, torch.inference_mode():
                try:
                    features = embed_images(self.model, tensor.to(self.device)).cpu().numpy()
                except torch.cuda.OutOfMemoryError:
                    self.cpu()
                    features = embed_images(self.model, tensor).numpy()
            if features.shape != (len(part), 512):
                raise InvalidMedia("Expected one 512-dimensional embedding per face.")
            for (index, im, quality), vec in zip(part, features):
                norm = np.linalg.norm(vec)
                if not np.isfinite(norm) or norm < 1e-8:
                    raise InvalidMedia("Invalid model output. Check checkpoint compatibility.")
                groups[index].rows.append((vec / norm, im, quality))
        return groups

    def __call__(self, image, reference=False):
        return self.batch([image], detail=True, reference=reference)[0].rows


@lru_cache(maxsize=1)
def encoder(checkpoint, signature, quick_base=None):
    if checkpoint.name == "sface-2021dec.onnx":
        from .sface import SFacePipeline
        return SFacePipeline(checkpoint, quick_base)
    return FacePipeline(checkpoint, quick_base)
