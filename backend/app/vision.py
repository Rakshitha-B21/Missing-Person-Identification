"""Inference only. No alternate weights or training paths."""

import os

from threading import RLock
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from resnet15.model import ResNet50
from resnet15.test_checkpoint import load_checkpoint
from run_missing_person_search import (
    build_transform,
    embed_images,
    extract_face_crop,
    load_retinaface_functions,
)

os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "tensorflow")
inference_lock = RLock()
ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / os.getenv(
    "MISSING_PERSON_CHECKPOINT", "checkpoints/resnet50_epoch67.pth"
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Invalid(ValueError):
    pass


def validate(v):
    if (
        v.ndim != 2
        or v.shape[1] != 512
        or not torch.isfinite(v).all()
        or not torch.allclose(v.norm(dim=1), torch.ones_like(v[:, 0]), atol=1e-4)
    ):
        raise Invalid("Expected finite, unit-length 512-D embeddings.")
    return v


def restore(path):
    if not path.is_file():
        raise Invalid(
            "Missing checkpoint. Install checkpoints/resnet50_epoch67.pth and restart."
        )
    try:
        payload = load_checkpoint(path)
        state = payload.get("model_state_dict", payload.get("state_dict", payload))
        if str(payload.get("architecture", "resnet50")).lower() != "resnet50":
            raise Invalid("Unexpected architecture.")
        if "epoch" in payload and int(payload["epoch"]) != 67:
            raise Invalid("Expected epoch 67.")
        state = {k.removeprefix("module."): v for k, v in state.items()}
        # Training-only heads do not participate in feature extraction.
        for head in ("classifier", "arcface"):
            for suffix in ("weight", "bias"):
                state.pop(f"{head}.{suffix}", None)
        model = ResNet50(pretrained=False)
        model.load_state_dict(state, strict=True)
        model.to(DEVICE).eval()
        validate(
            embed_images(
                model,
                torch.linspace(-1, 1, 3 * 112 * 112, device=DEVICE).reshape(
                    1, 3, 112, 112
                ),
            )
        )
        return model
    except Invalid:
        raise
    except Exception as e:
        raise Invalid(
            "Incompatible or unreadable checkpoint. Check the ResNet-50 backbone, projection and batch normalization against Colab."
        ) from e


class Engine:
    def __init__(self):
        self.model = restore(CHECKPOINT)
        self.detect, _, self.crop, _, self.align = load_retinaface_functions()
        self.transform = build_transform()

    def faces(self, image):
        crops = []
        for d in self.detect(
            image, threshold=float(os.getenv("DETECT_THRESHOLD", ".8"))
        ):
            face = extract_face_crop(image, d, self.crop, self.align, 0.15, 0.15)
            if face is None:
                continue
            x, y, r, b = d.bounding_box
            if min(r - x, b - y) < 10:
                continue
            crops.append(
                (
                    d.bounding_box,
                    face,
                    min(r - x, b - y) < 40
                    or not d.landmarks
                    or min(x, y) <= 0
                    or r >= image.shape[1]
                    or b >= image.shape[0],
                )
            )
        for i in range(0, len(crops), 32):
            batch = crops[i : i + 32]
            inputs = torch.stack(
                [
                    self.transform(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
                    for _, f, _ in batch
                ]
            )
            vectors = (
                validate(embed_images(self.model, inputs.to(DEVICE))).cpu().numpy()
            )
            for entry, v in zip(batch, vectors):
                yield (*entry, v)

    def reference(self, img):
        faces = list(self.faces(img))
        if len(faces) != 1:
            raise Invalid("Use a photograph with exactly one visible face.")
        return faces[0][-1]


@lru_cache(maxsize=1)
def engine():
    return Engine()


def cosine(a, b):
    return float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))


if __name__ == "__main__":
    print(restore(CHECKPOINT).__class__.__name__, DEVICE, "512-D inference passed")
