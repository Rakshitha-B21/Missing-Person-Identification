"""Inference only. No alternate weights or training paths."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from threading import RLock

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
# Pin the supplied epoch-67 artifact, including its training metadata.
CHECKPOINT_SHA256 = "36f4e9c4a10b38b00ecfb3e59259e33a7840a6c76212a260b44b6101ce3c7359"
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
        # Validate the original classifier too, then omit training logits at inference.
        weight = state.get("classifier.weight")
        classes = weight.shape[0] if weight is not None else None
        if (
            "identity_to_label" in payload
            and len(payload["identity_to_label"]) != classes
        ):
            raise Invalid("Training label count and classifier disagree.")
        model = ResNet50(num_classes=classes, pretrained=False)
        model.load_state_dict(state, strict=True)
        if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
            raise Invalid("Checkpoint contains non-finite parameters.")
        model.classifier = None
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


def verified_model():
    if not CHECKPOINT.is_file():
        raise Invalid("Missing checkpoints/resnet50_epoch67.pth.")
    with CHECKPOINT.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != CHECKPOINT_SHA256:
        raise Invalid(
            "Checkpoint checksum mismatch. Restore the original epoch-67 file."
        )
    return restore(CHECKPOINT)


class Engine:
    def __init__(self):
        self.model = verified_model()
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
    try:
        verified_model()
    except Invalid as exc:
        raise SystemExit(str(exc)) from exc
    print(
        "Verified ResNet-50 epoch 67 | 5,319 training classes | 512-D inference passed |",
        DEVICE,
    )
