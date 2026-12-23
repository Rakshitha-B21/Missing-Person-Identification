"""Inspect an annotated time in a private recording, or test the bundled clip."""
import argparse
import json
import os
from pathlib import Path

from .calibration import ROOT, digest
from .face_pipeline import FacePipeline, cosine


def frame_at(path, seconds):
    import av
    if not 0 <= seconds < float("inf"):
        raise ValueError("Time must be a nonnegative number of seconds.")
    with av.open(str(path), options={"protocol_whitelist": "file",
                                     "format_whitelist": "mov,avi,matroska,webm"}) as source:
        start = None
        for number, frame in enumerate(source.decode(video=0), 1):
            if frame.time is None or frame.is_corrupt:
                raise ValueError("Bad timestamps or damaged recording")
            if start is None:
                start = frame.time
            if frame.time-start >= seconds-1e-6:
                return number, frame.time-start, frame.to_image()
    raise ValueError("No frame at this timestamp.")


def main():
    from PIL import Image, ImageOps
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/.env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--at", type=float, help="Seconds from the first video frame")
    parser.add_argument("--retina", action="store_true", help="Use RetinaFace instead of YuNet")
    args = parser.parse_args()
    base = Path(os.getenv("MISSING_PERSON_DATA", ROOT / "backend/data")).resolve()
    checkpoint = ROOT / "checkpoints/resnet50_epoch67.pth"
    fingerprint = digest(checkpoint)
    if os.getenv("EXPECTED_CHECKPOINT_SHA256", "").strip().lower() not in ("", fingerprint):
        raise ValueError("Checkpoint does not match EXPECTED_CHECKPOINT_SHA256")
    print("ResNet-50 epoch 67 SHA-256", fingerprint, flush=True)
    model = FacePipeline(checkpoint, None if args.retina else base)
    if args.reference is None and args.video is None and args.at is None:
        # Adjacent frames of the same continuous track, not an identity assertion.
        path = ROOT / "RetinaFace/videos/cctv_test.mp4"
        import av
        with av.open(str(path)) as video:
            from itertools import islice
            ref, target = [f.to_image().crop((120, 50, 320, 250))
                           for f in islice(video.decode(video=0), 570, 572)]
        print("Bundled adjacent-frame control, frames 571 and 572. This is not a recognition accuracy test.")
    elif args.reference and args.video and args.at is not None:
        with Image.open(args.reference) as image:
            ref = ImageOps.exif_transpose(image).convert("RGB")
        number, seconds, target = frame_at(args.video, args.at)
        print(f"Frame {number}, {seconds:.6f} seconds. Check the face boxes against your own labels.")
    else:
        parser.error("Supply --reference, --video and --at together.")
    row = model(ref, True)
    if len(row) != 1:
        raise ValueError("Reference does not have one usable face.")
    vector = row[0][0]
    repeat = model(ref)
    if len(repeat) != 1 or cosine(vector, repeat[0][0]) < .9999:
        raise RuntimeError("Reference and recording preprocessing disagree for the same input.")
    print(f"{model.device}, {len(vector)} dimensions. Same-input check passed.")
    for detail in (False, True):
        frame = model.batch([target], detail=detail)[0]
        print("Detail" if detail else "Initial", "boxes", frame.detected, "rejected", frame.rejected)
        for emb, _, quality in frame.rows:
            print(json.dumps(dict(quality, cosine=cosine(vector, emb))))


if __name__ == "__main__":
    main()
