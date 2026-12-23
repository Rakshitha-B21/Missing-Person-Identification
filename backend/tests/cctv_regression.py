"""Opt-in real CCTV test. Run from the repository root with python -m backend.tests.cctv_regression."""
import argparse
import os
from pathlib import Path
import tempfile

from PIL import Image

from backend.app.automatic import analyze
from backend.app.calibration import ROOT
from backend.app.compare_sface import weights
from backend.app.sface import SFacePipeline


def exercise(portrait, clip, negative, data, exhaustive=False):
    data.mkdir(parents=True, exist_ok=True)
    pipeline = SFacePipeline(weights(data), data)
    for present, photo in ((True, portrait), (False, negative)):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with Image.open(photo) as image:
                # The first panel is the query photo, not a video crop.
                ref = image.crop((44, 40, 460, 534)) if present else image
                ref.convert("RGB").save(folder / "reference", format="PNG")
            result = analyze(folder, clip, pipeline, .5, 2, lambda **kw: None, exhaustive=exhaustive)
            frames = result["frames"]
            print("Expected presence" if present else "Distractor control",
                  result["outcome"], result["samples"], "frames checked",
                  [round(f["seconds"], 3) for f in frames])
            if exhaustive:
                assert result["fully_checked"] and result["samples"] == 677
            if present:
                # Labeled subject is to the left of the backpack wearer in this interval.
                assert result["outcome"] == "review" and 2 <= len(frames) <= 5
                # The track is visible just before 18 s, including source frames 499/500.
                assert all(17.8 <= f["seconds"] <= 21 and f["box"][2] < 400 for f in frames)
                assert all(f["aligned"] and f["score"] >= .5 and f["qualifies"] for f in frames)
                assert all(not f["limited"] or f["track_supported"] for f in frames)
                for frame in frames:
                    for name, ext in (("frame", "png"), ("crop", "jpg")):
                        with Image.open(folder / f"{name}-{frame['frame']}.{ext}") as saved:
                            saved.verify()
            else:
                assert result["outcome"] == ("not_found" if exhaustive else "no_candidates")
                assert not frames and not list(folder.glob("frame-*")) and not list(folder.glob("crop-*"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-frames", action="store_true")
    flags = parser.parse_args()
    exercise(ROOT / "match_comparison.jpg", ROOT / "RetinaFace/videos/cctv_test.mp4",
             ROOT / "RetinaFace/images/test.jpg",
             Path(os.environ.get("MISSING_PERSON_DATA", ROOT / "backend/data")), flags.all_frames)
