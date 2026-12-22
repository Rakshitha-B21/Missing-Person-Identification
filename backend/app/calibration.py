"""Offline, exploratory calibration for the existing epoch-67 pilot exports."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]



def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def calibrate(folder):
    import numpy as np

    def load(name):
        return np.load(folder / (name + ".npy"), allow_pickle=False)

    def unit(split):
        x = load(split + "_features").astype("float64")
        if x.ndim != 2 or x.shape[1] != 512 or not np.isfinite(x).all():
            raise ValueError("Expected finite 512-dimensional features.")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if np.any(norms < 1e-8):
            raise ValueError("Empty embedding.")
        return x / norms

    gallery, probes, negatives = map(unit, ("gallery", "mated_probe", "unmated_probe"))
    labels, truth = load("gallery_ids").reshape(-1), load("mated_probe_ids").reshape(-1)
    if len(labels) != len(gallery) or len(truth) != len(probes):
        raise ValueError("Features and labels do not agree.")
    ids = np.intersect1d(labels, truth)
    if len(ids) < 20 or len(negatives) < 100:
        raise ValueError("Too few pilot identities or negative examples.")
    rng = np.random.default_rng(67)
    rng.shuffle(ids)
    rng.shuffle(negatives)

    def scores(group, unknown):
        # One reference per identity, like a single-photo query.
        refs = np.stack([gallery[np.flatnonzero(labels == label)[0]] for label in group])
        selected = np.isin(truth, group)
        same = truth[selected, None] == group[None, :]
        matrix = probes[selected] @ refs.T
        return matrix[same], np.concatenate([matrix[~same], (unknown @ refs.T).ravel()])

    fit, test = np.array_split(ids, 2)
    first, second = np.array_split(negatives, 2)
    pos, neg = scores(fit, first)
    genuine, other = scores(test, second)
    # Deliberately conservative pilot rule: zero observed fit-set false accepts.
    cutoff = float(np.max(neg)) + 1e-6
    if not 0 < cutoff <= 1 or not np.any(pos >= cutoff):
        raise ValueError("No useful conservative cutoff on the development split.")
    return dict(threshold=cutoff, fit_genuine=len(pos), fit_negative=len(neg),
                heldout_genuine=len(genuine), heldout_negative=len(other),
                accepted_genuine=int((genuine >= cutoff).sum()),
                accepted_negative=int((other >= cutoff).sum()))


if __name__ == "__main__":
    import argparse
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/.env")
    PROFILE = Path(os.getenv("MISSING_PERSON_DATA", ROOT / "backend/data")).resolve() / "pilot-cutoff.json"
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--extract", action="store_true", help="Generate a fresh pilot from QMUL-SurvFace.")
    mode.add_argument("--confirm-epoch67", action="store_true",
                        help="Confirm these exports came from the local epoch-67 checkpoint.")
    args = parser.parse_args()
    checkpoint = ROOT / "checkpoints/resnet50_epoch67.pth"
    folder = ROOT / "resnet15/official_results/resnet50_pilot_matched_100"
    if args.extract:
        import sys
        import tempfile
        sys.path.insert(0, str(ROOT / "resnet15"))
        import official_evaluation as pilot
        pilot.CHECKPOINT = checkpoint
        with tempfile.TemporaryDirectory() as scratch:
            pilot.OUTPUT = Path(scratch) / "epoch67"
            pilot.run_extraction(8, pilot.DEFAULT_UNMATED_LIMIT, 42)
            report = calibrate(pilot.OUTPUT)
    else:
        report = calibrate(folder)
    report["sha256"] = digest(checkpoint)
    print(json.dumps(report, indent=2))
    if report["accepted_genuine"] == 0 or report["accepted_negative"] > 0:
        PROFILE.unlink(missing_ok=True)
        raise SystemExit("Held-out check failed. Search disabled. Review model and validation data.")
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    temp = PROFILE.with_suffix(".tmp")
    temp.write_text(json.dumps(report), encoding="utf-8")
    temp.replace(PROFILE)
    print("Pilot profile saved. This is not a validated CCTV operating point.")
