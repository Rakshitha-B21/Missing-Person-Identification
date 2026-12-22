"""Use the entire previous pilot for development and separate pairs for testing."""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .calibration import ROOT, digest


def is_distractor(name):
    # The suffix is an image number, not an identity. The exporter labels these -100.
    return re.fullmatch(r"distractors_[0-9]+[.]jpg", name, re.IGNORECASE) is not None


def identity(name):
    prefix = str(name).split("_", 1)[0]
    if not prefix.isdecimal():
        raise ValueError(f"Unknown identity naming convention: {name}")
    return int(prefix)


def unit(x, dimensions=512):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != dimensions or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if (lengths < 1e-8).any():
        raise ValueError("Empty embedding")
    return x / lengths


def compare_rates(pos, neg):
    # Diagnostic only. Take the next representable score above the budget boundary
    # so ties never push the observed false-accept rate above the requested limit.
    descending = np.sort(neg)[::-1]
    rows = []
    for budget in (0., .0001, .001, .01):
        boundary = descending[int(budget * len(neg))]
        cutoff = float(np.nextafter(boundary, np.inf))
        rows.append(dict(limit=budget, cutoff=cutoff, false=float((neg >= cutoff).mean()),
                         genuine=float((pos >= cutoff).mean())))
    return rows


def develop(folder, report=None, *, dimensions=512):
    def read(split):
        names = (folder / f"{split}_filenames.txt").read_text(encoding="utf-8-sig").splitlines()
        ids = np.array([
            -100 if split == "unmated_probe" and is_distractor(Path(n).name)
            else identity(Path(n).name) for n in names
        ])
        features = unit(np.load(folder / f"{split}_features.npy", allow_pickle=False), dimensions)
        if len(ids) != len(features) or not names:
            raise ValueError("Pilot filenames and features disagree")
        return ids, features

    labels, gallery = read("gallery")
    known, mated = read("mated_probe")
    unknown, unmated = read("unmated_probe")
    if set(unknown) & set(labels) or not set(known).issubset(labels):
        raise ValueError("Check pilot identity labels before continuing")
    # Reproduce the single-reference policy, now using all pilot identities.
    ids, first = np.unique(labels, return_index=True)
    refs = gallery[first]
    scores = mated @ refs.T
    same = known[:, None] == ids[None, :]
    pos = scores[same]
    neg = np.concatenate([scores[~same], (unmated @ refs.T).ravel()])
    cutoff = float(neg.max()) + 1e-6
    usable = bool(0 < cutoff <= 1 and (pos >= cutoff).any())
    if report is not None:
        report.update(equal_limits=compare_rates(pos, neg), max_genuine=float(pos.max()), max_impostor=float(neg.max()),
                      genuine_count=len(pos), impostor_count=len(neg), usable=usable,
                      pilot_only=[dict(cutoff=t, genuine_accept_rate=float((pos >= t).mean()),
                                       false_accept_rate=float((neg >= t).mean()))
                                  for t in (.3, .5, .7, .8, cutoff)])
    elif not usable:
        raise ValueError("No usable development cutoff. Review training and pilot labels.")
    return cutoff, set(labels) | set(known) | (set(unknown) - {-100})


def pairs(folder, excluded):
    result = {}
    for kind in ("positive", "negative"):
        key = kind + "_pairs_names"
        rows = loadmat(folder / (key + ".mat"))[key]
        selected = []
        for row in rows:
            a, b = (str(np.asarray(cell).item()).strip() for cell in row)
            if any(Path(n).name != n or "/" in n or chr(92) in n for n in (a, b)):
                raise ValueError("Unexpected filename in verification data")
            # Anonymous pairs cannot establish disjoint identities for verification.
            if is_distractor(a) or is_distractor(b):
                continue
            i, j = identity(a), identity(b)
            if (i == j) != (kind == "positive") or a == b:
                raise ValueError("Pair labels inconsistent with filename identities")
            if i not in excluded and j not in excluded:
                selected.append((a, b))
        result[kind] = selected
        print(f"{kind}: retained {len(selected)} of {len(rows)}", flush=True)
    return result


def evaluate(selected, vectors, cutoff):
    def count(kind):
        rows = selected[kind]
        return sum(int(vectors[a] @ vectors[b] >= cutoff) for a, b in rows)
    genuine, other = len(selected["positive"]), len(selected["negative"])
    yes, false = count("positive"), count("negative")
    return dict(threshold=cutoff, heldout_genuine=genuine, heldout_negative=other,
                accepted_genuine=yes, accepted_negative=false,
                genuine_accept_rate=yes / genuine, false_accept_rate=false / other)


def main(candidate=False, contrastive=False, review_limit=None):
    kind = "contrastive" if contrastive else "metric"
    from dotenv import load_dotenv
    import torch
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(ROOT / "resnet15"))
    import official_evaluation as ev

    load_dotenv(ROOT / "backend/.env")
    base = Path(os.getenv("MISSING_PERSON_DATA", ROOT / "backend/data")).resolve()
    base.mkdir(parents=True, exist_ok=True)
    target = base / (f"{kind}-cutoff.json" if candidate else "pilot-cutoff.json")
    checkpoint = ROOT / "checkpoints/resnet50_epoch67.pth"
    folder = ROOT / "dataset/QMUL-SurvFace/Face_Verification_Test_Set"
    if candidate and review_limit is not None:
        raise ValueError("Review calibration requires the original epoch-67 pilot")
    if candidate:
        from unittest.mock import patch
        checkpoint = ROOT / f"checkpoints/resnet50_{kind}.pth"
        before = digest(checkpoint)
        output = base / f"{kind}-pilot-v1" / before
        if not output.exists():
            with patch.object(ev, "OUTPUT", output), patch.object(ev, "CHECKPOINT", checkpoint):
                ev.run_extraction(8, ev.DEFAULT_UNMATED_LIMIT, 42)
        else:
            print("Reusing saved candidate features", flush=True)
        comparison = {kind: {}}
        cutoff, excluded = develop(output, comparison[kind])
        splits = ("gallery", "mated_probe", "unmated_probe")
        baselines = {"epoch67_saved_pilot": ev.OUTPUT}
        metric = ROOT / "checkpoints/resnet50_metric.pth"
        if contrastive and metric.is_file():
            baselines["metric"] = base / "metric-pilot-v1" / digest(metric)
        for label, folder_path in baselines.items():
            if all((folder_path / f"{split}_filenames.txt").is_file() and
                   (folder_path / f"{split}_filenames.txt").read_text(encoding="utf-8-sig").splitlines()
                   == (output / f"{split}_filenames.txt").read_text(encoding="utf-8-sig").splitlines()
                   for split in splits):
                comparison[label] = {}
                develop(folder_path, comparison[label])
            else:
                print(f"Skipping {label}: unavailable or different image ordering.")
        report_path = base / ("contrastive-comparison.json" if contrastive else "pilot-comparison.json")
        report_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print("Pilot diagnostics only:", report_path)
        for label, stats in comparison.items():
            print(label, "max genuine", stats["max_genuine"], "max impostor", stats["max_impostor"])
            for row in stats["equal_limits"]:
                print(f"  false limit {row['limit']:.3%} observed {row['false']:.5%} genuine {row['genuine']:.3%}")
            for row in stats["pilot_only"]:
                print(f"  cutoff {row['cutoff']:.6f} genuine {row['genuine_accept_rate']:.3%} false {row['false_accept_rate']:.5%}")
        if not comparison[kind]["usable"]:
            target.unlink(missing_ok=True)
            raise SystemExit("No usable candidate cutoff. Features saved. Automatic candidate search remains disabled.")
        if digest(checkpoint) != before:
            raise RuntimeError("Candidate changed during pilot")
    elif review_limit is not None:
        # Select on the development set alone. Never retune on the held-out pairs.
        dev = {}
        _, excluded = develop(ev.OUTPUT, dev)
        point = next(row for row in dev["equal_limits"] if row["limit"] == review_limit)
        cutoff = point["cutoff"]
        if not 0 < cutoff <= 1 or not point["genuine"]:
            raise SystemExit("No candidate cutoff for this limit. Profiles unchanged.")
    else:
        cutoff, excluded = develop(ev.OUTPUT)
    print(f"Fixed development cutoff {cutoff:.8f}", flush=True)
    fingerprint = digest(checkpoint)
    state = ev.load_checkpoint(checkpoint)
    ev.validate_checkpoint_architecture(state)
    if candidate and state.get("source_sha256") != digest(ROOT / "checkpoints/resnet50_epoch67.pth"):
        raise ValueError("Candidate does not match the current source weights")
    if not candidate and state.get("epoch") != 67:
        raise ValueError("Expected an epoch-67 checkpoint")
    mapping = ev.validate_identity_mapping(state["identity_to_label"])
    excluded.update(identity(key) for key in mapping)
    selected = pairs(folder, excluded)
    if min(map(len, selected.values())) < 1000:
        raise ValueError("Too few independent pairs for the local check. Search profile unchanged.")
    names = sorted({n for rows in selected.values() for pair in rows for n in pair})
    dataset = ev.FaceDataset(folder / "verification_images", names)
    model = ev.ResNet50(num_classes=len(mapping), pretrained=False)
    model.load_state_dict(state["model_state_dict"])
    del state
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Checking {len(names)} images on {device}", flush=True)
    vectors = {}
    with torch.inference_mode():
        for step, batch in enumerate(DataLoader(dataset, batch_size=8, shuffle=False)):
            embeddings, _ = model(batch.to(device))
            start = len(vectors)
            vectors.update(zip(names[start:start + len(batch)], unit(embeddings.cpu().numpy())))
            if step % 20 == 0 or len(vectors) == len(names):
                print(f"{len(vectors)}/{len(names)} images", flush=True)
    report = evaluate(selected, vectors, cutoff)
    report.update(sha256=fingerprint, source=f"{kind}-pairs-v1" if candidate else "epoch67-pairs-v1")
    if digest(checkpoint) != fingerprint:
        raise RuntimeError("Checkpoint changed during verification")
    print(json.dumps(report, indent=2))
    def save(path):
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        temp.replace(path)
    if review_limit is not None:
        # Never promote the exploratory result to an identification profile.
        report.update(source="epoch67-review-v1", development=point, review_only=True)
        save(base / "epoch67-review-report.json")
        if report["false_accept_rate"] > review_limit or not report["accepted_genuine"]:
            raise SystemExit("Held-out review check failed. Report saved. Active profiles unchanged.")
        save(base / "epoch67-review.json")
        print("Review-only cutoff saved. This does not validate CCTV identity or absence.")
        return
    save(base / (f"{kind}-verification.json" if candidate else "epoch67-verification.json"))
    if report["accepted_negative"] or not report["accepted_genuine"]:
        target.unlink(missing_ok=True)
        raise SystemExit("Independent check failed. Automatic search disabled. Manual Review remains available.")
    save(target)
    if candidate:
        print(f"Passed screening. Check genuine_accept_rate and missed detections before opting in with AUTOMATIC_MODEL={kind} in backend/.env and restarting the API.")
        return
    print("Candidate review enabled. Check genuine_accept_rate for missed matches. CCTV accuracy remains unknown.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-limit", type=float, choices=(.0001, .001, .01),
                        help="Fit a review-only cutoff at a preselected per-comparison false accept limit.")
    main(review_limit=parser.parse_args().review_limit)
