"""Offline diagnostic on existing SurvFace crops. Never writes an API profile."""
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from .calibration import ROOT, digest
from .verify_epoch67 import develop

SHA = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
       "models/face_recognition_sface/face_recognition_sface_2021dec.onnx")
SPLITS = ("gallery", "mated_probe", "unmated_probe")


def weights(base):
    path = base / "sface-2021dec.onnx"
    if not path.exists():
        print("Downloading OpenCV SFace (39 MB)", flush=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            partial = Path(tmp) / path.name
            with urllib.request.urlopen(URL, timeout=120) as src, partial.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            if digest(partial) != SHA:
                raise ValueError("Unexpected model checksum. Download rejected.")
            partial.replace(path)
    if digest(path) != SHA:
        raise ValueError("Cached SFace model failed verification.")
    return path


def extract(base, pilot, images, feature):
    for split in SPLITS:
        file = split + "_filenames.txt"
        names = (pilot / file).read_text(encoding="utf-8-sig").splitlines()
        if not names or any(Path(n).name != n or "/" in n or chr(92) in n or
                            not n.lower().endswith(".jpg") for n in names):
            raise ValueError(f"Invalid pilot filenames in {file}")
        rows = []
        for i, name in enumerate(names, 1):
            vector = np.asarray(feature(images / split / name)).reshape(-1)
            if vector.size != 128 or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8:
                raise ValueError(f"Invalid SFace feature for {name}")
            rows.append(vector)
            if i % 200 == 0 or i == len(names):
                print(f"{split} {i}/{len(names)}", flush=True)
        shutil.copyfile(pilot / file, base / file)
        np.save(base / (split + "_features.npy"), np.stack(rows))


def main():
    import cv2
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/.env")
    base = Path(os.getenv("MISSING_PERSON_DATA", ROOT / "backend/data")).resolve()
    base.mkdir(parents=True, exist_ok=True)
    pilot = ROOT / "resnet15/official_results/resnet50_pilot_matched_100"
    images = ROOT / "dataset/QMUL-SurvFace/Face_Identification_Test_Set"
    report = {"epoch67": {}, "sface": {}}
    develop(pilot, report["epoch67"])
    key = "-".join(digest(pilot / (s + "_filenames.txt"))[:12] for s in SPLITS)
    output = base / ("sface-crops-v1-" + key)
    if not output.exists():
        recognizer = cv2.FaceRecognizerSF_create(str(weights(base)), "")
        def feature(path):
            crop = cv2.imread(str(path))
            if crop is None:
                raise ValueError(f"Unreadable crop: {path}")
            return recognizer.feature(cv2.resize(crop, (112, 112))).copy()
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            folder = Path(tmp) / "features"
            folder.mkdir()
            extract(folder, pilot, images, feature)
            folder.rename(output)
    develop(output, report["sface"], dimensions=128)
    path = base / "sface-comparison.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Pilot only. Resized crops without landmark realignment. CCTV accuracy unknown.")
    for name, stats in report.items():
        print(name)
        for row in stats["equal_limits"]:
            print(f"False limit {row['limit']:.3%} observed {row['false']:.5%} genuine {row['genuine']:.3%}")
    print("Saved", path)


if __name__ == "__main__":
    main()
