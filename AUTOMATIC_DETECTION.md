# Automatic Missing Person Detection

Manual review stays local and opens by default. Only Start Search in the automatic tab uploads the selected photo and recording to the authenticated API. Use only authorized material. Run one server process on a private machine.

## Setup from the repository root

Use Python 3.11 or 3.12 and your existing model environment. Keep ADMIN_API_KEY in backend/.env. Keep checkpoints/resnet50_epoch67.pth and all private data out of Git.

```powershell
python -m pip install -r backend/requirements-automatic.txt
python -m backend.app.calibration --confirm-epoch67
python -m uvicorn backend.app.main:app --env-file backend/.env --host 127.0.0.1 --port 8000
```

Use --confirm-epoch67 only if resnet15/official_results/resnet50_pilot_matched_100 contains the original gallery, mated and unmated feature arrays from those exact weights. If uncertain, substitute `python -m backend.app.calibration --extract` to run the existing extractor with epoch 67 on the local QMUL-SurvFace dataset in a temporary directory. This takes longer. The new tab uses a checkpoint-bound pilot profile independent of the experimental MINIMUM_SIMILARITY setting.

In another PowerShell window from the project root run

```powershell
Set-Location frontend
npm install
$env:VITE_API_URL="http://127.0.0.1:8000"
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open http://127.0.0.1:5173 and authenticate. Use a clear single-face JPG or PNG. Select MP4, WebM, MKV, MOV or AVI and choose how many frames per minute to inspect. Denser sampling can catch shorter appearances and increases processing time, disk use and opportunities for false alarms. RetinaFace may need to download its weights on first use.

## Interpreting the output

The model compares normalized 512-dimensional embeddings. The pilot splits known identities into two groups and partitions unknown images. It picks a cutoff just above the largest development impostor score and requires genuine acceptances on both splits and zero observed held-out false acceptances. A failed check needs model and data review. Do not substitute classification accuracy or a TPIR value. The pilot cannot establish CCTV accuracy. Before operational use, evaluate independent recordings with and without the target, including low light, blur, off-axis views and different cameras. Measure false alerts per recording and missed sightings.

Every qualifying sampled frame is saved with its highest scoring face. Time groups indicate adjacent detections, not unique individuals. Scores are cosine similarities, not probabilities. Inspect original frames and independently verify candidates. Confirm sighting changes the displayed status for this session only. No qualifying score with usable faces gives PERSON NOT FOUND. No usable faces gives an inconclusive result. Decode and model failures give processing errors. Short appearances and poor-quality faces can be missed.

Automatic jobs use MISSING_PERSON_DATA (default backend/data) under automatic/<job-id>. Source uploads are removed after processing. Reference previews, candidate PNGs, crop JPGs and job.json remain on disk until removed. Restrict access to this folder, follow your retention policy and clean up interrupted jobs. Signing out does not delete server files. Download needed evidence before leaving the session.

## Regression checks

Install backend/requirements-dev.txt, automatic dependencies, frontend packages, FFmpeg and Playwright Chromium. Run from the root.

```powershell
python -m unittest discover -s backend/tests
python frontend/tests/manual_review_smoke.py
python frontend/tests/automatic_smoke.py
npm --prefix frontend run build
```

The automatic tests use synthetic media and controlled vectors. They do not measure recognition accuracy.
