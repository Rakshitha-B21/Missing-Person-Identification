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

Choose 1–100 top frames (default 25). Each sampled frame contributes its best scoring face. The gallery updates during processing, retaining the highest scores across the recording with earlier timestamps winning ties. Provisional frames may disappear when better matches arrive. Wait for completion before drawing conclusions. The reference and recording name appear above the gallery.

Run the UI and API on the same computer using the loopback addresses above. The browser sends the complete recording to the local API before processing. Allow free space for both the multipart temporary file and the working copy, plus extracted frames. The default MAX_CCTV_VIDEO_BYTES limit is 200 GiB. Decoding runs sequentially for timestamp accuracy. Sampled frames are grouped into bounded chunks of up to four, smaller at high resolutions or sparse sampling rates. Up to two worker threads compare chunks concurrently and merge in recording order. Set CCTV_CHUNK_WORKERS=1 in backend/.env and restart if memory is tight or the GPU is saturated. Each API process runs one automatic job at a time.

When the saved SFace comparison contains the failed epoch-67 pilot, the optional unverified review uses the 0.50 diagnostic cutoff after acknowledgement. It shows possible candidates or an inconclusive outcome. It cannot confirm presence or absence. The following calibrated outcomes apply only to searches with a passing profile.

 Time groups indicate adjacent detections, not unique individuals. Scores are cosine similarities, not probabilities. Inspect original frames and independently verify candidates. Confirm sighting changes the displayed status for this session only. No qualifying score with usable faces gives PERSON NOT FOUND. No usable faces gives an inconclusive result. Decode and model failures give processing errors. Short appearances and poor-quality faces can be missed.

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

## Independent pair check after a failed pilot

For an existing epoch-67 pilot, run `python -m backend.app.verify_epoch67` from the repository root instead of repeating --confirm-epoch67. Use the same local environment and the existing QMUL-SurvFace Face_Verification_Test_Set. Stop the API during verification. The command reads the previous pilot features, checkpoint training labels, both MAT files and local JPGs. It uses one gallery photo per identity and sets a cutoff above the maximum impostor similarity across the entire development pilot, including the previous failed holdout. That pilot is no longer an independent test.

The verification command assumes shared numeric identity prefixes across splits. It checks labels against those prefixes, excludes both training and pilot identities and requires at least 1,000 retained pairs per class as a local minimum. It processes each distinct retained image once using the existing evaluation transform. Progress appears in the terminal. The report is in backend/data/epoch67-verification.json unless MISSING_PERSON_DATA changes the destination.

The local screening rule requires zero observed false accepts and at least one genuine acceptance. This is a weak screening check, not a minimum recall guarantee. A completed failed check removes the active profile. A successful check saves a profile for candidate review. The UI reports the measured genuine acceptance rate. A low rate means many appearances may be missed. Do not tune the cutoff using these test outcomes or use the results as proof of presence or absence. Validate separately on authorized CCTV recordings before operational use.

## Optional epoch-67 fine-tuning experiment

Run `python -m backend.app.finetune` from the project root in the model environment with the local training, identification and verification sets. This reads checkpoints/resnet50_epoch67.pth and creates checkpoints/resnet50_metric.pth exclusively. No downloaded weights are needed. Training uses up to four training images per eligible identity. The backbone and batch-normalization statistics stay fixed. Three passes update the projection, batch-normalization parameters and classifier with cosine batch-hard triplet loss plus a weighted classification loss. Features are cached in memory. This trades training flexibility for lower CPU cost.

The command then extracts fresh pilot embeddings in a temporary directory, followed by the separate pair check if the pilot produces a usable cutoff. No original pilot files are replaced. A failed pilot ends before a pair report can be produced. Use `python -m backend.app.finetune --verify-only` to restart interrupted evaluation without retraining. The pair report is metric-verification.json in the configured data folder. Inspect both error rates. The model may perform worse than the original. Screening does not demonstrate adequate CCTV recall or establish identity.

Only after a passing check, set AUTOMATIC_MODEL=metric in backend/.env and restart the API to try candidate review locally. The API requires a matching metric-cutoff.json. Remove this setting to restore epoch 67 and its own calibration requirements. Manual Review needs neither profile.

## Paired contrastive experiment

Run `python -m backend.app.finetune --contrastive` from the project root. It starts from epoch 67, freezes the backbone, and trains the projection with a temperature-scaled contrastive loss on paired images for ten passes. The old classifier is unused in this experiment. Use only the embeddings. The new checkpoint is checkpoints/resnet50_contrastive.pth. Once it exists, restart evaluation with `python -m backend.app.finetune --contrastive --verify-only`.

The command caches the new pilot and writes contrastive-comparison.json under the configured data folder. It compares available baselines on identically ordered pilot images. Each false-match limit is a maximum empirical rate on pilot comparisons. Ties can lower the observed rate. These are diagnostic results, not independent validation or estimates of video-level accuracy. The pilot screening rule remains unchanged. If it fails, the independent check does not run. A passing independent check writes a separate contrastive-cutoff.json. Review the measured miss rate and evaluate authorized CCTV samples before considering local candidate review. AUTOMATIC_MODEL=contrastive selects this checkpoint only for automatic searches after API restart.

## Fast scan

In unverified review, check Fast scan to use the OpenCV YuNet 2023mar model for both reference and recording. The first run downloads a SHA-256 checked 233 KB model from OpenCV Zoo to the local data folder. No recording or photo goes to the model host. Detection uses a maximum side of 640 pixels. Landmarks are mapped back to the original for alignment and original frames are retained. Small faces may be missed. Turn Fast scan off to use RetinaFace. YuNet detection runs on CPU. ResNet uses CUDA when available. The API caps OpenCV threads at two after enabling Fast scan to limit contention. Server time includes setup, processing and queue wait but excludes upload and browser rendering. The pilot results do not measure this detector.
