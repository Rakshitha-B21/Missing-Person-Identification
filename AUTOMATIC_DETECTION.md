# Automatic Missing Person Detection

Manual review stays local and opens by default. Only Start Search in the automatic tab uploads the selected photo and recording to the authenticated API. Use only authorized material. Run one server process on a private machine.

## Setup from the repository root

Use Python 3.11 or 3.12 and your existing model environment. Keep ADMIN_API_KEY in backend/.env. Keep checkpoints/resnet50_epoch67.pth and all private data out of Git.

```powershell
python -m pip install -r backend/requirements-automatic.txt
$env:AUTOMATIC_MODEL="sface"
python -m uvicorn backend.app.main:app --env-file backend/.env --host 127.0.0.1 --port 8000
```

SFace uses OpenCV's local recognition model and checks its SHA-256 before loading it. The first run may download SFace and YuNet. The original ResNet checkpoint is only required by the ResNet route. To keep SFace selected after reopening PowerShell, set `AUTOMATIC_MODEL=sface` in backend/.env. The legacy failed epoch-67 pilot with an existing SFace comparison also routes unverified searches to SFace. Passing ResNet profiles and the separate manual and experimental workflows are preserved.

In another PowerShell window from the project root run

```powershell
Set-Location frontend
npm install
$env:VITE_API_URL="http://127.0.0.1:8000"
node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173 --strictPort
```

Open http://127.0.0.1:5173 and authenticate. Use a clear single-face JPG, PNG or WebP. Select MP4, WebM, MKV, MOV or AVI and choose how many frames per minute to inspect. Denser sampling can catch shorter appearances and increases processing time, disk use and opportunities for false alarms. RetinaFace may need to download its weights on first use.

## SFace search and verification

The default scan checks two timestamps per minute. For each promising comparison it examines nearby footage up to 1.5 seconds before and after, merging overlapping intervals. This keeps the two initial checks separate from the extra verification work. A short recording of up to one minute without a supported candidate gets a denser retry. On a longer recording, use Adaptive scan for additional coverage. Sparse scans can miss a brief appearance entirely. To check every decoded frame, enable Adaptive scan and Every frame on retry. In SFace mode this setting uses a single sequential pass over every frame.

The reference and candidate share OpenCV five-landmark alignment and 112-pixel BGR inputs. The encoder averages unit embeddings for the aligned face and its reflection, then normalizes the resulting 128-dimensional vector. OpenCV's [SFace screening value on LFW](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html) of 0.363 can schedule closer inspection and supply context. Every displayed face must independently score at least 0.50 against the reference. A second observation must pass the same cutoff and agree in motion and appearance. Multiple faces at or above the cutoff exclude that frame.

For faces at least 32 pixels across, the time limit between qualifying observations is 1.5 seconds. For an aligned, unclipped face 24–31 pixels across, the second hit must come within 0.25 seconds, overlap by at least 50% intersection over union and have a distinct embedding with cosine at least 0.50 to the first. Each small hit also needs a compatible 32-pixel or larger observation within half a second. This larger view needs overlap of at least 30%, cosine at least 0.50 to the small face, and reference cosine at least 0.363. A below-cutoff view only supplies context and never enters the gallery. Supported small faces retain `limited: true` in the log and carry `track_supported: true` for unverified review.

These are review criteria. There is no CCTV-validated probability of identity. The older SFace pilot used resized crops without alignment, so its rates do not represent this pipeline.

A sparse search with no supported candidate reports **No Reliable Match Found**. **PERSON NOT FOUND · All frames checked** means the complete pass finished and no eligible comparison reached even the screening score. Missed detections remain possible. Insufficient face detail, ambiguity and processing failures have separate outcomes.

Run the opt-in test with the repository's actual video, reference panel and negative control from the project root. It verifies the selected time interval and position independently of similarity. It does not train a model or save subject images to the repository.

```powershell
python -m backend.tests.cctv_regression
python -m backend.tests.cctv_regression --all-frames
```

## ResNet search and investigation

Use `python -m backend.app.calibration --confirm-epoch67` only with pilot features made from the same weights. Use `--extract` to re-extract pilot features. These commands apply only to the original ResNet workflow.

The default search samples twice per minute, keeps the five best qualifying frames and skips automatic retries. For indexed recordings with a known duration, the scanner seeks near the midpoint of each half-minute and decodes forward to the sample. It also divides a short final minute into equal slots. A 24-second clip has targets at 6 and 18 seconds. The displayed times come from decoded timestamps relative to the first video frame. Sparse sample numbers are positions in the sampling schedule. If duration is unavailable, the scanner streams forward from the first frame at the selected interval.

A brief appearance can fall between samples. For a short clip increase the rate to 60 frames per minute. Under **Scan options**, Adaptive scan uses sequential decoding and retries at up to four times the selected rate when nothing qualifies. Every frame on retry checks all skipped frames and can be slow. Each pass streams from disk without loading the whole recording into memory.

A passing profile can show **PERSON NOT FOUND · Sampled frames only** when there are eligible faces and no qualifying score. With a failed pilot the review screen shows **No Reliable Match Found**. Neither result rules out an appearance. The app reports insufficient detail and ambiguous comparisons as inconclusive, and reports decoding failures separately.

Open **Processing details** to check the detector, actual processing device, checkpoint filename and SHA-256. **Download scan log** exports samples.jsonl for the completed job. Each line has a frame number, seconds, pass flag, detected and rejected counts, and scores and quality measurements for usable faces. Sort by seconds for timeline order. Brightness is mean grayscale intensity. Sharpness is Laplacian variance, which varies by resolution. Neither is identity confidence. This sensitive file is stored with the job. Remove old job folders under your retention policy.

### Local control with your weights

From the project root run

```powershell
python -m backend.app.check_match
```

This checks the strict epoch-67 load, cosine consistency of a repeated input and two adjacent crops of one track in the bundled cctv_test.mp4. It reports raw scores without asserting identity. To inspect the first frame at or after a known appearance, supply your own local filenames and time in seconds. For example, for a sighting at 19.37 seconds run

```powershell
python -m backend.app.check_match --reference ".\query_person.jpeg" --video ".\cctv.mp4" --at 19.37
```

YuNet is the diagnostic default. Add --retina for RetinaFace. Compare the source coordinates with the person you marked. A missing box points to detection. A rejected box points to crop size or alignment. A usable box with a low score points to recognition or image quality. Multiple comparisons can occur in a frame. Do not assume the highest-scoring box corresponds to the marked person.

The repository defines a ResNet-50 with a normalized 512-dimensional projection and a linear classifier trained with cross-entropy. No ArcFace checkpoint or ArcFace margin loss is bundled. The app checks architecture, epoch for epoch 67, identity mapping, strict state dictionary and output shape. To pin a trusted file set EXPECTED_CHECKPOINT_SHA256 in backend/.env to its full hash. Change it when intentionally switching models. The saved pilot assumes the original epoch-67 features. Do not reuse it with unrelated weights.

### Detection and score handling

Reference and video use RGB input, BGR detection, the same five-point alignment or fallback crop, RGB conversion, 112 by 112 resizing, channel normalization with mean and standard deviation 0.5, and an L2-normalized embedding. Cosine is computed from the original vectors. Detection may retry with local contrast enhancement when the first attempt yields no usable landmarks, while embedding always uses original pixels. A reference must contain one detected face with at least a 32-pixel short edge. Boxes under 16 pixels, flat images and unalignable tiny crops are rejected. Aligned faces of 16–31 pixels and larger fallback crops are inspection only. An unalignable reference stops the search before video processing. These are quality heuristics, not validated accuracy guarantees. YuNet uses up to 1280 pixels for references, sparse scans and adaptive retries. At higher rates it uses 640 pixels on the first video pass. CUDA memory exhaustion triggers CPU fallback.

### Optional independent review calibration

If the original strict calibration fails, the existing saved review cutoff remains diagnostic. For an optional review-only operating point choose a per-pair false acceptance budget before inspecting any holdout results. For example, for a 0.1% development limit use

```powershell
python -m backend.app.verify_epoch67 --review-limit 0.001
```

This requires the previous epoch-67 pilot files from the same model plus the official verification pairs. The program selects the cutoff on the pilot, excludes known training and pilot identities from verification using numeric identity prefixes, then checks the fixed cutoff once. Do not tune against this holdout. It saves epoch67-review-report.json and only writes epoch67-review.json if the observed false rate stays within budget and there are genuine acceptances. This screening check does not guarantee useful recall. A failed run leaves active profiles unchanged. A passing result is bound to the checkpoint and can only enable unverified review. A pairwise rate on cropped faces does not measure the risk of a false alert during a long recording. Validate separately on labeled CCTV from the intended cameras.

## Interpreting the output

The model compares normalized 512-dimensional embeddings. The pilot splits known identities into two groups and partitions unknown images. It picks a cutoff just above the largest development impostor score and requires genuine acceptances on both splits and zero observed held-out false acceptances. A failed check needs model and data review. Do not substitute classification accuracy or a TPIR value. The pilot cannot establish CCTV accuracy. Before operational use, evaluate independent recordings with and without the target, including low light, blur, off-axis views and different cameras. Measure false alerts per recording and missed sightings.

Choose 1–100 top frames (default 5). The gallery accepts a frame only when one eligible face passes the existing cosine cutoff. It excludes frames with multiple qualifying faces. Limited and below-cutoff comparisons stay in the private scan log without separate crops. Each retained frame has a timestamp, an unverified face crop and the original frame, which can contain bystanders. Results rank by raw cosine with earlier timestamps winning ties. The gallery updates during processing and removes lower-ranked frames as better candidates arrive.

Run the UI and API on the same computer using the loopback addresses above. The browser sends the complete recording to the local API before processing. Allow free space for both the multipart temporary file and the working copy, plus extracted frames. The default MAX_CCTV_VIDEO_BYTES limit is 200 GiB. One or two samples per minute use keyframe seeking when stream metadata permits. Denser and adaptive scans decode sequentially. Sampled frames are grouped into bounded chunks of up to four, smaller at high resolutions or sparse sampling rates. Up to two worker threads compare chunks concurrently and merge in recording order. Set CCTV_CHUNK_WORKERS=1 in backend/.env and restart if memory is tight or the GPU is saturated. Each API process runs one automatic job at a time.

The unverified path requires acknowledgement. A candidate is a prompt for review. Neither identity nor absence can be established from a cosine score alone.

Time groups indicate nearby retained frames. Scores are cosine similarities, not identity probabilities. Independently verify candidates. Confirm sighting changes only the displayed status for the selected frame in this session.

Automatic jobs use MISSING_PERSON_DATA (default backend/data) under automatic/<job-id>. Source uploads are removed after processing. Reference previews, candidate PNGs, crop JPGs and job.json remain on disk until removed. Restrict access to this folder, follow your retention policy and clean up interrupted jobs. Signing out does not delete server files. Download needed evidence before leaving the session.

### Windows file locks during automatic searches

Run a single Uvicorn process. The API serves live progress from memory and keeps a pending.json marker to detect interrupted searches. It saves job.json once when processing ends, with short retries for temporary file locks. A persistent save failure reports a storage error. After updating the backend, restart it and submit any failed search again.

If Windows still denies access, check that your account can write to the data directory and that the drive has space. Use a private, unsynced directory for sensitive recordings. Changing MISSING_PERSON_DATA also changes where the API looks for the existing calibration files and detector weights.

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

In unverified review, Fast scan defaults to the OpenCV YuNet 2023mar model for both reference and recording. The first run downloads a SHA-256 checked 233 KB model from OpenCV Zoo to the local data folder. No recording or photo goes to the model host. Landmarks are mapped back to the original for alignment and original frames are retained. Small faces may be missed. Turn Fast scan off to use RetinaFace. YuNet detection runs on CPU. SFace uses OpenCV on CPU. ResNet uses CUDA when available. The API caps OpenCV threads at two after enabling Fast scan to limit contention. Server time includes setup, processing and queue wait but excludes upload and browser rendering. The pilot results do not measure this detector.
