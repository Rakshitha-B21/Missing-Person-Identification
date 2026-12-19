# TRACE · Missing person investigation console

Search recorded video from multiple cameras using a single reference photograph. Investigators can inspect ranked candidate frames alongside source footage and record review decisions. A cosine score is **not an identity probability**. Approval records a lead only. Independent human verification is required.

## Readiness and model provenance

The service is configured for the project's **private epoch-67 ResNet-50 checkpoint**. Keep the original file outside version control. Its 326 model state entries match the repository architecture, including a 5,319-class linear head. The application checks the original file's SHA-256 digest before loading it. A different export, even with the same filename, is rejected. Keep the checkpoint read-only for the service account.

The training loss and preprocessing are not recorded in the artifact. The checked-in training script uses cross-entropy, and the project reports a separate ArcFace run. Confirm the loss and transforms against that training notebook before making claims about them. The training validation metric does not establish open-set CCTV recognition accuracy. No operating threshold has been validated.

The console replaces the old single-video web API. Existing research scripts, detector code and [research notes](PROJECT_README.md) remain available. Older local JSON jobs are not migrated. Keep prior data private and apply a separate retention plan to it. Historical results in the repository are never imported into the app.

## Local installation

Use Python 3.12, Node 22 or newer, npm and a current FFmpeg installation on Linux. PyAV wheels supply FFmpeg bindings. Use the project root as the working directory. The following shell commands target a CPU installation.

```bash
git clone --branch feature/investigator-console https://github.com/Rakshitha-B21/Missing-Person-Identification.git
cd Missing-Person-Identification
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend/requirements.txt
npm ci --prefix frontend
npm run build --prefix frontend
mkdir -p checkpoints
```

For NVIDIA deployments install a compatible CUDA PyTorch and torchvision pair in place of the CPU wheels. Recognition selects CUDA when available. RetinaFace uses TensorFlow independently and may run on CPU. On first detector use the RetinaFace package needs its own detector weights. To provision them before disconnecting the service from the internet, run this as the service account.

```bash
DEEPFACE_BACKEND_ENGINE=tensorflow python -c 'from retinaface import RetinaFace; RetinaFace.build_model()'
```

Install your trusted private file at `checkpoints/resnet50_epoch67.pth`. Keep it out of Git. Verify the weights before a real search.

```bash
python -m backend.app.vision
```

The check uses restricted PyTorch loading and validates the architecture, epoch, training label count and finite weights. It loads the entire state dictionary strictly before detaching the classifier for inference. Expected layers are torchvision ResNet-50 without its FC layer, a bias-free 2048→512 projection, BatchNorm1d and L2 normalization. Input is aligned RGB at 112×112 with mean and standard deviation 0.5 per channel. A finite unit-length 512-D smoke inference must pass. A successful check cannot establish training provenance. If incompatible, obtain the original Colab model and transforms. Never relax strict loading or substitute another model.

### Run locally on Linux

The console also starts without recognition weights for camera administration and upload. Search is disabled if the file is missing. Restart after any model change. Do not change weights during an active or resumable job.

```bash
source .venv/bin/activate
export ADMIN_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(40))')"
export COOKIE_SECURE=false
printf 'Local sign-in key: %s\n' "$ADMIN_API_KEY"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [the local console](http://127.0.0.1:8000). Use the generated key. Do not log or share it. For frontend development run `npm run dev --prefix frontend -- --host 127.0.0.1` in another terminal. The Vite proxy forwards /api to the same backend.

### Windows PowerShell

Install Python 3.12, Node.js 22, Git and FFmpeg. The following assumes the original checkpoint is in Downloads. Use a fresh checkout or skip the first command if you already have this branch.

```powershell
git clone --branch feature/investigator-console https://github.com/Rakshitha-B21/Missing-Person-Identification.git
Set-Location Missing-Person-Identification
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r backend/requirements.txt
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
New-Item -ItemType Directory -Force -Path checkpoints | Out-Null
Copy-Item "$HOME\Downloads\resnet50_epoch67.pth" -Destination ".\checkpoints\" -ErrorAction Stop
& $python -m backend.app.vision
if ($LASTEXITCODE -ne 0) { throw "Checkpoint validation failed" }
$env:ADMIN_API_KEY = & $python -c "import secrets; print(secrets.token_urlsafe(40))"
$env:COOKIE_SECURE = "false"
Write-Output $env:ADMIN_API_KEY
& $python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Go to [the local console](http://127.0.0.1:8000) and enter the generated access key. Keep the terminal open. The first search needs network access to fetch RetinaFace detector weights unless they are already cached. This is separate from the private recognition checkpoint.

### Investigation workflow

1. Register each camera with an ID, name and location.
2. Import one or more recordings. Assign the correct camera and local recording start time to each file. The browser converts local time to UTC. Camera clock drift, missing time zones and imprecise start times affect wall-clock estimates.
3. Start a case with one visible face, select recordings and choose frames per minute and minimum cosine. The default 0.50 is an uncalibrated starting value. Small, occluded or moving faces may be missed.
4. Follow ten-minute chunks in Search history. A restart resumes queued or interrupted jobs. Resume retries failed work, skipping completed chunks. Replace an invalid reference by creating a new search.
5. Inspect the top five leads, filter or show more. Check the original at its video-relative offset, then approve a lead, reject it or return it for review. Browser codec support varies. Download the original if playback is unsupported.
6. Download individual annotated frames or the ranked still-frame reel. Generate video creates a separate full silent H.264 MP4 with camera and elapsed time. Only sampled frames carry boxes. Gold boxes mark ranked candidates. The original remains untouched.

## Processing and limits

The FastAPI process runs one durable SQLite-backed worker. Recordings are decoded sequentially using FFmpeg through PyAV. OpenCV handles face crops, alignment, evidence and annotation. Sampling uses presentation times relative to the first frame, independent of average FPS. Chunk boundaries use backward keyframe seeking. A seekable, timestamped file with a known duration is required. Each image is limited to 20 MB and 24 MP. Recordings are limited to seven days and 16 MP per frame. Allow space for multipart temporary files, source copies and exports.

Each search computes one reference embedding per run and batches up to 32 crops. Overlapping detections in a 15-second window in the same recording compete for one slot. This heuristic can merge adjacent people or retain repeated sightings of moving people. The best 100 retained observations are stored per search. Filters apply to retained results. Detections below ten pixels are skipped. Embeddings stay in memory. Export reuses stored boxes. New searches rescan footage. Large jobs and full exports share one queue.

## API and administration

Use same-origin requests. POST /api/login with JSON containing key. Send X-Trace: 1 for every mutation. Use the returned HttpOnly cookie. POST /api/logout revokes it. GET /api/health is public. All other API operations require a session.

| Route | Purpose |
| --- | --- |
| GET /api/overview | Camera and recording inventory, search summaries, recent audit events and configuration |
| POST /api/cameras | JSON with id, name and location |
| POST /api/videos | Multipart file, camera and timezone-aware start |
| POST /api/analyze | Multipart reference and optional candidate. Returns face boxes, feature dimensions and optional cosine comparisons. Raw vectors stay private. |
| POST /api/jobs | Multipart reference, name, repeated videos IDs, fpm and threshold |
| GET /api/jobs/{id} | Chunk progress and results |
| POST /api/jobs/{id}/resume | Retry an interrupted failed search |
| POST /api/jobs/{id}/review/{candidate} | JSON status of Approved lead, Rejected or Needs Review |
| POST /api/jobs/{id}/export/{video} | Queue an annotated recording |
| GET /api/media/{id}/{name} | Protected original, reference, candidate JPEG or MP4 with range requests |
| DELETE /api/{kind}/{id} | Remove a job, video or camera in dependency order |

## Deployment boundary

Use a dedicated non-root service account, a private encrypted volume for TRACE_DATA and TMPDIR, and a secret manager for ADMIN_API_KEY (at least 32 random characters). See [environment settings](backend/.env.example). Export variables explicitly or use Uvicorn's --env-file option. Run the built application with one worker behind a same-origin HTTPS reverse proxy. Set COOKIE_SECURE=true, restrict inbound access, enforce proxy body limits and timeouts, isolate media decoders and disable proxy caching. Never expose the data directory or the repository as a static root.

```bash
.venv/bin/python -m uvicorn backend.app.main:app --env-file /etc/trace/service.env --host 127.0.0.1 --port 8000 --workers 1
```

Sessions expire in eight hours and clear on restart. Login failures are throttled. Media expires after RETENTION_DAYS (default 30). Cases expire with their earliest recording. Expired media requests are denied and cleanup runs between jobs. Audit entries expire after 90 days. Deletion does not erase backups or copies already downloaded. The app uses one administrator credential. Before operational use, add individual identities and case authorization, external tamper-resistant auditing, operational backups and monitoring. Validate deletion, access controls, camera-specific error rates, fairness and legal authority for biometric processing. Do not use real case data in a public demo. Extended 24-hour throughput and GPU performance require deployment testing.

## Verification

```bash
python -m pytest backend/tests -q
(cd RetinaFace && python -m pytest tests -q)
npm run build --prefix frontend
# Structural integration only, isolated test weights, real detector and two repository clips
OMP_NUM_THREADS=2 TRACE_INTEGRATION=fixture python -m pytest backend/tests -q
# Only after installing and checking the private checkpoint
TRACE_INTEGRATION=real python -m pytest backend/tests -k full -q
```

The integration test uses the bundled image and two recordings at one sample per minute and a permissive test threshold to exercise processing, ranking, review, range retrieval and export. It never evaluates identity accuracy. The fixture exists only in the temporary test directory. Use separately authorized, labeled validation footage to measure false leads, misses and ranking quality before selecting a threshold.
