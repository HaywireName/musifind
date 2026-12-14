# Deploying MusiFind on a GPU server

Decision (2026-12-14): host on a GPU server so the accurate separation model (BS-RoFormer SW)
stays the default. On the 4-core CPU used for development, it ran at about 4.7x real time
(about 11 min for a 3-minute song). GPU speed has **not been measured yet**. Measure it
with the steps under "Verify" before announcing wait times.

## Machine

* An NVIDIA GPU with at least 8 GB VRAM (BS-RoFormer SW is the largest model, with a ~700 MB checkpoint).
  A single mid-range data-center GPU (for example L4 or A10G class) is a sensible first target.
* At least 4 CPU cores and 16 GB RAM. Basic Pitch, the drum analysis and FFmpeg run on the CPU.
* Disk: about 2 GB for models, plus working space for uploads. Each 3-minute upload produces about
  300 MB of stems while it is retained, and the files are deleted after 60 minutes idle by default.
* Ubuntu 22.04/24.04, a recent NVIDIA driver, FFmpeg, Python 3.12, Node.js 20+.

## Install (GPU variants)

```bash
cd backend && python3.12 -m venv .venv && source .venv/bin/activate
# PyTorch built for CUDA (pick the index URL matching the driver's CUDA version from pytorch.org)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# separation package, but with the GPU build of audio-separator
sed 's/audio-separator\[cpu\]/audio-separator[gpu]/' ../packages/musifind_separation/requirements.txt > /tmp/sep-gpu.txt
pip install -r /tmp/sep-gpu.txt
pip install -r ../packages/requirements-transcribe.txt
pip install --no-deps basic-pitch==0.4.0
cd ../frontend && npm ci && npm run build
```

What uses the GPU:
* Separation (BS-RoFormer SW, Demucs) switches to CUDA automatically when `torch.cuda.is_available()`.
* Piano transcription (Transkun) is currently pinned to CPU in `musifind_transcribe/engines.py`.
  It takes about 10 s per 30 s of audio on CPU. A change to pick CUDA automatically has been requested.
* Basic Pitch runs on ONNX Runtime on the CPU. That is fast enough (under 3 s per song tested).

## Run

```bash
export MUSIFIND_DATA_DIR=/var/lib/musifind          # private, not web-served
export MUSIFIND_MODEL_DIR=/var/lib/musifind/models  # persistent, so weights download once
export MUSIFIND_PIPELINE_PATH=/opt/musifind/packages
export MUSIFIND_FRONTEND_DIST=/opt/musifind/frontend/dist
export MUSIFIND_CORS_ORIGINS=https://musifind.example.com
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

* Use **one uvicorn worker per GPU.** The job queue lives in-process, and each worker loads its own
  models (several GB). To serve more traffic, add GPU machines behind the load balancer.
  Or move the queue to Redis/RQ, with one worker process per GPU. The job and result state
  is already persisted under `MUSIFIND_DATA_DIR`. Jobs are bound to the
  machine that holds the upload, so use sticky sessions or a shared data volume.
* Put a reverse proxy with HTTPS in front. **Turn off response buffering** for the
  `.../events` endpoints, or progress will arrive in one burst at the end (nginx:
  `proxy_buffering off;`; the app also sends `X-Accel-Buffering: no`). Set the request body
  limit to at least `MUSIFIND_MAX_UPLOAD_MB`.
* Run it as a systemd service with `Restart=on-failure`. Models preload when the worker starts,
  so allow about 1 min before the first job.

## Verify

1. `curl https://…/api/health` should report both services as `available`.
2. Check that the GPU is actually used: `python -c "import torch; print(torch.cuda.is_available())"`,
   then watch `nvidia-smi` during a job.
3. Measure speed and accuracy on the reference set, and keep the JSON with the release notes:
   ```bash
   python eval/make_testset.py /tmp/testset   # needs fluidsynth + fluid-soundfont-gm
   python eval/run_eval.py /tmp/testset /tmp/eval-gpu.json
   ```
   Compare `separation_s` and the F1 numbers with `backend/eval/results-2026-12-14.json` (CPU).
   Accuracy should match. Only the time should change.

## Cost notes

The app needs no paid APIs. The cost is the GPU machine itself. Separation is the expensive
step, and it runs once per upload, because one pass yields all stems. Switching instruments reuses
the cached stems. An idle GPU still costs money. To cut cost on a low-traffic launch, use an
autoscaling or on-demand GPU instance with the model directory on a persistent volume.
