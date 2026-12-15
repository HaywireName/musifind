# Deploying MusiFind on a GPU server

Decision (2026-12-14): host on a GPU server so the accurate separation model (BS-RoFormer SW)
stays the default. On the 4-core CPU used for development, it ran at 3 to 5x real time
(about 11 min for a 3-minute song). GPU speed has **not been measured yet**, because the
development environment has no GPU. Measure it with the steps under "Verify" before
announcing wait times.

## Machine

* An NVIDIA GPU with at least 8 GB VRAM (BS-RoFormer SW is the largest model, with a ~700 MB checkpoint).
  A single mid-range data-center GPU (for example L4 or A10G class) is a sensible first target.
* At least 4 CPU cores and 16 GB RAM. Basic Pitch, the drum analysis and FFmpeg run on the CPU.
* Disk: about 2 GB for models, plus working space for uploads. Each 3-minute upload produces about
  300 MB of stems while it is retained, and the files are deleted after 60 minutes idle by default.
* Ubuntu 22.04/24.04 or Windows 10/11, FFmpeg, Python 3.12, Node.js 20+.
* NVIDIA driver 580 or newer. Current PyTorch ships only CUDA 13 builds, which run on
  Turing (GTX 16xx, RTX 20xx) and newer cards. Pascal (GTX 10xx) and older need the CUDA 12.6
  legacy build of an older PyTorch.
* Apple Silicon Macs work through MPS (picked automatically), which is useful for local testing.
* AMD Radeon GPUs work through PyTorch's ROCm build, which PyTorch reports as `cuda`, so nothing
  else changes. On Windows that is AMD's own PyTorch 2.9 for ROCm 7.2.1: Windows 11, Python 3.12,
  Adrenalin driver 26.2.2+, and a card on AMD's list (RX 9070 / 9070 XT / 9060 XT, AI PRO R9700,
  RX 7900 XTX, PRO W7900, RX 7700). `scripts\setup-windows.ps1` detects a Radeon and installs it
  (`-Amd` forces it). Older Radeons (RX 6000 and earlier) are not supported by it and use
  DirectML (below). On Linux use the ROCm wheels from https://pytorch.org/get-started/locally/. Use
  `requirements.txt` (not `requirements-gpu.txt`) on AMD: the separation models run in PyTorch, and
  onnxruntime-gpu is NVIDIA-only.
* **DirectML (Windows):** for DirectX 12 GPUs that neither CUDA nor ROCm supports, such as the
  Radeon RX 6000 series (e.g. RX 6600 XT) or Intel Arc. BS-RoFormer SW runs there through ONNX
  Runtime's DirectML provider (package `onnxruntime-directml`, 1.24.4), not PyTorch: on first use it
  is exported to ONNX (about a minute, needs the `onnx` package, ~1.1 GB next to the checkpoint in
  `MUSIFIND_MODEL_DIR`), then runs on the GPU in fp16. A one-time self-check (15 to 30 s) compares
  the GPU's fp16 output with fp32 on the CPU and switches to fp32 if any stem agrees by less than
  30 dB. The STFT, mask multiply and Demucs models stay on the CPU. torch-directml is not used, and
  PyTorch is the normal current CPU build from PyPI. Install `requirements-directml.txt` with the
  other requirements, then, **as the very last step**, `pip uninstall -y onnxruntime
  onnxruntime-directml` and `pip install onnxruntime-directml==1.24.4`: it provides the same
  `onnxruntime` module as the plain package that audio-separator and Basic Pitch pull in (its CPU
  provider keeps serving Basic Pitch), so any later `pip install` that brings `onnxruntime` back
  silently disables the GPU. `scripts\setup-windows.ps1` does all of this (picked automatically for
  those cards, `-DirectML` forces it), and `Start MusiFind.bat` checks
  `'DmlExecutionProvider' in onnxruntime.get_available_providers()` at every start and reinstalls
  it if needed. `python -m musifind_separation.benchmark --check` says whether DirectML will be used;
  `python -m musifind_separation.benchmark song.mp3 --compare-cpu --out bench.json` (or
  double-clicking `Benchmark GPU.bat`) times it against the CPU and ends with a `SUMMARY` line. If
  DirectML fails while loading or during a job, separation logs it and continues on the CPU with
  ONNX Runtime, then PyTorch. Settings: `MUSIFIND_DEVICE=directml` forces it and `cpu` turns it off,
  `MUSIFIND_SEPARATION_BACKEND` (`auto` | `onnx` | `torch`), `MUSIFIND_ONNX_PRECISION` (`auto` |
  `fp16` | `fp32`), `MUSIFIND_ONNX_BATCH` (chunks per GPU call, default 1) and
  `MUSIFIND_DML_DEVICE` (DirectX adapter index, default 0, for machines with several GPUs).
  Meant for desktops; not for production servers.

## Install (GPU variants)

```bash
cd backend && python3.12 -m venv .venv && source .venv/bin/activate
# 1. PyTorch built for CUDA, FIRST. Otherwise pip installs a CPU-only torch (always on Windows)
#    and the GPU sits idle. If cu132 has no build for your Python, use cu130; the full list is at
#    https://pytorch.org/get-started/locally/
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
# 2. separation package with the GPU build of audio-separator
pip install -r ../packages/musifind_separation/requirements-gpu.txt
pip install -r ../packages/requirements-transcribe.txt
pip install --no-deps basic-pitch==0.4.0
cd ../frontend && npm ci && npm run build
# 3. confirm the GPU will be used (exit status 1, with the reason, if it will not)
cd ../packages && python -m musifind_separation.benchmark --check
```

On Windows, `scripts\setup-windows.ps1` does all of this.

What uses the GPU:
* Separation, which is about 90% of the processing time. BS-RoFormer SW and Demucs pick CUDA, then
  Apple MPS, then CPU (`musifind_separation/device.py`). The models load when the worker starts.
* Piano transcription (Transkun) and drum transcription (ADTOF) use CUDA when it is available.
* The guitar transcription model uses CUDA when available. On a 4-core CPU it takes about 7 to 11 s per
  25 s of audio. Basic Pitch, the fallback, runs on ONNX Runtime on the CPU.

### Speed settings (environment variables)

| Variable | Default | What it does |
|---|---|---|
| `MUSIFIND_DEVICE` | `auto` | `cuda` (also AMD ROCm), `mps`, `directml` or `cpu` to force a device. `cuda` fails loudly if the GPU is unusable instead of silently using the CPU. |
| `MUSIFIND_SEPARATION_BACKEND` | `auto` | How BS-RoFormer SW runs: `auto` = ONNX Runtime on DirectML and the CPU, PyTorch on CUDA and MPS. `onnx` or `torch` forces one (ONNX only applies to DirectML and the CPU). |
| `MUSIFIND_ONNX_PRECISION` | `auto` | ONNX Runtime precision: `auto` = fp16 on DirectML (kept only if the one-time self-check agrees with fp32 by 30 dB or more), fp32 on the CPU. |
| `MUSIFIND_ONNX_BATCH` | `1` | Chunks per DirectML call (1 to 8). Higher can be faster on cards with more memory. |
| `MUSIFIND_DML_DEVICE` | `0` | DirectX adapter index DirectML uses, for machines with more than one GPU. |
| `MUSIFIND_PRECISION` | `auto` | `auto` uses `autocast` on CUDA and `fp32` elsewhere. `autocast` runs the large matrix products in half precision and keeps the sensitive parts (STFT, normalization, softmax) in fp32. `fp16` converts the whole RoFormer to half precision, which is the fastest option and changes the numbers the most. `fp32` is the exact reference. |
| `MUSIFIND_OVERLAP` | `auto` | Chunk overlap of BS-RoFormer. `auto` = 1 on the CPU (chunks side by side, 1.8x faster, 0.1 to 0.4 dB lower SDR on the test songs) and 2 on a GPU (the model's own setting). The `high` quality always uses 2. |
| `MUSIFIND_TORCH_COMPILE` | `0` | `1` compiles the RoFormer blocks with `torch.compile`. Linux only, because Windows has no official Triton. It adds a warm-up of a minute or more when the worker starts. |

Accuracy comes first. `autocast` is the default on CUDA because half-precision inference normally
changes separation quality by far less than 0.1 dB, but this has **not been measured on a GPU for
this model yet**. The benchmark below checks it. If its "agreement vs fp32" is under 30 dB, or the SDR
against the true parts drops by more than 0.1 dB on any stem, set `MUSIFIND_PRECISION=fp32`. Only
switch to `fp16` or turn on compile if the benchmark shows the same accuracy.

On a GPU the overlap stays at the model's own setting (2), because the GPU is fast enough and
lowering it costs 0.1 to 0.4 dB at chunk edges. On a CPU it is 1 by default; see the separation
README "Speed" section for the measurements.

Each isolation result records what it ran on (`compute`, for example `{"device": "cuda",
"precision": "autocast"}`) and the model time (`separation_s`). `/api/health` shows `compute` too.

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
2. Check that the GPU is actually used: `python -m musifind_separation.benchmark --check` (from
   `packages/`), `/api/health` should show `"compute": {"device": "cuda", ...}`, and watch
   `nvidia-smi` during a job.
3. Benchmark separation speed and the accuracy of each precision setting on this GPU (about
   5 minutes; the test set comes from `backend/eval/make_testset.py`, any MP3 also works but then
   only the agreement with fp32 is reported):
   ```bash
   cd packages
   python -m musifind_separation.benchmark /tmp/testset/pop_100bpm /tmp/testset/rock_132bpm \
       --seconds 60 --out /tmp/bench-gpu.json
   ```
   It prints the time for 60 s of audio per setting, as a real-time factor (0.05x means a 3-minute
   song takes 9 s), the agreement with fp32, and the SDR against the true parts. The CPU reference
   on the development machine: BS-RoFormer SW fp32 at 3.2x real time on 15 s of pop_100bpm,
   with guitar SDR 10.6 dB.
4. Measure end-to-end speed and accuracy on the reference set, and keep the JSON with the release notes:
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
