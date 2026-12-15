# MusiFind

## Start here

| Computer | Double-click this file in the MusiFind folder |
|---|---|
| Windows | **`Start MusiFind.bat`** |
| Mac (Apple Silicon, M1 or newer) | **`Start MusiFind.command`** |

### Windows

**Already have the MusiFind folder?** Open it (for example `C:\Projects\musifind`) and
double-click **`Start MusiFind.bat`**. That is all. Your browser opens MusiFind when it is ready.

Don't see `Start MusiFind.bat` in the folder? Your copy is on an older branch, not on the
normal version (`main`). Click the folder's address bar, type `cmd`, press Enter, and in the
window that opens type these two lines, pressing Enter after each:

```
git checkout main
git pull
```

The file then appears. From then on the launcher keeps you on `main` and up to date by itself.

The launcher does every step for you, in plain words:

1. Checks that Python 3.12, Node.js, FFmpeg and Git are installed, and offers to install any
   that are missing.
2. Looks for a newer version on GitHub and asks before downloading it.
3. Runs the setup only when it is needed: the first time (10 to 20 minutes), or after an update
   that changed what MusiFind needs. Otherwise it skips straight to starting.
4. Starts MusiFind and opens it in your browser.

Keep the black window open while you use MusiFind; close it to stop MusiFind. The first time,
it offers to put a **MusiFind** shortcut on your desktop so you can start it from there.
If something goes wrong, the window stays open and says what happened and how to fix it.

**Don't have it yet?** Open PowerShell (Start menu, type *PowerShell*) and paste these lines:

```powershell
winget install --id Git.Git -e
```

Close PowerShell, open a new one, and run:

```powershell
cd C:\Projects
git clone https://github.com/HaywireName/musifind.git
explorer musifind
```

Then double-click **`Start MusiFind.bat`** in the folder that opens.

Extra options, for when you need them (run these from PowerShell inside the MusiFind folder):

| Command | What it does |
|---|---|
| `.\"Start MusiFind.bat" -Setup` | Runs the setup again, which fixes most broken installations |
| `.\"Start MusiFind.bat" -NoUpdate` | Starts without looking for updates |
| `.\"Start MusiFind.bat" -Cpu` | Installs and uses the CPU version (also `-Gpu`, `-Amd`, `-DirectML`); remembered afterwards |
| `.\"Start MusiFind.bat" -Port 8001` | Uses another port |

#### AMD Radeon (RX 6000 etc.)

Radeons that AMD's ROCm does not support on Windows (RX 6000 series such as the RX 6600 XT, and
other DirectX 12 cards such as Intel Arc) run isolation through ONNX Runtime's DirectML. The
launcher picks this by itself; nothing to choose.

What to expect:

* After an update, the launcher runs setup once more (a few minutes). It installs the
  graphics card runtime (`onnxruntime-directml`) as its very last step and checks it at every
  start, repairing it by itself if anything replaced it.
* The **first** song after that is slower to start: MusiFind prepares the isolation model for the
  graphics card (about a minute) and checks its accuracy (15 to 30 seconds). This happens once;
  it uses about 1.1 GB of extra disk space in the `models` folder.
* If the graphics card fails, isolation carries on with the CPU by itself.

**Measure it:** after MusiFind has been set up once, double-click **`Benchmark GPU.bat`** in the
MusiFind folder. It checks which device will be used, opens a window to pick a song (any MP3 or
WAV, 3 to 4 minutes is ideal), and times the isolation on the graphics card and on the CPU. That
takes 10 to 20 minutes, mostly for the two CPU runs. The result appears in a green **RESULT** box, for example
`3:12 song: separation ... on AMD Radeon RX 6600 XT (...), the CPU would take ...`.

**What to send back:** the window opens the `benchmark-results` folder at the end. Send the two
newest files in it, `benchmark-<date>.json` and `benchmark-<date>.txt` (the second is the text of
the window, including any error).

### Mac

**Get it** (one time). Open Terminal (press Cmd+Space, type *Terminal*, press Enter) and run:

```bash
git clone https://github.com/HaywireName/musifind.git ~/musifind
open ~/musifind
```

If the Mac asks to install the "command line developer tools", click **Install**, wait, then run
the two lines again.

**Start it:** double-click **`Start MusiFind.command`** in the folder that opens. It does the same
four steps as on Windows: it checks for Python 3.12, Node.js, FFmpeg and Git (offering to install
them with [Homebrew](https://brew.sh)), offers updates, runs the setup only when needed, starts
MusiFind and opens your browser. Keep the Terminal window open while you use MusiFind; close it
to stop. The first time it offers to put a **MusiFind** shortcut on your desktop.

If the Mac says the file "cannot be opened because it is from an unidentified developer",
right-click it, choose **Open**, then **Open** again. It only asks once.

Options (in Terminal, inside the MusiFind folder): `./"Start MusiFind.command" --setup` runs
the setup again, `--no-update` skips the update check, `--port 8001` uses another port.

MusiFind uses the Mac's GPU (Apple MPS) automatically. Intel Macs are not supported, because
PyTorch is no longer released for them. The same launcher also works on Linux.

## What it is

Upload an instrumental MP3, choose **Guitar**, **Piano** or **Drums**, and MusiFind isolates
that instrument from the mix, transcribes what it plays, and shows the score in the browser
(guitar also gets a tablature view).

```
musifind/             (this repository)
  backend/            FastAPI app: uploads, job queue, progress stream, retention
    app/              main.py (API), jobs.py (worker), pipeline.py (model adapter),
                      audio.py (FFmpeg validation/decoding), store.py (private storage)
    tests/            API/security/lifecycle tests (pipeline replaced by test stubs)
    eval/             make_testset.py (reference songs with ground truth), run_eval.py
  frontend/           React + TypeScript + Tailwind (Vite), alphaTab score renderer
    e2e/              headless-Chrome UI and accessibility checks
  packages/           musifind_separation, musifind_transcribe (processing packages)
    tests/            transcription package tests (need the shared synthetic test set)
```

## Requirements

* Python 3.12, Node.js 20+ (tested with 22), FFmpeg/ffprobe on `PATH`
* ~8 GB RAM. A GPU is optional; everything runs on CPU (slower).
* Network access on first run to download model weights: BS-RoFormer SW (~700 MB, GitHub
  releases, stored in `$MUSIFIND_MODEL_DIR`) and Demucs htdemucs_6s/htdemucs_ft (~80 MB each,
  `dl.fbaipublicfiles.com`). Guitar uses a high-resolution guitar model (~100 MB, and a ~45 MB
  guitar isolation backup, both from Hugging Face). The Basic Pitch fallback and the piano
  (Transkun) weights ship inside their pip packages.
* Speed on a 4-core CPU: separation runs at about 4.7x real time (a 3-minute song takes about
  11 minutes). A CUDA GPU is used automatically if present.

## Windows (PowerShell)

The easy way is **Start here** at the top: `Start MusiFind.bat` runs the steps below for you.
This section explains them, for when you want to run them by hand.

Tested layout: Windows 10/11, PowerShell, optional NVIDIA or AMD GPU.

1. Install the tools (one time). Open PowerShell and run:
   ```powershell
   winget install Python.Python.3.12
   winget install OpenJS.NodeJS.LTS
   winget install Git.Git
   winget install Gyan.FFmpeg
   ```
   If you have an NVIDIA graphics card, also install or update its driver from nvidia.com
   (or the NVIDIA app). Then **close PowerShell and open a new window** so the new tools are found.
2. Get the code:
   ```powershell
   cd $HOME\Documents
   git clone https://github.com/HaywireName/musifind.git
   cd musifind
   ```
3. Set everything up (takes 10 to 20 minutes, downloads a few GB of Python packages):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup-windows.ps1
   ```
   It finds an NVIDIA GPU automatically (`nvidia-smi`) and then installs the CUDA build of
   PyTorch **before** anything else, so the GPU is actually used. With a supported AMD Radeon
   (RX 7000 / 9000 series, Windows 11) it installs AMD's ROCm build of PyTorch instead; update
   the AMD Adrenalin driver to 26.2.2 or newer first. Older Radeons such as the RX 6600 XT (and
   Intel Arc) get DirectML mode: PyTorch for the CPU plus `onnxruntime-directml`, installed last
   (see **AMD Radeon (RX 6000 etc.)** above); it falls back to the CPU by itself if it fails. Near
   the end it prints `OK: separation will run on ...` when the GPU will be used. Force a mode with
   `-Gpu`, `-Amd`, `-DirectML` or `-Cpu`.
4. Start MusiFind:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\run-windows.ps1
   ```
   Your browser opens http://127.0.0.1:8000. Leave the PowerShell window open while you use
   it, and press Ctrl+C there to stop. The first song downloads about 900 MB of model files
   into `models\`; later runs reuse them.

Doing it by hand instead: the steps are the same as the Linux ones below, with
`py -3.12 -m venv .venv`, `.venv\Scripts\Activate.ps1`, the CUDA PyTorch install first on
NVIDIA machines (`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu132`),
`audio-separator[gpu]` instead of `[cpu]`, and environment variables set with
`$env:MUSIFIND_PIPELINE_PATH = "..\packages"` and `$env:MUSIFIND_FRONTEND_DIST = "..\frontend\dist"`.

## Setup (macOS / Linux)

The easy way on a Mac is **Start here** above (`Start MusiFind.command` runs `scripts/setup-mac.sh`
for you). The steps below are the same thing by hand.

Install the system tools first. On macOS with Homebrew: `brew install python@3.12 node ffmpeg`.
On Ubuntu/Debian: `sudo apt install python3.12 python3.12-venv nodejs npm ffmpeg` (use Node 20+).
On Windows, follow **Windows (PowerShell)** below instead.

```bash
# 0. Get the code
git clone https://github.com/HaywireName/musifind.git
cd musifind

# 1. Backend
cd backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r ../packages/musifind_separation/requirements.txt
pip install -r ../packages/requirements-transcribe.txt
#   basic-pitch pins TensorFlow, which has no Python 3.12 wheel. Install it without
#   dependencies; it then runs on its bundled ONNX model via onnxruntime:
pip install --no-deps basic-pitch==0.4.0

# 2. Frontend
cd ../frontend
npm install
npm run build          # outputs frontend/dist
```

## Run

Production-style (one process serves the API and the built UI):

```bash
cd backend && source .venv/bin/activate
MUSIFIND_PIPELINE_PATH=../packages MUSIFIND_FRONTEND_DIST=../frontend/dist \
  uvicorn app.main:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

Development (hot reload): run the backend as above on port 8000, then
`cd frontend && npm run dev` and open http://localhost:5173 (Vite proxies `/api`).

`GET /api/health` reports whether both processing packages were found.

For production hosting on a GPU server, see `DEPLOY.md`.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MUSIFIND_DATA_DIR` | `./data` | Private working storage for uploads, stems and results |
| `MUSIFIND_PIPELINE_PATH` | (empty) | Extra import path(s) for the processing packages |
| `MUSIFIND_FRONTEND_DIST` | (empty) | Serve the built frontend from this folder |
| `MUSIFIND_MAX_UPLOAD_MB` | `40` | Maximum upload size |
| `MUSIFIND_MAX_DURATION_S` | `600` | Maximum recording length (seconds) |
| `MUSIFIND_RETENTION_MINUTES` | `60` | Delete an upload and everything derived from it after this much inactivity |
| `MUSIFIND_UPLOADS_PER_WINDOW` / `MUSIFIND_JOBS_PER_WINDOW` / `MUSIFIND_RATE_WINDOW_S` | `10` / `30` / `600` | Per-IP rate limits |
| `MUSIFIND_CORS_ORIGINS` | `http://localhost:5173` | Allowed browser origins for the API |
| `MUSIFIND_PREFETCH` | `1` | Start separating right after upload, while the user picks an instrument |
| `MUSIFIND_EARLY_PREVIEW` | `1` | Show the score for the first ~30 s (then more) while the rest of the song is separated |
| `MUSIFIND_OVERLAP` | `auto` | Separation chunk overlap: 1 on CPU (faster), 2 on GPU; see DEPLOY.md |

No API keys or paid services are used.

## API

All calls about an upload need the `X-MusiFind-Token` header returned once by the upload.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/uploads` | Upload (multipart `file`), validate, decode; starts instrument detection |
| GET | `/api/uploads/{id}` | Upload status, metadata, instrument-presence estimates |
| GET | `/api/uploads/{id}/events` | Server-sent events for detection progress |
| POST | `/api/uploads/{id}/jobs` | `{"instrument": "guitar"\|"piano"\|"drums", "mode": "standard"\|"sensitive", "quality": "standard"\|"high"\|"fast"}` |
| GET | `/api/uploads/{id}/jobs/{job}` | Job state: `queued → separating → transcribing → rendering → completed` or `failed` |
| GET | `/api/uploads/{id}/jobs/{job}/events` | Server-sent events with real stage progress |
| GET | `/api/uploads/{id}/jobs/{job}/preview` | While separating: score for the part done so far (`result.preview.until_s`); 404 until there is one. The job's `preview_until_s` says when a new one is ready |
| GET | `/api/uploads/{id}/jobs/{job}/result` | Transcription, provenance, MusicXML (and guitar tab MusicXML) |
| GET | `/api/uploads/{id}/jobs/{job}/stem` | MP3 preview of the isolated instrument |
| DELETE | `/api/uploads/{id}` | Delete the recording and all derived files now |

## Privacy and retention

* Only the decoded audio is kept; the original upload file is deleted after decoding.
* Every upload lives in its own private directory, reachable only with its secret token
  (stored server-side as a SHA-256 hash). Nothing is served from public storage.
* Uploads, stems and results are deleted after `MUSIFIND_RETENTION_MINUTES` of inactivity
  (default 60), or immediately with "Delete my recording now".
* Recordings are never used for training.

## Tests

```bash
cd backend && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q tests                                   # API, validation, security, lifecycle
python eval/make_testset.py /tmp/testset          # needs fluidsynth + fluid-soundfont-gm
python eval/run_eval.py /tmp/testset /tmp/eval.json
```
