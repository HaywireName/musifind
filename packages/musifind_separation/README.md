# musifind_separation

The MusiFind module that isolates guitar, piano or drums from an uploaded recording, before transcription. It also scores how well each isolation worked, so a poor separation is flagged and never passed along as a clean part.

## Install

```bash
# ffmpeg + ffprobe must be on PATH
pip install -r musifind_separation/requirements.txt
```

Model weights download on first use:
- BS-RoFormer SW (~700 MB). audio-separator fetches it from GitHub releases into `$MUSIFIND_MODEL_DIR` (default `~/.cache/musifind/models`).
- Demucs htdemucs_6s and htdemucs_ft (~80 MB each), from `dl.fbaipublicfiles.com`. The module skips demucs 4.1's HuggingFace path on purpose, because its Xet download can hang behind a proxy.

**GPU.** Separation runs on CUDA (NVIDIA, Windows or Linux), then Apple MPS, then CPU, chosen in `device.py`. On an NVIDIA machine install the CUDA build of PyTorch first and use `requirements-gpu.txt` (see its header). `python -m musifind_separation.benchmark --check` says which device will be used, and why a present GPU is not. `python -m musifind_separation.benchmark SONG...` times each precision setting and checks its accuracy against fp32. The settings (`MUSIFIND_DEVICE`, `MUSIFIND_PRECISION`, `MUSIFIND_TORCH_COMPILE`) are described in `DEPLOY.md` at the repository root.

Call `musifind_separation.preload()` once when the worker starts, so the first job doesn't pay the model load time.

## API

```python
from musifind_separation import analyze_presence, isolate, SeparationError

# Right after upload, ~10 s on CPU (htdemucs_6s on 3 x 10 s excerpts)
pres = analyze_presence("song.mp3", cache_dir="/var/mf")
pres["instruments"]["guitar"]  # {"probability": 0.99, "confidence": "medium", "method": "..."}

# After the user picks an instrument
res = isolate("song.mp3", "guitar", cache_dir="/var/mf", quality="standard",
              progress=lambda fraction, message: ...)
res.stem_wav          # isolated instrument, 44.1 kHz stereo float32 WAV
res.residual_wav      # mix minus stem (everything else)
res.other_stems       # {"piano": path, "drums": path, "bass": ..., "other": ..., "vocals": ...}
res.status            # "ok" | "low_confidence" | "not_detected"
res.confidence        # 0..1, heuristic (see below), NOT a calibrated probability
res.reliable          # status == "ok"
res.warnings          # user-readable strings
res.dominance_json    # per-20 ms-frame stem/(stem+rest) energy, stem dBFS, active flag
res.presence_refined  # presence of all 3 instruments from the full separation (more reliable)
```

- Instrument ids are exactly `"guitar" | "piano" | "drums"`.
- `progress(fraction, message)` reports real work. The fraction advances once per processed audio chunk, and separation takes 5% to 90% of the range.
- Errors raise `SeparationError`, with `.code` (stable) and `.user_message` (safe to show). `AudioError` is a subclass, used for bad input. Its codes are `not_found`, `empty_file`, `too_large`, `unreadable`, `no_audio`, `unsupported_codec`, `too_short`, `too_long` and `silent`. No partial results are returned.
- Caching uses the file's SHA-256. One BS-RoFormer run produces all six stems, so after the first instrument, isolating another instrument from the same upload takes about 2 s.
- `on_preview(result)` (optional) receives early partial results while BS-RoFormer runs; they carry `preview_until_s` and `preview_mix_wav` (the mix cut to the same length). See "Speed".
- CLI: `python -m musifind_separation song.mp3 guitar|piano|drums|presence [--quality fast] [--cache DIR]`

### Quality levels

| quality | guitar / piano | drums | speed (4-core CPU) |
|---|---|---|---|
| `standard` (default) | BS-RoFormer SW | BS-RoFormer SW | ~2.3x real time on a CPU (3 min song: ~7 min); overlap 2 on a GPU |
| `high` | BS-RoFormer SW, overlap 2 | same | ~4x real time on a CPU (3 min song: ~13 min) |
| `fast` | htdemucs_6s | htdemucs_ft drums specialist | ~0.4x real time |

**Backup model.** BS-RoFormer sometimes puts a guitar (one test case was a clean electric) into its "other" stem. It is treated as misfiled when the guitar or piano stem comes out nearly empty (under -20 dB of the mix) while "other" is loud (over -12 dB).

- Guitar: the dedicated guitar model (`guitar_roformer.py`, becruily Mel-Band RoFormer guitar, ~45 MB from Hugging Face) runs on the "other" stem. Its guitar is used only if it is at least -12 dB of the mix and within 6 dB of the whole "other" stem, so organ, strings or pads in "other" are not mistaken for guitar. On the rock test song this scored 15.1 dB, with piano bleed at -31.7 dB. The htdemucs_6s backup it replaces scored 11.6 dB, with piano bleed at -13.9 dB. If the guitar model cannot load or finds nothing, htdemucs_6s is tried as before. Measurements are in `../eval_guitar/README.md`.
- Piano: htdemucs_6s as a second opinion. Its result is used only if the 6s stem is substantial and matches what RoFormer put in "other".

Either way, the result is marked `low_confidence`, with a warning.

## Speed

Separation is about 95% of the wait from upload to score (transcription takes seconds), so
this is where the time goes:

* **Chunk overlap.** BS-RoFormer works on 9.3 s chunks. The model's own setting (overlap 2)
  starts a chunk every 4.6 s, so every second of audio is computed twice. `MUSIFIND_OVERLAP`
  (default `auto`) uses 1 on the CPU, which is 1.8x faster, and keeps 2 on a GPU. The chunk loop
  is our own (`roformer.py`) with audio-separator's Hamming-window overlap-add; at overlap 2 its
  output is identical to audio-separator's (same SDR to 0.01 dB on all test songs).
* **Early preview.** `isolate(..., on_preview=cb)` hands over an `IsolationResult` for the part
  of the song already separated (first after 30 s of audio, then every 60 s). The web app
  transcribes it and shows that part of the score while the rest is still running.
* **Prefetch.** `prefetch(path, cache_dir, cancel=...)` separates right after upload. One RoFormer
  run yields every stem, and an `isolate()` call that starts meanwhile for the same file joins
  the running separation (with live progress and previews) instead of starting a second one.
* Rotary position embeddings use cached cos/sin tables (identical numbers).

Measured on a 4-core Xeon (2.1 GHz, AVX2), BS-RoFormer SW only, SDR in dB against the true parts:

| song (length) | overlap 2: time | overlap 1: time | guitar 2 / 1 | piano 2 / 1 | drums 2 / 1 |
|---|---|---|---|---|---|
| rock (27 s) | 111 s | 62 s | 0.32 / 0.01 (misfiled, backup model used) | 11.08 / 11.01 | 15.60 / 15.36 |
| pop (34 s) | 147 s | 81 s | 10.58 / 10.46 | 4.58 / 4.48 | 14.70 / 14.29 |
| waltz (30 s) | 116 s | 87 s | 14.51 / 14.08 | 11.51 / 11.34 | 8.94 / 8.86 |

Overlap 1 costs 0.1 to 0.4 dB of separation, but no measurable note accuracy. Full pipeline
(backend/eval/run_eval.py, Dec 15 2026, results in backend/eval/results-2026-12-15-*.json), guitar
note onset F1 end to end, standard (overlap 1) vs high (overlap 2): pop 0.645 vs 0.642, rock
0.778 vs 0.754, waltz 0.600 vs 0.603. Drum hit F1 identical (0.981, 0.978, 0.804). Piano notes
could not be scored in that environment (the piano transcriber also refused the clean true stems,
so it was an environment problem, not separation).

Web app, 3:05 song on the same CPU, guitar picked 15 s after the upload was analyzed: first
score (up to 0:37) 87 s after picking, longer previews at 1:42 and 2:47, full score 8.4 min
after picking.

Tried and rejected: 8-bit dynamic quantization of the linear
layers (only 10 to 15% faster on this CPU, piano -0.6 dB).

### CPU bf16 and fused layers (Dec 15 2026)

* **bf16 on CPUs with native bfloat16 math** (AVX512-BF16 or AMX: Intel Xeon 4th gen and
  newer, AMD Ryzen 7000 / Zen 4 and newer). `MUSIFIND_PRECISION=auto` now picks `bf16` there
  and keeps fp32 on other CPUs, where bf16 is emulated and slower.
* **`fastpath.py`**: on the CPU, RMSNorm gains are folded into the next Linear, q/k/v and the
  head gates come from one Linear, rotary is one complex multiply, and the attention output
  projection absorbs its residual add. Output matches the unpatched model to 100+ dB.

Full `roformer.separate()` at overlap 1, 3 test songs (92 s of audio), 4-core Xeon with AMX,
4 threads, SDR in dB against the true parts (pop / rock / waltz):

| setting | compute / audio | guitar | piano | drums |
|---|---|---|---|---|
| before (fp32) | 1.78 | 10.46 / 0.01 / 14.08 | 4.48 / 11.01 / 11.34 | 14.29 / 15.36 / 8.86 |
| fastpath, fp32 | 1.79 | identical | identical | identical |
| bf16, no fastpath | 1.47 | - | - | - |
| **fastpath + bf16 (new default here)** | **1.04-1.12** | 10.46 / 0.00 / 14.06 | 4.48 / 11.02 / 11.31 | 14.29 / 15.38 / 8.86 |

So 1.7x faster with no measurable quality change, but only on bf16-capable CPUs; on an
ordinary AVX2 desktop CPU the fused layers alone gain nothing measurable end to end (they
gained 1.26x on a single chunk in isolation, which did not carry over to the full run).
A 3-minute song is still about 3 minutes of separation on this 4-core machine: the
30-second target needs the GPU.

Demucs (quality "fast" and the piano backup) now uses chunk overlap 0.1 instead of 0.25:
24% less compute; htdemucs_6s SDR changed by less than its own run-to-run noise (~1 dB from
the random shift).

Also measured and not adopted (1 thread, same songs; bench scripts kept outside the repo):

| option | speed vs SW | guitar SDR (pop / rock / waltz) | verdict |
|---|---|---|---|
| htdemucs_6s, overlap 0 | 10x faster | 6.6 / 11.7 / 5.9 (piano leak -12 dB vs -18..-31) | guitar 4-8 dB worse, piano unusable |
| htdemucs_6s ONNX (StemSplitio export) | same as PyTorch | same | only interesting for DirectML |
| htdemucs_6s guitar fine-tune (adityalakhani) | 10x faster | 6.7 / 11.7 / 6.4 | drums wrecked, trained on non-commercial data |
| becruily Mel-RoFormer guitar alone on the mix | 2x faster | 2.4 / 2.3 / 3.2 | misses acoustic guitar |
| BS-RoFormer SW exported to ONNX, onnxruntime CPU | 0.93x | identical (>73 dB) | slower on CPU; fp16 export kept for a DirectML test |
| keep only 4 of the 6 mask estimators | 1.03x | identical | not worth losing the other stems |


## Measurements

The test set has 8 synthetic songs with known parts. Five come from `eval/make_mixes.py` (GeneralUser GS SoundFont): acoustic, electric, no-piano, no-guitar and no-drums. Three are the shared set in `/mnt/project-files/musifind/testdata` (FluidR3: pop, rock and waltz). Every test ran end to end from a 320 kbps MP3. Synthesized instruments are cleaner than real recordings, so treat these numbers as an optimistic upper bound. Raw results are in `eval/results_*.json`.

SDR is in dB (higher is better). Leakage is the energy of the worst other instrument relative to the target (more negative is better; above about -15 dB is audible).

| | guitar SDR | piano SDR | drums SDR | worst guitar/piano cross-leak |
|---|---|---|---|---|
| htdemucs_6s (old default) | 3.3 to 11.9, median ~5 | -1.2 to 13.7, median ~3 | 7.6 to 16.9, median ~13 | **+2.7 dB** (piano stem had more guitar than piano) |
| htdemucs_ft drums | | | 8.1 to 18.5, median ~14 | |
| **BS-RoFormer SW (pipeline)** | 10.5 to 17.7, median ~13 | 4.6 to 22.0, median ~14 | 8.7 to 23.8, median ~17 | -11.1 dB (pop piano), otherwise under -18 dB |

Absent instruments: all 3 cases (no guitar, no piano, no drums) came back `not_detected`, with stem energy 86 to 94 dB below the mix. htdemucs_6s left -13 dB of guitar in the piano stem when no piano was playing.

Real recording check: Demucs's own demo track (electronic, no guitar) gave guitar `not_detected`, piano `ok` with a "quiet" warning, and drums `ok` with a pitched-leakage warning.

Run the tests yourself:
```bash
python -m pytest musifind_separation/tests -q                          # input validation, no models
python -I musifind_separation/eval/make_mixes.py GeneralUser-GS.sf2 mixes/
python -m musifind_separation.eval.evaluate mixes/ /tmp/mfcache          # ~2.5 min per song
```

## Confidence: how it is computed

There is no ground truth at run time, so `quality.py` combines proxies, with hand-set thresholds:
- the stem's energy relative to the mix
- the fraction of time the stem is active
- the stem's dominance over the rest when active
- whether the stem is harmonic or percussive as expected (HPSS)
- the spectral overlap with sibling stems

It is a heuristic, not a calibrated probability, and the thresholds were only sanity-checked on the test set above.

## Known limitations

- Speed. On CPU, `standard` is about 4.7x real time, so a 3-minute song takes about 11 minutes. A CUDA GPU should be far faster (not measured here).
- The pop test song is the weak case. Piano under a strummed acoustic guitar scored 4.6 dB, with guitar leakage at -11 dB. It was flagged only by the "piano is quiet" warning, not as a mix-up.
- The upload-time `analyze_presence` uses htdemucs_6s, so guitar and piano are capped at `medium` confidence. Once a separation has run, `presence_refined` / `analyze_presence` returns the BS-RoFormer-based estimate, which was correct on every test.
- Quiet drum hits under louder pitched parts get lost. In the waltz test song, the snare (velocity 55, always together with a ride hit) is about 7 to 8 dB quieter than the guitar at those moments. Only about 20% of it lands in the drums stem: roughly 60% goes into the guitar stem and 15% into the piano stem. htdemucs_ft and htdemucs_6s behave the same way. Moving percussive parts from the guitar and piano stems back into drums made drums worse on every song (by up to 7 dB), so it is not used. No blind quality metric tested here catches this reliably. The suggested guard is a context cross-check in drum transcription: run the drum transcriber on the original mix as well, and flag (never add) hits it finds that the drum stem lacks.
- Licensing: the BS-RoFormer SW weights are community-trained, by jarredou, and distributed through audio-separator's model list without a clear license. The becruily guitar backup weights on Hugging Face also have no license file. Check both before any commercial use. Demucs is MIT.
