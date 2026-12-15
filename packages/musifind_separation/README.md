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
- CLI: `python -m musifind_separation song.mp3 guitar|piano|drums|presence [--quality fast] [--cache DIR]`

### Quality levels

| quality | guitar / piano | drums | speed (4-core CPU) |
|---|---|---|---|
| `standard` (default) | BS-RoFormer SW | BS-RoFormer SW | ~4.7x real time (30 s clip: ~140 s; 3 min song: ~11 min) |
| `fast` | htdemucs_6s | htdemucs_ft drums specialist | ~0.4x real time |
| `high` | alias of `standard` | | |

**Backup model.** BS-RoFormer sometimes puts a guitar (one test case was a clean electric) into its "other" stem. It is treated as misfiled when the guitar or piano stem comes out nearly empty (under -20 dB of the mix) while "other" is loud (over -12 dB).

- Guitar: the dedicated guitar model (`guitar_roformer.py`, becruily Mel-Band RoFormer guitar, ~45 MB from Hugging Face) runs on the "other" stem. Its guitar is used only if it is at least -12 dB of the mix and within 6 dB of the whole "other" stem, so organ, strings or pads in "other" are not mistaken for guitar. On the rock test song this scored 15.1 dB, with piano bleed at -31.7 dB. The htdemucs_6s backup it replaces scored 11.6 dB, with piano bleed at -13.9 dB. If the guitar model cannot load or finds nothing, htdemucs_6s is tried as before. Measurements are in `../eval_guitar/README.md`.
- Piano: htdemucs_6s as a second opinion. Its result is used only if the 6s stem is substantial and matches what RoFormer put in "other".

Either way, the result is marked `low_confidence`, with a warning.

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
