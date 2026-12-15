# MusiFind transcription step (v0.1)

Turns one **isolated** instrument stem into notes, MIDI and MusicXML.
It never reads notes from the full mix (the mix is only used to place the beat grid and bar lines).

```python
from musifind_transcribe import transcribe, TranscriptionError
res = transcribe("guitar" | "piano" | "drums",
                 isolation,             # object or dict: stem_wav, confidence, reliable, warnings, dominance
                 mix_wav="mix.wav",     # optional, timing context only
                 progress=lambda frac, msg: ...,
                 mode="standard" | "sensitive",
                 out_dir=None)          # optional: writes .musicxml, _tab.musicxml, .mid, .json
```

Returns a dict: `instrument, is_simulated (always False), source, engine, tempo_bpm, time_signature, key,
notes, drum_events, pedal, removed, musicxml, musicxml_tab (guitar only), overall_harmony (None for now),
warnings, guesses, summary`. Raises `TranscriptionError(user_message, code=...)` instead of returning
a made-up score (silent stem, too few notes, missing file).

## Models
| Instrument | Model | Notes |
|---|---|---|
| Guitar | Spotify Basic Pitch 0.4 (ONNX, Apache-2.0) | polyphonic; notes below E2 / above E6 dropped as leakage |
| Piano | Transkun 2.0 (MIT, weights ship in the pip package) | notes, velocity, sustain pedal |
| Drums | ADTOF Frame-RNN (Zehren et al. 2023), PyTorch port xavriley/ADTOF-pytorch (pinned commit) | kick, snare, tom, hi-hat, cymbal. Crash/ride and open/closed hi-hat are not split. The repo has **no license file**, so check before commercial use. Falls back to a labelled heuristic if not installed |

## Score generation
* Beat tracking (librosa) on the mix, then notes snapped to a 16th grid **relative to the tracked beats** (copes with drift).
* Meter (4/4 vs 3/4) and bar 1 from beat-level chord change + low-end accents. Below a margin it falls back to 4/4 and says so.
* Key: Krumhansl-Kessler profile; spelling sharps/flats from the key.
* Guitar: one voice; fret/string by a Viterbi search for playable, low-movement fingerings (standard tuning, no capo).
  Tab file and standard file come from the same note list. Notes that fit no playable fingering are removed from both and counted in `removed`.
* Piano: one part, two staves (split at middle C), up to 2 voices per staff, pedal marks.
* Drums: percussion clef, hands voice up, kick voice down, `<instrument>` ids + explicit noteheads (alphaTab needs both).
* Low-confidence notes (< 0.4): `<notehead parentheses="yes">` + orange colour.

## Install (Python 3.12)
```
pip install -r requirements.txt
pip install --no-deps basic-pitch==0.4.0
```

## Tests
```
MUSIFIND_TESTDATA=/mnt/project-files/musifind/testdata python -m pytest -q tests/test_pipeline.py
python tests/evaluate.py /mnt/project-files/musifind/testdata <synth_dir>   # accuracy table
python tests/synth.py <synth_dir>                                          # extra synthetic clips
```
`tests/RESULTS.md` has the last measured run. All test audio is synthesized (FluidSynth or our own
synth), so the numbers are an optimistic upper bound, not real-recording accuracy.

## Known gaps
* Drums: crash vs ride, open vs closed hi-hat and tom pitch are not distinguished.
* Guitar: Basic Pitch adds octave/harmonic ghost notes on some tones (precision 0.36-0.93 on the test set).
  No bends, slides, hammer-ons or palm mutes yet. Note lengths for guitar are unreliable, so the score fills small gaps.
* No triplets/swing, no meters other than 3/4 and 4/4, no key changes.
* Piano hand split is a fixed middle-C split.
* `overall_harmony` (chords from the full mix) is not implemented.
* Isolation input: `status == "not_detected"` raises `TranscriptionError(code="not_detected")`. The dominance curve
  only lowers confidence; notes are deleted only where the stem is flagged inactive. (An earlier share-of-mix gate
  deleted real notes of quiet instruments, e.g. rock piano F1 1.00 -> 0.38 end to end, so it was removed.)
* Per-pitch leakage check: with `other_stems`, a note is *marked uncertain* (flag `possibly_from_<stem>`, drawn in
  parentheses, counted in `removed.flagged_louder_in_<stem>_stem`, but kept) when a sibling stem is >10 dB louder at
  that pitch and the note is >6 dB below this stem's typical level. Deleting instead helped on simulated bleed but
  hurt on real RoFormer stems (mean F1 0.770 -> 0.749), so it only flags.
* Drums: with `mix_wav`, ADTOF also runs on the full mix as a context check; kick/snare/tom hits found there but not
  in the drum stem produce a warning and `missing_drum_hits_in_mix` counts. They are never added as notes.
  (Waltz test: separation moves ~60% of a quiet snare into the guitar stem; 9 of 16 lost snares get reported.)

## Speed (Dec 15)

Measured on a 4-core CPU (no GPU) with a 188 s song, models already loaded. Every change
keeps the output the same: notes, drum hits, tempo, meter and MusicXML were compared with the
previous version and match (piano key correlation differs at the 7th decimal).

| Part | Before | After | What changed |
|---|---|---|---|
| Guitar model | 60-70 s | 28-32 s | Riley guitar CRNN runs in ONNX Runtime (exported once from the checkpoint to `guitar-fl.onnx` and checked against PyTorch). `MUSIFIND_GUITAR_ENGINE=torch` switches back. |
| Piano model | 74 s | 64-70 s | Transkun runs 4 segments per forward pass (`MUSIFIND_TRANSKUN_GROUP`), uses fused attention, no gradient checkpointing. |
| Drums | 9.4 s | 4.3 s | ADTOF model built once, not on every call; the full-mix check runs beside the stem pass. |
| Beat tracking, cross-stem check | 3-4 s | hidden | Run on side threads while the model runs (`MUSIFIND_TRANSCRIBE_WORKERS`, default 2, 0 = in sequence). |
| First job after start | +15-25 s | 0 s | `musifind_transcribe.preload()` loads all three models when the server starts. |

GPU: on NVIDIA, all three models use CUDA through PyTorch. On AMD or Intel GPUs on Windows,
the guitar model uses the GPU through DirectML when `onnxruntime-directml` is installed
(ONNX Runtime then lists `DmlExecutionProvider`). Piano and drums still run on the CPU there.
