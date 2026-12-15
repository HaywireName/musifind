# MusiFind: architecture, test results and open decisions

Status as of 2026-12-14. Every number below was measured in this build environment
(4-core CPU, no GPU). Nothing has been benchmarked on real (non-synthesized) recordings yet.

## A. What was built

| Part | Where | Owner thread |
|---|---|---|
| Web app: upload, validation, job queue, progress stream, storage and retention, UI, score rendering, integration, QA | `backend/`, `frontend/` | Build the MusiFind web app |
| Source separation and isolation quality scoring | `packages/musifind_separation` | Build instrument isolation |
| Transcription and MusicXML (standard, tab, grand staff, percussion) | `packages/musifind_transcribe` | Turn an isolated instrument into sheet music |

## B. Architecture

```
Browser (React + TS + Tailwind, alphaTab renderer)
   │  POST /api/uploads (multipart)   ← token returned once, sent as X-MusiFind-Token
   │  POST /api/uploads/{id}/jobs {instrument}
   │  GET  …/events (server-sent events, real stage progress)   GET …/result (MusicXML + facts)
FastAPI (async; never runs inference on a request thread)
   │  upload: size cap → magic-byte sniff → ffprobe codec whitelist → duration limits
   │          → FFmpeg decode once to 44.1 kHz float32 stereo WAV (original deleted)
   │          → level report (silence / clipping warnings)
   ▼
Worker thread + priority queue (detection first, then jobs in order; one model at a time)
   1. analyze_presence  → htdemucs_6s on 3×10 s excerpts (~7–15 s)            [advisory only]
   2. isolate(instrument) → BS-RoFormer SW, one pass gives all 6 stems (cached by SHA-256)
        quality score: energy, activity, dominance, HPSS, sibling overlap → ok | low_confidence | not_detected
        backup: if RoFormer puts guitar/piano in "other", htdemucs_6s second opinion, marked low_confidence
        not_detected → job fails with a clear message; no score is produced
   3. transcribe(instrument, isolated stem)
        guitar: Basic Pitch (ONNX) → range filter → harmonic-ghost filter → per-pitch check against
                sibling stems → Viterbi playable fingering → standard notation + TAB from the same notes
        piano:  Transkun 2.0 (notes, velocity, sustain pedal) → grand staff, 2 voices per staff
        drums:  ADTOF (kick, snare, tom, hi-hat, cymbal) → percussion staff; heuristic fallback if not installed
        timing context: beats, meter (4/4 or 3/4), bar 1 and key from the mix; notes come only from the stem
   4. validate MusicXML, encode an MP3 preview of the stem, cache the result per (instrument, mode, quality)
```

Source attribution: every note comes from the selected instrument's isolated stem. The full
mix is used only for the beat grid. The result records which stem and model produced it.
Notes outside the instrument's range or impossible to play are removed and counted under
"Filtered out". Notes that are louder in a sibling stem are kept but drawn in parentheses, under
"Kept but flagged", because deleting them removed more real notes than leaked ones. An overall chord-progression
panel exists in the UI. It shows only chords estimated from the full mix, labeled as context
outside the score. The transcription package does not compute those chords yet, so the panel
is currently hidden.

Main technical choices:
- **BS-RoFormer SW over Demucs.** It won every test song. Guitar SDR median was about 13 dB vs 5,
  piano about 14 vs 3. With Demucs, piano and guitar bled into each other at +2.7 dB.
  The cost is speed (see below).
- **One worker thread.** CPU inference saturates all cores, so running jobs in parallel would
  only slow each one down. To scale, swap the in-process queue for Redis/RQ (Celery)
  workers on GPU machines. The job and state model already persists to disk.
- **alphaTab** renders MusicXML standard notation, guitar tab, grand staff and percussion in one
  library. Tab uses the TAB MusicXML file, so tab and notation come from the same note list.
- **No fake progress.** The bar shows real fractions reported by separation (per audio chunk).
  Otherwise it is indeterminate.

## C. Setup

See `README.md`. In short: Python 3.12 venv, `pip install -r backend/requirements.txt`, both
packages' requirements, `pip install --no-deps basic-pitch==0.4.0`, `npm install && npm run build`
in `frontend/`, then
`MUSIFIND_PIPELINE_PATH=../packages MUSIFIND_FRONTEND_DIST=../frontend/dist uvicorn app.main:app`.
No API keys. First run downloads about 700 MB (RoFormer, from GitHub releases) plus about 160 MB (Demucs,
from dl.fbaipublicfiles.com).

## D. Testing results

### Web app
- `backend/tests` (6 tests, pass): full flow, cached reuse, second instrument without
  re-upload, SSE stream, token access control (missing or wrong token, path traversal), bad files
  (non-audio, wrong extension, WAV renamed .mp3, truncated MP3, silent, too short), failed
  separation reported to the user, retention sweep deletes files.
- Headless Chrome (`frontend/e2e/ui_check.py`) with the real models on the rock test song,
  desktop 1366×900 and mobile 390×844. Upload, three buttons with icons, guitar/piano/drums scores
  render, Tab toggle works for guitar only, H1 centered at 28% of viewport height.
  Guitar job about 2 min (separation), then piano about 16 s and drums about 4 s (cached stems).
- axe-core accessibility scan: 0 violations on landing, picker and score views. Keyboard
  navigation works, with visible focus.

### Accuracy (synthetic test set: 3 songs rendered with FluidSynth; input = 192 kbps MP3 of the mix)
Onset F1 uses a 50 ms tolerance (mir_eval). "Solo" = the transcriber run on the true isolated
instrument, which is an upper bound without separation error.

| Song | Guitar F1 (P / R) | Piano F1 | Drum hits F1 | Guitar SDR | Piano SDR | Drums SDR |
|---|---|---|---|---|---|---|
| pop 100 bpm 4/4 | 0.66 (0.55 / 0.83), solo 0.64 | 0.93, solo 0.97 | 0.98, solo 0.98 | 10.5 dB | 2.5 dB | 14.4 dB |
| rock 132 bpm 4/4 | 0.80 (0.69 / 0.96), solo 0.98 | 0.97, solo 1.00 | 0.98, solo 0.98 | 10.4 dB* | 11.5 dB | 14.4 dB |
| waltz 84 bpm 3/4 | 0.61 (0.43 / 1.00), solo 0.57 | 0.95, solo 1.00 | 0.80, solo 0.98 | 14.6 dB | 9.7 dB | 8.8 dB |

\* RoFormer missed this guitar, so the Demucs backup produced the stem (marked low confidence in the UI).

- Cross-instrument contamination (output notes that match another instrument's notes but not
  the selected one's): guitar 0 / 27 / 10 notes (pop/rock/waltz), piano 2 / 0 / 0.
- Drums now use ADTOF (approved 2026-12-14). Component F1, end to end: kick 1.00 on all songs,
  snare 1.00 in 4/4 but 0.0 in the waltz (its quiet snare is missed after separation; on the
  true drum track the waltz scores 0.98 overall), cymbal 0.98–1.00, toms 0.86, hi-hat 0.57–0.98.
  The waltz snare loss happens in separation, where about 60% of its energy lands in the guitar stem.
  It affects every separation model tested. As a guard, ADTOF also runs on the full mix,
  and the score shows a warning, e.g. "Some quiet drum hits may be missing (8 snare)". Those
  hits are never added as notes.
  Before ADTOF the heuristic scored toms 0.0 and the waltz cymbals 0.14. ADTOF reports crash and ride
  as one "cymbal", open and closed hi-hat as one "hi-hat", and toms without pitch.
- Tempo was correct on all 3 songs and meter (4/4 vs 3/4) on all 3. Key was right on pop (C major).
  It was wrong on rock (true E minor; got B minor / D major) and on the waltz (true F major; got C major).
- A first run exposed a filter in the transcription step that threw away real notes. Piano
  F1 was 0.38 on rock, and the pop piano was rejected outright. That filter was fixed
  before the numbers above.
- Speed (4-core CPU): separation 97–135 s for 27–36 s songs, about 4.7× real time, so about 11 min
  for a 3-minute song. Switching instruments afterwards takes about 2 s for separation, plus about 10 s
  for the piano transcription.

### Known limitations
- Guitar: since Dec 15 the guitar engine is a dedicated guitar model (Riley et al. 2024), with Basic
  Pitch as the fallback. Note F1 on real recordings is now 0.88 to 0.92, up from 0.74 to 0.78; see
  `packages/eval_guitar/README.md`. Note lengths are still weaker (onset+offset F1 about 0.57 to 0.77 on real guitar).
- Bends, slides, hammer-ons, vibrato and palm mutes are not detected, and the UI says so.
- Drums: crash vs ride, open vs closed hi-hat and tom pitch are not distinguished. Quiet
  hits under loud cymbals can be lost after separation (waltz snare).
- The full-mix chord-progression panel is not computed yet.
- Only 4/4 and 3/4 meters. No triplets or swing. No key changes. Fixed middle-C piano hand split.
- All accuracy numbers come from synthesized audio. Real recordings will score lower.

## E. Decisions that need the owner
1. **Hosting and speed.** On CPU, a 3-minute song takes about 11 minutes before the first score.
   A CUDA GPU server should cut this a lot, but that has not been measured. The alternative is
   offering the faster Demucs mode (about 0.4× real time) at clearly worse guitar/piano separation.
2. ~~Drum model~~: ADTOF approved and installed 2026-12-14. Its repository has no license file;
   check before commercial use, like item 3.
3. **Licensing for commercial use.** The BS-RoFormer SW weights have no clear license. Demucs (MIT),
   Basic Pitch (Apache-2.0) and Transkun (MIT) are fine.
4. **Where the code lives.** It is in the project files folder. No GitHub repository is linked yet.

Assumptions made without asking: MP3 is the main format, and WAV and FLAC are also accepted.
Limits are 40 MB and 10 minutes. Retention is 60 minutes of inactivity. Standard tuning and no capo
are assumed and labeled as such. The default favors accurate separation over speed.
