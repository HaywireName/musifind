# Guitar accuracy evaluation (Dec 2026)

This answers one question: where is MusiFind losing guitar accuracy, and what fixes it?
Every number below was measured on a 4-core CPU. GPU output is the same, only faster.

## Test material

| Set | What it is | Why |
|---|---|---|
| Synthetic songs (3) | The shared FluidSynth set (`testdata/`: pop, rock, waltz) | Exact ground truth, but synthesized timbres |
| Real mixes (4) | `make_real.py`: real GuitarSet mic recordings (CC BY 4.0, player 00) over real MUSDB18-HQ drums, bass and vocals. 2 of the 4 also get a piano part. 25 s each | Real guitar sound, with real note annotations |
| Held-out GuitarSet (16) | The other player-00 GuitarSet tracks (8 comping, 8 solo), clean guitar only | Used to choose transcription settings, so nothing was tuned on the test mixes alone |
| No-guitar songs (3) | `make_noguitar.py`: the rock/pop guitar part re-rendered as organ, strings and synth pad, over the real piano, drums and bass | Checks that no guitar is invented from other sounds |

To rebuild: `python make_real.py guitarset-0000.parquet musdb18hq-train-00006.parquet` (Hugging Face
`jhartquist/guitarset` and `danjacobellis/musdb18HQ`), and `python make_noguitar.py`
(needs fluidsynth). Both read the shared test set from `$MUSIFIND_TESTDATA`.

## Finding 1: isolation is already close to the ceiling on real guitar

BS-RoFormer SW guitar stem, SDR (higher is better) and piano bleed:

| Real mix | SW (current) | Dedicated guitar model alone | Average of both |
|---|---|---|---|
| funk comping | **16.7 dB** | 12.0 | 15.0 |
| bossa nova solo | **17.4** | 12.5 | 15.4 |
| funk solo + piano | **17.2** (piano -42.6 dB) | 10.4 (piano -20.6) | 14.4 |
| bossa nova comping + piano | **16.3** (piano -47.6 dB) | 9.6 (piano -25.5) | 13.4 |

Notes transcribed from the isolated stem were as accurate as notes transcribed from the original
clean guitar (F1 0.70 to 0.77 in both cases). On real guitar, **the transcriber limits accuracy,
not the isolation.** Swapping in the dedicated guitar model or an ensemble made things worse
everywhere. (The dedicated model also misses steel-string acoustic: 1 to 3 dB on the synthetic pop and waltz songs.)

## Finding 2: one real isolation failure, now fixed

BS-RoFormer SW sometimes files a guitar under "other" (the synthetic rock song's clean electric
guitar). The old backup was htdemucs_6s. The new backup runs the dedicated guitar model
(becruily Mel-RoFormer guitar) on SW's "other" stem:

| Rock song | Old backup (htdemucs_6s) | New backup |
|---|---|---|
| Guitar SDR | 11.6 dB | **15.1 dB** |
| Piano in guitar stem | -13.9 dB | **-31.7 dB** |
| Note F1 (with new thresholds) | 0.75 | **0.99** |

It runs only in that misfiled case, and only on the "other" stem. It accepts a guitar only if the
recovered guitar is at least -12 dB of the mix and within 6 dB of the whole "other" stem. The
first version had looser checks and found a false guitar in the strings-only song. All 3
no-guitar songs now return `not_detected`, same as before. The other 7 songs are unchanged.

## Finding 3: Basic Pitch was producing too many extra notes

Basic Pitch guitar settings went from onset 0.5 / frame 0.3 / melodia on to onset 0.6 / frame 0.4 /
melodia off. They were chosen on the 16 held-out GuitarSet tracks. Full `transcribe()`, mean note
F1 (onset within 50 ms, correct pitch):

| Set | Precision | Recall | F1 before | F1 after |
|---|---|---|---|---|
| Real mixes, isolated stem (4) | 0.72 -> 0.84 | 0.79 -> 0.74 | 0.735 | **0.771** |
| Synthetic songs, isolated stem (3) | 0.53 -> 0.81 | 0.93 -> 0.93 | 0.665 | **0.854** |
| Held-out GuitarSet solo (8) | 0.68 -> 0.83 | 0.91 -> 0.88 | 0.775 | **0.847** |
| Held-out GuitarSet comping (8) | 0.76 -> 0.88 | 0.76 -> 0.65 | 0.754 | 0.744 |

Strummed comping loses about 0.01 F1: fewer wrong notes, but also a few missed quiet chord tones.
`mode="sensitive"` keeps the old settings for anyone who wants more recall.
Per-track numbers are in `transcription_before.json` / `transcription_after.json`.

## What would move guitar accuracy further

The next real gain is a better guitar transcriber. Riley et al. 2024 ("High-Resolution Guitar
Transcription via Domain Adaptation", MIT weights on Hugging Face `xavriley/midi-transcription-models`)
reports 87.3 onset F1 zero-shot on GuitarSet, against Basic Pitch's 79.0 (supervised) in the same paper.
It has not been tested here yet: installing it needs a dependency from GitHub, which is waiting on approval.

Caveats: 4 real mixes and 3 synthetic songs is a small test set. GuitarSet is jazz, funk, bossa nova,
rock, and singer-songwriter on one acoustic guitar. Distorted electric guitar is not covered by any real test yet.
