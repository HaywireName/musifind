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
Per-track numbers are in `transcription_before.json` / `transcription_after_basic_pitch_tuned.json`.

## Finding 4: a dedicated guitar transcriber beats Basic Pitch everywhere

Riley et al. 2024 ("High-Resolution Guitar Transcription via Domain Adaptation") has MIT weights on
Hugging Face (`xavriley/midi-transcription-models`, `guitar-fl.pth`, ~100 MB). It was trained without
GuitarSet, so the GuitarSet numbers are zero-shot. It is now the guitar engine whenever it is installed.
Basic Pitch (with the settings above) is the fallback.

Full `transcribe()`, mean note F1. Columns: original Basic Pitch / tuned Basic Pitch / guitar model:

| Set | F1 | Precision | Recall | F1 with offsets |
|---|---|---|---|---|
| Real mixes, isolated stem (4) | 0.735 / 0.771 / **0.885** | 0.72 / 0.84 / **0.93** | 0.79 / 0.74 / **0.85** | 0.48 / 0.52 / **0.67** |
| Synthetic songs (3) | 0.665 / 0.854 / **0.976** | 0.53 / 0.81 / **1.00** | 0.93 / 0.93 / **0.96** | 0.28 / 0.25 / 0.27 |
| Held-out GuitarSet comping (8) | 0.754 / 0.744 / **0.880** | 0.76 / 0.88 / **0.90** | 0.76 / 0.65 / **0.87** | 0.49 / 0.46 / **0.57** |
| Held-out GuitarSet solo (8) | 0.775 / 0.847 / **0.920** | 0.68 / 0.83 / **0.94** | 0.91 / 0.88 / **0.90** | 0.62 / 0.69 / **0.77** |

Speed on a 4-core CPU: about 7 to 11 s per 25 s clip (Basic Pitch takes about 2 s). It uses CUDA when available.
Per-track numbers are in `transcription_after_guitar_model.json`.

Caveats: 4 real mixes and 3 synthetic songs is a small test set. GuitarSet is jazz, funk, bossa nova,
rock, and singer-songwriter on one acoustic guitar. Distorted electric guitar is not covered by any real test yet.

## Written-score correctness (Dec 15, music-theory post-processing)

Note F1 above measures what the model *heard*. `score_eval.py` measures what the *score says*:
each written note's bar/16th position is mapped back to seconds through the beat grid, so a
note on the wrong 16th, a strum split over two 16ths, or a wrong tempo all count as errors.
It also checks key signature, accidentals, symbols per note and whether the tab puts each note
on the string the player really used (GuitarSet records this per note).

Test material: `cache_raw.py` cuts the first 30 s of GuitarSet mic recordings and caches the
guitar model's raw notes, so post-processing runs in seconds. Tuned on player 00 (20 tracks);
the numbers below are on players 02 and 04 (40 tracks never used for tuning) + the 3 synthetic songs.

| Held-out (43 tracks) | before | after |
|---|---|---|
| Written-score note F1 (tracked beats) | 0.794 | **0.819** |
| Written-score note F1 (true beats) | 0.830 | **0.877** |
| Note F1 (heard notes) | 0.900 | 0.904 |
| Precision | 0.889 | 0.903 |
| Notes needing an accidental | 7.2% | 6.6% |
| True strums written split over two positions | 1.2% | 0% |
| Tab: note on the right string, comping | 0.595 | **0.736** |
| Tab: note on the right string, solos | 0.221 | **0.617** |

What changed (`guitar_theory.py`, `guitar_rhythm.py`, `tab.py`):
- **Strums** (onsets within 30 ms, 80 ms total) are written at one position.
- **Beat-grid offset**: the tracked beats sat ~25 ms after the guitar's onsets on every track,
  which pushed notes played just before a beat onto the wrong 16th. One constant offset is
  estimated from notes near 8th positions and the grid is shifted (max 80 ms).
- **Wrong-note cleanup** (before quantization): a weak same-pitch re-onset within 150 ms is merged
  into the ringing note; short (< 80 ms) weak notes are dropped; of two notes a semitone apart
  struck together, the weaker is dropped; a weak note whose pitch class is nearly absent from
  the surrounding 16 s of the part is dropped (strong chromatic notes are kept).
- **Tab**: a hand-position model (index finger at fret p covers p..p+3, one-fret stretch) with
  a Viterbi search over positions for the whole piece; changing position costs extra, open
  strings are no longer a bonus, and a string still ringing is not reused. Solos now stay in
  one box up the neck instead of being dragged to open position. Open chords keep their usual shapes.

Tried and dropped (no gain on the tuning set): triplet detection (GuitarSet has none; the synthetic
waltz's 8th-note triplets are still rounded to 16ths, tuplets are not written yet), shortening or
lengthening written note ends, dropping unplayable chord notes before tab (tab already does it),
stronger low-position and chord-shape priors for tab.

What still limits the score, and is outside the guitar step: the beat tracker reads bossa nova
at 2/3 of the real tempo on some tracks (tempo right on 72% of held-out tracks), and the key
signature is right on 63%. Both belong to the shared key/tempo/meter analysis.
Per-track numbers: `score_before_*.json`, `score_after_*.json`.
