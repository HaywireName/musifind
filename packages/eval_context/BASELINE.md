# Musical-context baseline

Run on 2026-12-15 at commit `6902fa8`, with the working tree as it was then: `analysis.py`
modified and `chords.py` not yet committed. That code uses librosa `beat_track`,
chroma-novelty meter, Temperley key profiles and `chords.py`. Command:

    python packages/eval_context/run_eval.py --jobs 4 --per-song --out packages/eval_context/results/baseline.json

| set | n | s/song | tempo1 | tempo2 | beatF | AMLt | dbF | meter | keyW | key= | keySeg | root | majmin | mirex | 7ths |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| guitarset_comp | 40 | 2.32 | 0.600 | 0.625 | 0.357 | 0.549 | 0.140 | 0.800 | 0.470 | 0.425 | - | 0.564 | 0.504 | 0.549 | 0.282 |
| guitarset_solo | 12 | 3.15 | 0.833 | 0.833 | 0.479 | 0.625 | 0.238 | 0.500 | 0.342 | 0.250 | - | 0.132 | 0.105 | 0.205 | 0.046 |
| synth | 32 | 1.68 | 0.781 | 0.938 | 0.850 | 0.841 | 0.722 | 0.844 | 0.856 | 0.812 | 0.831 | 0.861 | 0.840 | 0.869 | 0.638 |
| testdata | 3 | 1.56 | 1.000 | 1.000 | 0.980 | 0.961 | 0.928 | 1.000 | 0.167 | 0.000 | - | 0.955 | 0.919 | 0.919 | 0.444 |

The full run took 54 s of wall time on 4 cores. The s/song figure includes numba/JIT warm-up
for the first song in each worker. The per-song rows are in `results/baseline.json`.

## Breakdowns

GuitarSet comp tracks, by style:

| style | n | tempo1 | tempo2 | beatF | dbF | meter | key= | majmin |
|---|---|---|---|---|---|---|---|---|
| BN (bossa) | 12 | 0.92 | 0.92 | 0.13 | 0.08 | 0.92 | 0.75 | 0.59 |
| Funk | 10 | 0.40 | 0.50 | 0.44 | 0.16 | 0.60 | 0.20 | 0.39 |
| Jazz | 6 | 0.50 | 0.50 | 0.33 | 0.08 | 1.00 | 0.17 | 0.24 |
| Rock | 6 | 0.67 | 0.67 | 0.77 | 0.31 | 0.67 | 0.33 | 0.61 |
| SS | 6 | 0.33 | 0.33 | 0.28 | 0.10 | 0.83 | 0.50 | 0.69 |

Synthetic songs, by meter and by how the song starts:

| group | n | tempo1 | tempo2 | beatF | dbF | meter | key= | majmin |
|---|---|---|---|---|---|---|---|---|
| 3/4 | 5 | 1.00 | 1.00 | 0.79 | 0.79 | 1.00 | 1.00 | 0.86 |
| 4/4 | 23 | 0.87 | 1.00 | 0.93 | 0.73 | 0.96 | 0.83 | 0.84 |
| 6/8 | 4 | 0.00 | 0.50 | 0.44 | 0.59 | 0.00 | 0.50 | 0.83 |
| pickup and/or offset | 18 | 0.67 | 0.89 | 0.83 | 0.75 | 0.78 | 0.78 | 0.82 |
| starts on the downbeat | 14 | 0.93 | 1.00 | 0.87 | 0.68 | 0.93 | 0.86 | 0.87 |

## Observations

- **Bossa nova and off-beat locking.** On BN the tempo is right in 11 of 12 tracks, but
  beat F is 0.13. The tracker locks onto the off-beat: the median estimated beat phase is
  0.55 to 0.65 of a beat. The onset histogram shows the strums sitting on the annotated grid,
  so the annotation is correct and the error is a phase (anti-phase) error. AMLt is
  higher than beat F because it forgives off-beat tracking.
- **Wrong metrical level.** Funk, singer-songwriter and jazz tracks often get a tempo 4/3
  or 3/2 of the true one (for example 97 BPM estimated as 127, or 68 as 103). Neither x2 nor
  x3 corrects these, so tempo2 stays low.
- **Downbeats are the weakest stage on real audio.** dbF is 0.14 on comp tracks.
- **Global key.** The usual errors are the relative major or minor (F minor estimated as
  Ab major) and the subdominant or dominant. On the 3 testdata songs all three keys are
  wrong by a fifth: C estimated as F, E minor as A minor, F as C.
- **6/8 is never detected.** All four 6/8 songs are reported as 3/4. The tempo comes out
  at the eighth-note or quarter-note level: 1.5x, 2x or 3x the dotted-quarter tempo.
- **Pickups and leading silence.** Songs that start with a pickup or leading silence lose
  about 0.25 tempo1 and 0.15 meter accuracy compared with songs that start on the downbeat.
- **Solo tracks.** The chord scores are low (majmin 0.11). That is expected: there is a
  single melodic line and no comping. The truth gives the underlying harmony.
