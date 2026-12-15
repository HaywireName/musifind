# Drum score evaluation

Checks whether the *written* drum part is right: each hit must be on the right 16th of the
right bar (after the best whole-bar shift), not just heard at the right time.

* `make_gmd.py GMD_DIR OUT` renders Groove MIDI Dataset (CC BY 4.0, human drummers playing to a
  click) test-split clips with FluidSynth -> `/mnt/project-files/musifind/eval/drums_gmd/`.
* `make_swing.py` builds swung-8th variants -> `/mnt/project-files/musifind/eval/drums_gmd_swing/`.
* `cache_adtof.py DIR...` runs the drum model once per clip (`adtof_events.json`), so a full
  evaluation of the rhythm/notation steps takes a few minutes.
* `score_eval.py OUT.json [--sets gmd,swing,synth]` runs the real `transcribe()` and reports
  score_f1 (right 16th, right bar), beat_f1 (any whole-beat shift), onset_f1 (hit times),
  tempo_ok, downbeat_ok. Clips whose truth is not on a 16th grid (shuffles, very loose takes)
  are reported but left out of the averages.
* `train_profiles.py GMD_DIR` counts the groove prior used by `drum_meter.py` from the
  GMD *train* split only.

Results (`results/`): `baseline.json` (before), `drum_grid.json` (grid + swing only),
`final.json` (this version).

| set | score_f1 before | after | tempo right | bar 1 right |
|---|---|---|---|---|
| 67 GMD human clips | 0.504 | 0.768 | 52% -> 88% | 31% -> 81% |
| 26 swung variants | 0.740 (grid only) | 0.757 | | |
| 3 synthetic songs | 0.973 | 0.985 | 100% | 100% |

Drummers 1/3/5 were used for tuning; held-out drummers 7/8/9: score_f1 0.498 -> 0.790.
