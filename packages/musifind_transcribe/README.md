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
  Standard drum-set spelling: hi-hat G5 x, ride F5 x, crash A5 x, snare C5, toms E5/D5/A4, kick F4, hi-hat pedal D4 x;
  8ths/16ths beamed by beat (`<beam>` levels 1 and 2); each hit lasts to the next hit in its voice, at most to the
  end of its beat; bass-drum gaps are `<forward>` space, not rests (alphaTab ignores `print-object="no"` on rests);
  a bar identical to the one before gets a one-bar repeat sign (`<measure-repeat>`, rendered by alphaTab).
  ADTOF's single cymbal class is written as ride when it keeps time (3+ other cymbal hits within 2 beats) and as
  crash when it is a lone accent (GMD clips: 973/990 rides and 38/62 crashes written right; `written_as` in
  drum_events). `tests/check_musicxml.py` checks bar sums, beams and note types; `tests/test_drum_notation.py`.
* Drum rhythm (drums only, after the shared beat grid): `drum_meter.py` re-chooses the beat level (tracker
  tempo x1, 2, 1/2, 3/4, 4/3, 2/3, 3/2, plus a steady-tempo fit) and bar 1 from groove conventions:
  P(16th position in the bar | drum) counted from the Groove MIDI Dataset train split (kick on 1, snare backbeat
  on 2 and 4, ...), swing allowed, plus a tempo prior. Then `drum_grid.py` fine-tunes the phase within the beat
  and writes swung 8ths straight. `drum_meter.drum_downbeat(events, beats)` gives the drum evidence for bar 1 to
  the shared context. Measured with `eval_drums/score_eval.py` (hits on the right 16th of the right bar):
  67 GMD human clips 0.50 -> 0.77, 26 swung variants 0.74 -> 0.76 (vs drum_grid alone), 3 synth songs 0.97 -> 0.98.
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
* Drums: open vs closed hi-hat and tom pitch are not distinguished; crash vs ride is inferred from playing pattern, not heard.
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
