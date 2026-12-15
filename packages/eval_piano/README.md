# Piano notation benchmark (Dec 2026)

Answers: does the piano score MusiFind writes match what a real score says?

## Ground truth

135 excerpts (first 24 bars) of real piano scores from the ASAP dataset
(https://github.com/fosfrancesco/asap-dataset, CC BY-NC-SA 4.0, used only for
evaluation and never copied into this repo). Only single-part scores in a constant 2/4,
3/4 or 4/4 are used. Pieces are split by name hash into **dev** (68, used for tuning) and
**test** (56, only for reporting).

    git clone --depth 1 https://github.com/fosfrancesco/asap-dataset
    python truth.py asap-dataset <unused> piano_truth.json      # ~2 min
    python run_eval.py piano_truth.json --split dev              # ~10 s

`run_eval.py` turns each score into a simulated transcriber output (expressive tempo,
onset/release jitter, early releases, beat-tracker jitter, 2% missed + 3% ghost notes),
runs the real `musifind_transcribe.piano.notate`, parses the MusicXML it writes and
compares every note with the score. Meter and downbeat are given (another module owns
those). See the docstring for metric definitions.

## Results (held-out test split, 56 excerpts, 33,941 notes)

| metric | before | after |
|---|---|---|
| notes found (F1) | 0.971 | 0.975 |
| onset in the right place | 82.8% | 96.7% |
| written length exactly right | 61.0% | 85.1% |
| letter name + accidental right | 91.4% | 93.6% |
| on the right staff (hand) | 84.2% | 89.1% |
| key signature right | 75.0% | 89.3% |
| symbols vs the real score (1.0 = as busy) | 1.15 | 1.13 |

Dev split: onset 86.5 -> 97.0%, length 68.6 -> 85.1%, spelling 92.2 -> 95.3%,
staff 83.4 -> 89.2%, key 57 -> 91%. Full rows: `results_*.json`.

Robustness check (not tuned for): with pianists releasing at 50-110% or 85-125% of the
written value instead of the simulated 70-100%, written-length accuracy stays at 81% / 76%
(before: 60% / 59%).

## What changed

* `pquant.py` rhythm: near-simultaneous onsets become one chord; the beat grid is refit
  to the notes; each beat chooses straight 16ths/32nds or triplets (error + complexity
  cost); written lengths assume early release and that a note usually lasts until the
  hand's next note. Triplets are written with `<time-modification>` and `<tuplet>`.
* `spelling.py` key + spelling: Temperley key profiles over 1-bar segments with a
  Viterbi path for modulations; the signature comes from the opening key; each note is
  spelled on the line of fifths near its local key and the notes sounding around it
  (G# in A minor, chords as stacked thirds).
* `hands.py` staff split: beam search that cuts every chord between the hands, with
  costs for hand span (> a 9th), more than five notes, hand crossing and jumps.

## Limits

Simulated input is cleaner than real Transkun output on a separated stem; classical
excerpts are a harder, different style than pop songs. The numbers say which choice is
better, not the exact accuracy users will see.
