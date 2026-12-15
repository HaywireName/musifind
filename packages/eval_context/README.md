# eval_context: scoring the song-level musical context

`run_eval.py` runs `musifind_transcribe.context.analyze()` on songs with ground truth. It
scores tempo, beats, downbeats, meter, key (global and per segment) and chords with
`mir_eval`. It prints a markdown table and writes a JSON file. `BASELINE.md` holds the first
results.

```
cd /home/user/musifind
python packages/eval_context/run_eval.py                       # all sets, 4 processes
python packages/eval_context/run_eval.py --sets synth --limit 5 --per-song
python packages/eval_context/run_eval.py --only BN --sets guitarset --per-song
```

| option | meaning |
|---|---|
| `--sets` | `guitarset,synth,testdata` (default: all) |
| `--limit N` | at most N songs per set |
| `--only SUBSTR` | only song folders whose name contains `SUBSTR` |
| `--jobs` | number of processes (default 4) |
| `--out` | JSON output (default `results/latest.json`) |
| `--per-song` | also print a row for every song |

The table splits GuitarSet into `guitarset_comp` and `guitarset_solo`. Each set gets one
row with these metrics:

- `tempo1`: within 4 % of the true tempo.
- `tempo2`: within 4 % after allowing x2, /2, x3 or /3.
- `beatF`: `mir_eval.beat.f_measure` with a 70 ms window. Beats are not trimmed, because
  the clips are short.
- `AMLt`: `mir_eval` continuity score that accepts double or half tempo and off-beat
  tracking.
- `dbF`: F-measure on the bar lines.
- `meter`: the estimated beats per bar is correct. For 6/8, the truth is 2 dotted-quarter
  beats per bar, and an estimate of `6/8` also counts as correct.
- `keyW`: `mir_eval.key.weighted_score`.
- `key=`: the global key is exactly right.
- `keySeg`: the fraction of time where `ctx.key_at(t)` is correct, sampled every 0.25 s.
  Only songs with key segments in their truth get this metric.
- `root`, `majmin`, `mirex`, `7ths`: from `mir_eval.chord.evaluate`.
- `s/song`: the wall time of `analyze()` with no cache.

The evaluator copes with an empty `ctx.chords` (it scores it as all `N`), with labels
`mir_eval` rejects (scored as `X`) and with overlapping chord spans (they are clipped).

## Data (`/mnt/project-files/musifind/eval/context/`)

Every song folder holds `mix.wav` (mono, 22050 Hz, 16-bit) and `truth.json`. Each truth
file has `tempo_bpm`, `beats`, `downbeats`, `beats_per_bar`, `key_tonic_pc`, `mode`,
`key` and `chords` (`start`, `end`, `label` in `mir_eval` syntax). Synthetic songs also have
`meter`, `key_segments`, `pickup_beats`, `offset_s`, `texture` and `song.mid`.

### guitarset/ (52 tracks: 40 comp, 12 solo)

These are real acoustic-guitar recordings from GuitarSet (Xi et al., ISMIR 2018), licensed
CC BY 4.0. If you publish results, cite the dataset. The files come from the Hugging Face
mirror `jhartquist/guitarset`, parquet shards 0000, 0005, 0010 and 0015 (about 450 MB
each). They cover players 00, 01, 03 and 05 and all five styles: bossa nova (BN), Funk,
Jazz, Rock and singer-songwriter (SS). The audio is the `audio_mono_mic` column.

To rebuild:

```
for i in 0000 0005 0010 0015; do curl -sL -o /tmp/ctxeval/pq/$i.parquet \
  https://huggingface.co/datasets/jhartquist/guitarset/resolve/main/data/train/$i.parquet; done
python packages/eval_context/make_guitarset.py /mnt/project-files/musifind/eval/context/guitarset/ \
  /tmp/ctxeval/pq/*.parquet --solo-per-file 3 --delete
```

Things to know about these annotations:

- **Beats.** `beats_s` is a perfectly isochronous grid that starts at 0.0. The players
  recorded to a click. The onset phase histograms confirm that the guitar sits on this grid.
- **Chords.** The chords are the *performed* labels inferred from the comp take, for
  example `D#:sus2(7)/1` or `G#:maj6(2,b5,*5)/1`. They are not the simple lead-sheet
  chords. Solo takes carry the same chords as their comp take, i.e. the harmony being
  soloed over. The labels are valid `mir_eval` syntax. Because unusual qualities such as
  sus2 and power chords are excluded from `majmin` and `sevenths`, those scores cover only
  part of each song.
- **Downbeats.** No downbeats are shipped. Every chord onset falls on a beat index that is
  a multiple of 4 counted from beat 0. So beat 0 is taken as a downbeat, the meter is 4/4,
  and `downbeats = beats[::4]`, marked `downbeats_inferred: true`. All the progressions
  are 12-bar or 16-bar forms in 4/4, including the jazz ones. None is a waltz.
- **Key.** The key is the dataset's `key`/`mode` metadata. For example, Jazz2 is labelled
  Bb minor even though it opens on Eb:min7.

### synth/ (32 songs, 33 to 37 s each)

`make_synth.py OUT_DIR` builds these songs deterministically from seeds. It composes each
song from roman-numeral progressions, renders it with FluidSynth and the FluidR3 GM
soundfont, and saves mono audio. FluidSynth was installed with
`apt-get install -y fluidsynth fluid-soundfont-gm`. The set covers:

- **Keys.** All 24 keys.
- **Tempo.** 52 to 180 BPM. The 6/8 songs are at 52 to 70 dotted-quarter beats per minute.
- **Meter.** 23 songs in 4/4, 5 in 3/4 and 4 in 6/8.
- **Pickups and offsets.** 12 songs have a pickup of 1 to 2 beats and 12 have 0.2 to 1.2 s
  of leading silence.
- **Key changes.** Five songs modulate: up a tone, up a semitone, to the dominant, or to the
  relative key.
- **Progressions.** Pop, fifties, ii-V-I, jazz turnaround, 12-bar blues, canon with
  inversions, borrowed iv, bVI and bVII, secondary dominants, Andalusian, minor ii-V-i,
  minor blues and Phrygian bII.
- **Harmonic rhythm.** Mostly one chord per bar, plus some half-bar changes and one song
  with two bars per chord.
- **Textures.** Strummed steel, nylon and overdriven guitar, fingerpicked arpeggios, piano
  arpeggios, block piano, e-piano comping with walking bass and ride, pads and strings,
  organ and melody. Some songs have no drums and some have no bass.

The conventions in these truth files:

- `beats` start at the first sounded beat, including the pickup.
- `downbeats` start at the first full bar.
- The chord is `N` over leading silence and the pickup.
- The global key is the home key (the first segment).
- In 6/8 there are 2 beats per bar and `tempo_bpm` counts dotted quarters.

Caveat: synthesized audio is cleaner than real recordings, so treat these scores as an
upper bound.

### testdata (3 songs, `/mnt/project-files/musifind/testdata/`)

These are the existing reference songs. Their truth is derived on the fly: one count-in bar
from 0 s, then the progression at one chord per bar.
