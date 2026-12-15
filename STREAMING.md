# Streaming score: contracts

Goal: the first measures appear within seconds of picking an instrument, more measures
are appended continuously, the part of the song the user is looking at is processed
first, and a song that was processed before is instant.

## Flow

1. Job starts. The backend tracks the beat on the **full mix** once
   (`musifind_transcribe.stream.prepare_grid`, a few seconds, cached by file hash).
   This fixes tempo, meter and every bar line for the whole song up front, so measures
   never move when more audio is transcribed.
2. The backend cuts the song into **segments** of whole bars (about 8 s each,
   `segment_bars(grid, target_s)`).
3. Separation reports finished audio ranges through `on_segment(seg)` (see below),
   in any order. When a segment's audio range is fully separated, a pool of
   transcription workers runs `stream.detect_segment` on just that slice. The segment
   nearest to the measure the user is viewing goes first.
4. After each segment, `stream.assemble` rebuilds the MusicXML from all events so far
   (cheap: quantise on the fixed grid + write XML). Measures not transcribed yet are
   empty hidden-rest measures marked "Not transcribed yet" — never invented notes.
   The backend pushes it to the browser as an SSE `partial` event.
5. When every segment is done, `assemble(..., final=True)` gives the final result.

## Separation hook (`musifind_separation.isolate`)

```
isolate(..., on_segment=callable, priority=callable)
on_segment(seg: dict) with
    start_s, end_s   float  the range of the song whose stem samples are final
    stem_wav         str    wav of the chosen instrument's stem for exactly [start_s, end_s)
    mix_wav          str    the mix for the same range
    other_stems      dict   name -> wav for the same range (optional)
priority() -> float | None  seconds into the song the user is looking at; separation
                            that runs chunks in parallel should start with the chunks
                            nearest to it. None = in order.
```
Ranges may arrive out of order and may overlap; the backend only needs each
transcription segment to be covered by the union of the ranges it has received.
The existing prefix-style `on_preview` keeps working.

## Transcription streaming API (`musifind_transcribe.stream`)

```
prepare_grid(mix_wav) -> dict                 JSON-safe: tempo_bpm, beats_per_bar,
                                               bar_times (start s of every bar, plus end),
                                               duration_s, beat_tracking, guesses
segment_bars(grid, target_s=8.0) -> list[dict]  {index, bar_from, bar_to, start_s, end_s}
detect_segment(instrument, stem_wav, offset_s, keep_from_s, keep_to_s, mode="standard",
               isolation=None) -> dict         {"events": [...absolute-time event dicts],
                                                "engine": {...}, "removed": {...}}
assemble(instrument, grid, events, covered, mode="standard", final=False,
         isolation=None) -> dict               same keys as transcribe() plus
                                               "measures": {"total": N, "ready": [1-based]}
```

## Backend API additions

- SSE `GET /api/uploads/{u}/jobs/{j}/events` also sends
  `{"type": "partial", "partial": {...}}` with `musicxml`, `musicxml_tab`,
  `measures`, `covered_s`, `duration_s`, `bar_times`, `revision`.
- `GET /api/uploads/{u}/jobs/{j}/partial` returns the latest partial (404 if none).
- `POST /api/uploads/{u}/jobs/{j}/focus` body `{"measure": int}` — the measure the
  user is looking at; its segment is transcribed next.
- Results, separation and the beat grid are cached by the audio's SHA-256 in
  `data/cache/<sha>/`, so a repeat upload of the same song completes instantly.

## Measured (CPU, 4 cores, 60 s pop clip, guitar, real models)

Bar lines (empty score) on screen at 1.6 s; first 3 transcribed measures at 33 s, then
3 more after every separation chunk; final score 1 s after separation finished
(106.7 s total, of which transcription only 2.7 s after separation). The same file
uploaded again: completed in 0.01 s from the hash cache. Separation is now the only
real wait; on a GPU it shrinks accordingly.
