"""Run the ADTOF drum model once per clip and cache its raw hits, so score-level
post-processing (grid, meter, groove priors, notation) can be evaluated in seconds.

Usage: python cache_adtof.py DIR [DIR ...]
Each DIR holds clip folders with drums.wav; writes <clip>/adtof_events.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from musifind_transcribe import drums  # noqa: E402


def main(dirs):
    for d in dirs:
        for wav in sorted(Path(d).glob("*/drums.wav")):
            out = wav.parent / "adtof_events.json"
            if out.exists():
                continue
            ev, meta = drums.adtof_drums(str(wav), "standard")
            json.dump({"meta": meta, "events": [{"onset": e.onset, "component": e.component,
                                                  "velocity": e.velocity, "confidence": e.confidence}
                                                 for e in ev]}, open(out, "w"))
            print(wav.parent.name, len(ev), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
