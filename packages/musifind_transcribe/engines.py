"""Model wrappers. Each returns raw (unquantized) events from an isolated stem.

guitar -> Spotify Basic Pitch (ONNX), polyphonic, Apache-2.0
piano  -> Transkun 2.0 (bundled MIT weights, MAESTRO-trained, notes + sustain pedal);
          falls back to Basic Pitch if Transkun is not installed
drums  -> ADTOF (if installed) else a labelled heuristic band classifier (see drums_heuristic)
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np

from .events import NoteEvent

log = logging.getLogger(__name__)

# Basic Pitch settings. "sensitive" catches quieter notes at the cost of more false positives.
BP_PARAMS = {
    # Guitar thresholds were re-tuned on real recordings (GuitarSet, 16 tracks not used for
    # anything else): onset 0.6 / frame 0.4 / no melodia trick raised mean note F1 from
    # 0.75 to 0.79 (solo lines 0.75 -> 0.85, strummed comping 0.75 -> 0.74), mostly by
    # cutting extra notes. "sensitive" keeps the old, higher-recall settings.
    "guitar": {
        "standard": dict(onset_threshold=0.6, frame_threshold=0.4, minimum_note_length=80,
                         minimum_frequency=75.0, maximum_frequency=1400.0, melodia_trick=False),
        "sensitive": dict(onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=80,
                          minimum_frequency=75.0, maximum_frequency=1400.0, melodia_trick=True),
    },
    "piano": {
        "standard": dict(onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=80,
                         minimum_frequency=26.0, maximum_frequency=4200.0),
        "sensitive": dict(onset_threshold=0.4, frame_threshold=0.25, minimum_note_length=58,
                          minimum_frequency=26.0, maximum_frequency=4200.0),
    },
}


@lru_cache(maxsize=1)
def _bp_model():
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model
    return Model(ICASSP_2022_MODEL_PATH)


def basic_pitch_notes(stem_wav: str, instrument: str, mode: str = "standard"):
    from basic_pitch.inference import predict
    p = dict(BP_PARAMS[instrument][mode])
    p.setdefault("melodia_trick", True)
    _, _, note_events = predict(stem_wav, _bp_model(), multiple_pitch_bends=False, **p)
    notes = []
    for start, end, pitch, amplitude, _bends in note_events:
        amp = float(amplitude)
        notes.append(NoteEvent(onset=float(start), offset=float(end), pitch=int(pitch),
                               velocity=int(np.clip(round(amp * 127), 1, 127)),
                               confidence=float(np.clip(amp, 0, 1)), source=stem_wav))
    meta = {"model": "Spotify Basic Pitch ICASSP-2022 (ONNX)", "params": p,
            "confidence_meaning": "mean frame activation of the note (0..1)"}
    return sorted(notes, key=lambda n: (n.onset, n.pitch)), meta


def default_device():
    """GPU when available (production hosting), else CPU."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


@lru_cache(maxsize=2)
def _transkun_model(device="cpu"):
    import torch
    import moduleconf
    import importlib.resources as ir
    base = ir.files("transkun") / "pretrained"
    conf_mgr = moduleconf.parseFromFile(str(base / "2.0.conf"))
    TransKun = conf_mgr["Model"].module.TransKun
    model = TransKun(conf=conf_mgr["Model"].config).to(device)
    ckpt = torch.load(str(base / "2.0.pt"), map_location=device)
    model.load_state_dict(ckpt.get("best_state_dict", ckpt.get("state_dict")), strict=False)
    model.eval()
    return model


def transkun_available():
    try:
        import transkun  # noqa: F401
        import moduleconf  # noqa: F401
        return True
    except Exception:
        return False


def transkun_notes(stem_wav: str, device: str | None = None):
    import torch
    import soundfile as sf
    device = device or default_device()
    model = _transkun_model(device)
    audio, fs = sf.read(stem_wav, dtype="float32", always_2d=True)
    if fs != model.fs:
        import soxr
        audio = soxr.resample(audio, fs, model.fs)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)   # model expects stereo
    with torch.no_grad():
        est = model.transcribe(torch.from_numpy(np.ascontiguousarray(audio)).to(device),
                               discardSecondHalf=False)
    notes, pedal = [], []
    for n in est:
        if n.pitch > 0:
            notes.append(NoteEvent(onset=float(n.start), offset=float(n.end), pitch=int(n.pitch),
                                   velocity=int(n.velocity), confidence=1.0, source=stem_wav))
        elif -n.pitch == 64:
            pedal.append({"type": "sustain", "start": float(n.start), "end": float(n.end)})
    meta = {"model": "Transkun 2.0 (pretrained on MAESTRO, bundled weights, MIT)",
            "confidence_meaning": "Transkun gives no per-note score; confidence here is "
                                  "source attribution from the isolation dominance curve only"}
    return sorted(notes, key=lambda n: (n.onset, n.pitch)), sorted(pedal, key=lambda p: p["start"]), meta
