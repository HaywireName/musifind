"""Model wrappers. Each returns raw (unquantized) events from an isolated stem.

guitar -> Riley et al. 2024 high-resolution guitar model ("guitar-fl", MIT weights) when
          installed, else Spotify Basic Pitch (ONNX), polyphonic, Apache-2.0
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


# Riley et al. 2024, "High-Resolution Guitar Transcription via Domain Adaptation": a CRNN
# (Kong et al. high-resolution architecture) trained on guitar. Weights: Hugging Face
# xavriley/midi-transcription-models, guitar-fl.pth (MIT). Measured here against Basic Pitch
# (re-tuned) on the same stems, mean note F1: real mixes 0.77 -> 0.88, GuitarSet comping
# 0.74 -> 0.88, solos 0.85 -> 0.92, synthetic songs 0.84 -> 0.98 (see packages/eval_guitar).
HR_GUITAR = {"repo": "xavriley/midi-transcription-models", "file": "guitar-fl.pth",
             "onset_threshold": {"standard": 0.3, "sensitive": 0.2}}


def hr_guitar_available():
    try:
        import piano_transcription_inference  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=4)
def _hr_guitar_model(mode="standard", device="cpu"):
    from piano_transcription_inference import PianoTranscription, sample_rate
    model_dir = os.environ.get("MUSIFIND_MODEL_DIR", os.path.join(os.path.expanduser("~"), ".cache", "musifind", "models"))
    ckpt = os.path.join(model_dir, HR_GUITAR["file"])
    if not os.path.exists(ckpt):
        from huggingface_hub import hf_hub_download
        os.makedirs(model_dir, exist_ok=True)
        ckpt = hf_hub_download(HR_GUITAR["repo"], HR_GUITAR["file"], local_dir=model_dir)
    return PianoTranscription("Regress_onset_offset_frame_velocity_CRNN", device=device,
                              checkpoint_path=ckpt, segment_samples=10 * sample_rate, batch_size=8,
                              onset_threshold=HR_GUITAR["onset_threshold"][mode])


def hr_guitar_notes(stem_wav: str, mode: str = "standard", device: str | None = None):
    import librosa
    from piano_transcription_inference import sample_rate
    import io, contextlib
    device = device or default_device()
    with contextlib.redirect_stdout(io.StringIO()):   # the library prints while loading
        tr = _hr_guitar_model(mode, device)
    audio, _ = librosa.load(stem_wav, sr=sample_rate, mono=True)
    out = _transcribe_segments_parallel(tr, audio, device)
    onset = out["output_dict"]["reg_onset_output"]     # (frames, 88), 100 frames/s
    notes = []
    for e in out["est_note_events"]:
        pitch = int(e["midi_note"])
        f = int(round(e["onset_time"] * 100))
        win = onset[max(0, f - 2): f + 3, pitch - 21] if 21 <= pitch < 109 else np.array([0.0])
        conf = float(np.clip(win.max() if win.size else 0.0, 0, 1))
        notes.append(NoteEvent(onset=float(e["onset_time"]), offset=float(e["offset_time"]), pitch=pitch,
                               velocity=int(np.clip(e["velocity"], 1, 127)), confidence=conf, source=stem_wav))
    meta = {"model": "High-resolution guitar transcription (Riley et al. 2024, guitar-fl, MIT)",
            "params": {"onset_threshold": HR_GUITAR["onset_threshold"][mode]},
            "confidence_meaning": "peak onset regression output at the note's onset (0..1)"}
    return sorted(notes, key=lambda n: (n.onset, n.pitch)), meta


def _forward_quiet(model, x, batch_size):
    """piano_transcription_inference.inference.forward without its progress prints."""
    import torch
    dev = next(model.parameters()).device
    outs: dict = {}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            o = model(torch.as_tensor(x[i: i + batch_size], dtype=torch.float32, device=dev))
            for k, v in o.items():
                outs.setdefault(k, []).append(v.data.cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in outs.items()}


def _transcribe_segments_parallel(tr, audio, device):
    """Same as tr.transcribe(audio, None), but the 10 s segments are split across worker
    threads (see parallel.py) and nothing is printed, so no process-wide stdout redirect
    is needed and several calls can run at once. The library's own enframe/deframe and
    note post-processing are used unchanged."""
    from piano_transcription_inference.inference import RegressionPostProcessor
    from . import parallel
    x = audio[None, :]
    n = x.shape[1]
    pad = int(np.ceil(n / tr.segment_samples)) * tr.segment_samples - n
    x = np.concatenate((x, np.zeros((1, pad), dtype=x.dtype)), axis=1)
    segs = tr.enframe(x, tr.segment_samples)
    w = parallel.workers(device, len(segs))
    if w <= 1:
        out = _forward_quiet(tr.model, segs, tr.batch_size)
    else:
        def run(idx):
            o = _forward_quiet(tr.model, segs[idx], tr.batch_size)
            return [{k: v[j] for k, v in o.items()} for j in range(len(idx))]
        rows = parallel.map_segments(run, list(range(len(segs))), w)
        out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    for k in out:
        out[k] = tr.deframe(out[k])[0:n]
    pp = RegressionPostProcessor(tr.frames_per_second, classes_num=tr.classes_num,
                                 onset_threshold=tr.onset_threshold, offset_threshold=tr.offset_threshod,
                                 frame_threshold=tr.frame_threshold,
                                 pedal_offset_threshold=tr.pedal_offset_threshold)
    notes, pedals = pp.output_dict_to_midi_events(out)
    return {"output_dict": out, "est_note_events": notes, "est_pedal_events": pedals}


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
