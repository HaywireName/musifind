"""Drum event detection and classification.

Preferred: ADTOF (Zehren et al. 2023; 5 classes kick/snare/tom/hihat/cymbal). It is
NOT installed yet (pending owner approval), so `adtof_available()` is normally False.

Fallback: `heuristic_drums`, a signal-processing classifier with no trained model.
It detects hits reliably on a clean drum stem but its *component labels* are crude, so
every label it produces is flagged `heuristic_label` and capped at 0.6 confidence.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import librosa

from .events import DrumEvent

SR = 44100
HOP = 441          # 10 ms
NFFT = 2048

BANDS = {           # Hz
    "low": (30, 120),       # kick fundamental
    "body": (150, 500),     # snare / tom body
    "wires": (1500, 6000),  # snare wires
    "air": (7000, 16000),   # hats / cymbals
}


def adtof_available():
    try:
        import adtof_pytorch  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=2)
def _adtof_model(device="cpu"):
    """The ADTOF Frame-RNN with its packaged weights, built once per device (the library's
    transcribe_to_midi rebuilds and reloads it on every call). Activations are identical."""
    import adtof_pytorch as ad
    model = ad.create_frame_rnn_model(ad.calculate_n_bins())
    model.eval()
    w = ad.get_default_weights_path()
    if w and os.path.exists(w):
        model = ad.load_pytorch_weights(model, str(w), strict=False)
    return model.to(device)


def adtof_activations(audio_path, device=None):
    """[1, frames, 5] ADTOF activations at 100 fps (same as transcribe_to_midi's)."""
    import torch
    import adtof_pytorch as ad
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _adtof_model(device)
    x = ad.load_audio_for_model(str(audio_path)).to(device)
    with torch.inference_mode():
        return model(x).cpu().numpy()


ADTOF_CLASSES = {35: "kick", 38: "snare", 47: "tom", 42: "hihat", 49: "cymbal"}


def adtof_drums(stem_wav: str, mode: str = "standard", thresholds=None):
    """ADTOF Frame-RNN (Zehren et al. 2023) via the ADTOF-pytorch port. 5 classes:
    kick, snare, tom, hi-hat, cymbal (crash and ride are one class; open and closed
    hi-hat are one class). Confidence is the model's activation at the picked peak."""
    from adtof_pytorch.post_processing import PeakPicker, FRAME_RNN_THRESHOLDS, LABELS_5
    fps = 100
    pred = adtof_activations(stem_wav)
    act = pred[0]                                     # [time, 5]
    thr = list(FRAME_RNN_THRESHOLDS) if not isinstance(FRAME_RNN_THRESHOLDS, float) else [FRAME_RNN_THRESHOLDS] * 5
    if mode == "sensitive":
        thr = [t * 0.75 for t in thr]
    if thresholds is not None:
        thr = list(thresholds)
    peaks = PeakPicker(thresholds=thr, fps=fps).pick(pred, labels=LABELS_5, label_offset=0)[0]
    events = []
    for ci, lab in enumerate(LABELS_5):
        for t in peaks.get(lab, []):
            f = int(round(float(t) * fps))
            a = float(act[max(0, f - 2): f + 3, ci].max()) if f < len(act) else thr[ci]
            vel = int(np.clip(round(40 + 87 * a), 1, 127))
            events.append(DrumEvent(onset=float(t), component=ADTOF_CLASSES[lab], velocity=vel,
                                    confidence=float(np.clip(a, 0, 1)), source=stem_wav))
    events.sort(key=lambda e: (e.onset, e.component))
    meta = {"model": "ADTOF Frame-RNN (Zehren et al. 2023), PyTorch port xavriley/ADTOF-pytorch",
            "confidence_meaning": "model activation at the detected peak (0..1)",
            "components_supported": ["kick", "snare", "tom", "hihat", "cymbal"],
            "not_supported": ["open vs closed hi-hat", "crash vs ride", "tom pitch"],
            "thresholds": thr}
    return events, meta


def _band_flux(S, freqs):
    out = {}
    logS = np.log1p(100 * S)
    for name, (lo, hi) in BANDS.items():
        idx = (freqs >= lo) & (freqs < hi)
        band = logS[idx]
        flux = np.maximum(0, np.diff(band, axis=1, prepend=band[:, :1])).sum(axis=0)
        out[name] = flux
    energy = {name: S[(freqs >= lo) & (freqs < hi)].sum(axis=0) for name, (lo, hi) in BANDS.items()}
    return out, energy


def heuristic_drums(stem_wav: str, mode: str = "standard"):
    y, sr = librosa.load(stem_wav, sr=SR, mono=True)
    if np.max(np.abs(y)) < 1e-4:
        return [], {"model": "heuristic", "note": "stem is silent"}
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=NFFT)
    flux, energy = _band_flux(S, freqs)
    total = sum(flux.values())
    delta = 0.07 if mode == "standard" else 0.04
    onsets = librosa.onset.onset_detect(onset_envelope=total / (total.max() + 1e-9), sr=sr,
                                        hop_length=HOP, units="frames", backtrack=False,
                                        delta=delta, wait=3)
    if len(onsets) == 0:
        return [], {"model": "heuristic", "note": "no onsets"}

    def peak(arr, f):
        return arr[max(0, f - 1): f + 3].max()

    # per-band normalisation: 95th percentile of that band's flux at detected onsets
    ref = {b: np.percentile([peak(flux[b], f) for f in onsets], 95) + 1e-9 for b in BANDS}
    events = []
    n_frames = S.shape[1]
    for f in onsets:
        z = {b: peak(flux[b], f) / ref[b] for b in BANDS}
        t = float(f * HOP / sr)
        vel = int(np.clip(round(30 + 97 * min(1.0, peak(total, f) / np.percentile(total[onsets], 95))), 1, 127))
        labels = []
        # thresholds tuned on the 4 shared/synthetic test clips (small set: may overfit)
        if z["low"] > 0.6 and z["low"] > 0.8 * z["body"]:
            labels.append(("kick", z["low"]))
        if z["wires"] > 0.45 and z["body"] > 0.7:
            labels.append(("snare", min(z["wires"], z["body"] * 1.5)))
        elif z["body"] > 0.55 and z["wires"] < 0.3 and not any(l == "kick" for l, _ in labels):
            labels.append(("tom", z["body"]))
        if z["air"] > 0.6:
            # cymbal vs hi-hat: how much high-band energy remains 300 ms later
            a0 = energy["air"][f: f + 3].max() + 1e-12
            a1 = energy["air"][min(n_frames - 1, f + 30): min(n_frames, f + 36)].mean() if f + 30 < n_frames else 0
            sustain = a1 / a0
            labels.append(("crash" if sustain > 0.4 else "hihat_closed", z["air"]))
        flags = ["heuristic_label"]
        if not labels:
            # keep the hit; give it the most likely part but mark it clearly uncertain
            guess = max((("kick", z["low"]), ("snare", z["wires"]), ("hihat_closed", z["air"])),
                        key=lambda x: x[1])
            labels.append((guess[0], -1.0))
            flags = flags + ["uncertain_component"]
        for comp, strength in labels:
            conf = 0.2 if strength < 0 else float(np.clip(0.3 + 0.3 * min(1.0, strength), 0, 0.6))
            events.append(DrumEvent(onset=t, component=comp, velocity=vel, confidence=conf,
                                    source=stem_wav, flags=list(flags)))
    meta = {"model": "heuristic band-energy classifier (no trained model)",
            "confidence_meaning": "rough label confidence, capped at 0.6; hit timing is more "
                                  "reliable than the component label",
            "components_supported": ["kick", "snare", "tom", "hihat_closed", "crash"],
            "not_supported": ["open vs closed hi-hat", "ride vs crash", "tom pitch"]}
    return events, meta
