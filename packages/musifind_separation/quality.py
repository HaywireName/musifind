"""Isolation quality and confidence estimates.

There is no ground truth at inference time, so these are proxies:

energy_share_db   stem energy relative to the mix. Very low means the
                  instrument is probably absent.
active_fraction   share of 20 ms frames where the stem is within 30 dB of the
                  mix and above -50 dBFS.
dominance_active  mean of stem / (stem + rest) energy over active frames. Low
                  means the stem is buried under other instruments, so the
                  transcription will be hard and leakage is more likely.
type_consistency  harmonic share (guitar, piano) or percussive share (drums)
                  of the stem, via HPSS. A guitar stem that is mostly
                  percussive is carrying drum leakage, and vice versa.
max_overlap       highest spectral similarity (cosine of mel spectrograms)
                  between the stem and any other stem from the same model.
                  High overlap means the model split one sound between two
                  stems, typical for guitar vs piano confusion.

The final `confidence` is a weighted blend of these, mapped to 0..1 with
hand-set thresholds. It is a heuristic, not a calibrated probability; the
thresholds were sanity-checked on the synthetic test set in eval/ only.
"""
from __future__ import annotations

import numpy as np

HOP_S = 0.02
SR_ANALYSIS = 22050


def _db(v):
    return 10 * np.log10(np.maximum(v, 1e-12))


def _frame_energy(x: np.ndarray, sr: int, hop_s=HOP_S) -> np.ndarray:
    mono = x.mean(0) if x.ndim == 2 else x
    hop = int(sr * hop_s)
    n = len(mono) // hop
    fr = mono[: n * hop].reshape(n, hop).astype(np.float64)
    return np.mean(fr ** 2, axis=1)


def _mel(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    mono = librosa.resample(x.mean(0), orig_sr=sr, target_sr=SR_ANALYSIS)
    return librosa.feature.melspectrogram(y=mono, sr=SR_ANALYSIS, n_fft=2048, hop_length=512,
                                          n_mels=96, power=1.0)


def _harmonic_share(x: np.ndarray, sr: int) -> float:
    import librosa
    mono = librosa.resample(x.mean(0), orig_sr=sr, target_sr=SR_ANALYSIS)
    S = np.abs(librosa.stft(mono, n_fft=2048, hop_length=512))
    H, P = librosa.decompose.hpss(S, margin=1.0)
    h, p = float(np.sum(H ** 2)), float(np.sum(P ** 2))
    return h / max(h + p, 1e-12)


def _ramp(v, lo, hi):
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))


def assess(instrument: str, mix: np.ndarray, stem: np.ndarray, residual: np.ndarray,
           others: dict[str, np.ndarray], sr: int) -> dict:
    e_mix = float(np.mean(mix.astype(np.float64) ** 2))
    e_stem = float(np.mean(stem.astype(np.float64) ** 2))
    share_db = float(_db(e_stem / max(e_mix, 1e-12)))

    fs, fr, fm = _frame_energy(stem, sr), _frame_energy(residual, sr), _frame_energy(mix, sr)
    dom = fs / np.maximum(fs + fr, 1e-12)
    active = (_db(fs) > -50) & (_db(fs) > _db(fm) - 30)
    active_fraction = float(active.mean()) if len(active) else 0.0
    dom_active = float(dom[active].mean()) if active.any() else 0.0

    harm = _harmonic_share(stem, sr) if e_stem > 1e-10 else 0.0
    type_consistency = (1.0 - harm) if instrument == "drums" else harm

    overlaps = {}
    if others and e_stem > 1e-10:
        ms = _mel(stem, sr)
        for k, o in others.items():
            if float(np.mean(o ** 2)) < 1e-9:
                overlaps[k] = 0.0
                continue
            mo = _mel(o, sr)
            n = min(ms.shape[1], mo.shape[1])
            a, b = ms[:, :n].ravel(), mo[:, :n].ravel()
            overlaps[k] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    max_overlap_src = max(overlaps, key=overlaps.get) if overlaps else None
    max_overlap = overlaps.get(max_overlap_src, 0.0) if max_overlap_src else 0.0

    parts = {
        "presence": _ramp(share_db, -30, -10),
        "activity": _ramp(active_fraction, 0.0, 0.3),
        "dominance": _ramp(dom_active, 0.05, 0.4),
        "type": _ramp(type_consistency, 0.4, 0.8),
        "separation": 1.0 - _ramp(max_overlap, 0.5, 0.9),
    }
    weights = {"presence": 0.25, "activity": 0.15, "dominance": 0.25, "type": 0.2, "separation": 0.15}
    if not overlaps:  # single-source specialist model (drums): no sibling stems to compare
        parts.pop("separation"); weights.pop("separation")
    confidence = round(sum(parts[k] * weights[k] for k in parts) / sum(weights.values()), 3)

    warnings = []
    if share_db < -35 or active_fraction < 0.02:
        status = "not_detected"
        warnings.append(f"Very little {instrument} was found in this recording; it may not be present.")
    elif confidence < 0.5:
        status = "low_confidence"
    else:
        status = "ok"
    if status != "not_detected":
        if dom_active < 0.15:
            warnings.append(f"The {instrument} is quiet relative to the other instruments; notes may be missed.")
        if parts["type"] < 0.5:
            kind = "pitched (non-drum)" if instrument == "drums" else "percussive"
            warnings.append(f"The isolated {instrument} track contains a lot of {kind} sound, likely leakage from other instruments.")
        if max_overlap >= 0.75:
            warnings.append(f"The {instrument} and {max_overlap_src} stems sound alike; the model may be mixing them up.")
    if float(np.mean(np.abs(mix) >= 0.999)) > 0.001:
        warnings.append("The original recording is clipped, which can reduce separation quality.")

    return {
        "status": status,
        "confidence": confidence,
        "reliable": status == "ok",
        "warnings": warnings,
        "metrics": {
            "energy_share_db": round(share_db, 2),
            "active_fraction": round(active_fraction, 3),
            "dominance_active": round(dom_active, 3),
            "type_consistency": round(type_consistency, 3),
            "overlap_with_other_stems": {k: round(v, 3) for k, v in overlaps.items()},
            "confidence_parts": {k: round(v, 3) for k, v in parts.items()},
        },
        "dominance": {
            "hop_s": HOP_S,
            "description": "per-frame stem energy / (stem + rest); stem_db is stem frame level in dBFS",
            "dominance": np.round(dom, 3).tolist(),
            "stem_db": np.round(_db(fs), 1).tolist(),
            "active": active.astype(int).tolist(),
        },
    }
