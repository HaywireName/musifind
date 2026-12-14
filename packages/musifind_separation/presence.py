"""Fast instrument-presence estimate, run right after upload.

Method: run htdemucs_6s on up to three 10 s excerpts (25%, 50%, 75% through
the song, or the whole file if short) and measure how much energy lands in the
guitar, piano and drums stems and how often each is active. This reuses the
separation model instead of adding a separate tagging model, so the estimate
reflects what the separator will actually be able to pull out.

The probability mapping is a hand-set curve, not a trained classifier, and is
labeled as such in `method`. All three instruments stay selectable whatever
the estimate says.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import audio as A
from .errors import SeparationError
from .separate import get_model, run_demucs, _cache_root, INSTRUMENTS

EXCERPT_S = 10.0
METHOD = "htdemucs_6s stem energy on 3x10s excerpts (heuristic mapping, not a trained classifier)"
PRESENCE_VERSION = "2"


def _excerpt_starts(duration: float) -> list[float]:
    if duration <= EXCERPT_S * 3:
        return [0.0]
    return [max(0.0, duration * f - EXCERPT_S / 2) for f in (0.25, 0.5, 0.75)]


def _prob(share_db: float, active: float) -> float:
    # -24 dB -> ~0.1, -18 dB -> 0.5, -12 dB -> ~0.9 ; scaled down if rarely active
    p = 1 / (1 + np.exp(-(share_db + 18) / 2.7))
    return float(p * min(1.0, active / 0.2))


def refine_from_stems(root: Path, mix: np.ndarray, stems: dict, model_label: str, sha: str) -> dict:
    """Presence from a full-length 6-stem separation (more reliable than the
    upload-time excerpt estimate). Saved so analyze_presence returns it next time."""
    hop = int(A.TARGET_SR * 0.02)
    fm = _frames(mix, hop)
    e_mix = float(np.mean(mix.astype(np.float64) ** 2))
    method = f"{model_label} full-length stem energy (heuristic mapping, not a trained classifier)"
    out = {"instruments": {}, "other_sources": {}, "method": method, "refined": True,
           "excerpt_seconds_analyzed": round(mix.shape[1] / A.TARGET_SR, 1), "source_sha256": sha}
    for k, s in stems.items():
        e = float(np.mean(s.astype(np.float64) ** 2))
        fs = _frames(s, hop)
        act = float(np.mean((10 * np.log10(fs + 1e-12) > -50) & (fs > fm * 1e-3)))
        share = 10 * np.log10(max(e, 1e-12) / max(e_mix, 1e-12))
        p = _prob(share, act)
        conf = "high" if abs(p - 0.5) > 0.35 else "medium" if abs(p - 0.5) > 0.2 else "low"
        entry = {"probability": round(p, 3), "confidence": conf, "method": method,
                 "energy_share_db": round(float(share), 1), "active_fraction": round(act, 3)}
        (out["instruments"] if k in INSTRUMENTS else out["other_sources"])[k] = entry
    (root / f"presence_refined_v{PRESENCE_VERSION}.json").write_text(json.dumps(out, indent=2))
    return out


def analyze_presence(path: str | Path, cache_dir: str | Path = "./musifind_cache") -> dict:
    """Upload-time estimate. If a full 6-stem separation already ran for this
    file, returns the refined estimate from it instead (marked refined: true)."""
    t0 = time.time()
    try:
        info = A.probe(path)
        root = _cache_root(cache_dir, info.sha256)
        refined = root / f"presence_refined_v{PRESENCE_VERSION}.json"
        if refined.exists():
            return json.loads(refined.read_text())
        out_json = root / f"presence_v{PRESENCE_VERSION}.json"
        if out_json.exists():
            return json.loads(out_json.read_text())

        model = get_model("htdemucs_6s")
        per = {k: [] for k in model.sources}
        overlap_gp = []
        dur_used = 0.0
        for start in _excerpt_starts(info.duration_s):
            seg_len = None if info.duration_s <= EXCERPT_S * 3 else EXCERPT_S
            x = A.decode(path, start_s=start if seg_len else None, duration_s=seg_len)
            dur_used += x.shape[1] / A.TARGET_SR
            e_mix = float(np.mean(x.astype(np.float64) ** 2))
            if e_mix < 1e-10:
                continue  # silent excerpt carries no evidence
            stems = run_demucs(x, model)
            hop = int(A.TARGET_SR * 0.02)
            fm = _frames(x, hop)
            for k, s in stems.items():
                e = float(np.mean(s.astype(np.float64) ** 2))
                fs = _frames(s, hop)
                act = float(np.mean((10 * np.log10(fs + 1e-12) > -50) & (fs > fm * 1e-3)))
                per[k].append((10 * np.log10(max(e, 1e-12) / e_mix), act))
            g, pn = stems["guitar"].mean(0), stems["piano"].mean(0)
            denom = np.linalg.norm(g) * np.linalg.norm(pn)
            overlap_gp.append(float(abs(g @ pn) / denom) if denom > 0 else 0.0)
        if not any(per.values()):
            raise A.AudioError("silent", "The recording is silent.")

        result = {"instruments": {}, "other_sources": {}, "method": METHOD, "refined": False,
                  "excerpt_seconds_analyzed": round(dur_used, 1),
                  "elapsed_s": None, "source_sha256": info.sha256}
        for k, vals in per.items():
            probs = [_prob(s, a) for s, a in vals]
            p = float(np.mean(probs))
            spread = float(np.std(probs)) if len(probs) > 1 else 0.0
            margin = abs(p - 0.5)
            conf = "high" if margin > 0.35 and spread < 0.15 else "medium" if margin > 0.2 and spread < 0.25 else "low"
            entry = {"probability": round(p, 3), "confidence": conf, "method": METHOD,
                     "energy_share_db": round(float(np.mean([s for s, _ in vals])), 1),
                     "active_fraction": round(float(np.mean([a for _, a in vals])), 3)}
            (result["instruments"] if k in INSTRUMENTS else result["other_sources"])[k] = entry
        # Measured: htdemucs_6s leaks guitar into its piano stem strongly enough
        # to read as "present" (a guitar-only test song scored piano 0.86). So
        # the upload-time guitar/piano estimates are never reported as high
        # confidence; the refined estimate after a BS-RoFormer run is reliable.
        for k in ("guitar", "piano"):
            e = result["instruments"][k]
            if e["confidence"] == "high":
                e["confidence"] = "medium"
        # htdemucs_6s is known to confuse guitar and piano; if both are claimed
        # and their waveforms correlate, do not let either read as certain.
        gi, pi = result["instruments"]["guitar"], result["instruments"]["piano"]
        if gi["probability"] > 0.3 and pi["probability"] > 0.3 and np.mean(overlap_gp) > 0.2:
            for e in (gi, pi):
                e["confidence"] = "low"
                e["note"] = "Guitar and piano estimates overlap; the model may be confusing them."
        result["elapsed_s"] = round(time.time() - t0, 2)
        out_json.write_text(json.dumps(result, indent=2))
        return result
    except SeparationError:
        raise
    except Exception as e:  # noqa: BLE001
        raise SeparationError("analysis_failed", "Could not analyze which instruments are present.", repr(e)) from e


def _frames(x, hop):
    m = x.mean(0)
    n = len(m) // hop
    return np.mean(m[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1)
