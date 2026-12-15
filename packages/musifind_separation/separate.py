"""Instrument-specific source separation with Demucs.

Model choice per instrument (see README for the reasoning and measurements):
  guitar -> htdemucs_6s, 'guitar' stem   (only Demucs model with a guitar stem)
  piano  -> htdemucs_6s, 'piano' stem    (only Demucs model with a piano stem)
  drums  -> htdemucs_ft drums specialist (the fine-tuned model trained for drums only)

Running htdemucs_6s yields all six stems in one pass, so all of them are
cached: switching between guitar and piano for the same upload costs nothing.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio as A
from .errors import SeparationError
from . import quality as Q

INSTRUMENTS = ("guitar", "piano", "drums")

# Routing per quality level and instrument: (backend, stem).
#   "standard" (default): BS-RoFormer SW for all three. Best measured quality
#              on every test song, including drums; one run yields all stems,
#              so switching instrument afterwards is free. Runs at roughly 4x
#              real time on a 4-core CPU (a 3 min song takes ~12 min).
#   "fast":    htdemucs_6s for guitar and piano, htdemucs_ft drums specialist.
#              About 10x faster, but guitar and piano bleed into each other.
# See README "Measurements" for the numbers behind this.
QUALITY = {
    "standard": {"guitar": ("roformer_sw", "guitar"), "piano": ("roformer_sw", "piano"),
                 "drums": ("roformer_sw", "drums")},
    "fast": {"guitar": ("htdemucs_6s", "guitar"), "piano": ("htdemucs_6s", "piano"),
             "drums": ("htdemucs_ft:0", "drums")},
}
QUALITY["high"] = QUALITY["standard"]  # accepted alias, kept for the web app's retry option

SEP_VERSION = "3"  # bump when separation output would change; invalidates caches

_models: dict = {}
_model_lock = threading.Lock()


def _device():
    """Device for Demucs. DirectML cannot run its complex-valued STFT, so it uses the CPU there."""
    from .device import device
    d = device()
    return "cpu" if d == "directml" else d


def get_model(name: str, sub: int | None = None):
    """Load (once per process) a Demucs model, or a single specialist of a bag."""
    key = (name, sub)
    with _model_lock:
        if key not in _models:
            import demucs.hf
            from demucs.pretrained import get_model as dm_get
            from demucs.apply import BagOfModels

            # demucs 4.1 tries the HuggingFace hub first, whose Xet download
            # can stall with no timeout behind a proxy. Load the same weights
            # from Meta's original host (dl.fbaipublicfiles.com) instead.
            def _no_hf(*a, **k):
                raise RuntimeError("HuggingFace loading disabled by musifind_separation")
            orig = demucs.hf.get_hf_model
            demucs.hf.get_hf_model = _no_hf
            try:
                m = dm_get(name)
            finally:
                demucs.hf.get_hf_model = orig
            if sub is not None:
                m = BagOfModels([m.models[sub]])
            m.eval()
            _models[key] = m
        return _models[key]


_tls = threading.local()


class _TqdmShim:
    """Stands in for the `tqdm` module inside demucs.apply so chunk-level
    progress reaches our callback (thread-local, so concurrent jobs are safe)."""

    @staticmethod
    def tqdm(iterable, **kw):
        items = list(iterable)
        cb = getattr(_tls, "cb", None)
        for i, it in enumerate(items):
            yield it
            if cb:
                cb(len(items), i + 1)


def _install_shim():
    import demucs.apply as da
    if not isinstance(da.tqdm, _TqdmShim):
        da.tqdm = _TqdmShim()


def run_demucs(x: np.ndarray, model, shifts: int = 1, overlap: float = 0.25,
               progress: Callable[[float], None] | None = None) -> dict[str, np.ndarray]:
    """Separate a (2, n) float array. Returns {source: (2, n) array}.

    progress(fraction) is called after every processed chunk, with the real
    fraction of chunks done across all shifts and sub-models.
    """
    import torch
    from demucs.apply import apply_model

    _install_shim()
    n_loops = max(1, len(getattr(model, "models", [model]))) * shifts
    state = {"loop": 0}

    def cb(total, done):
        if progress:
            progress(min(1.0, (state["loop"] + done / total) / n_loops))
        if done == total:
            state["loop"] += 1

    _tls.cb = cb
    wav = torch.from_numpy(x)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    dev = _device()
    with torch.no_grad():
        try:
            try:
                out = apply_model(model, wav[None], device=dev, shifts=shifts, split=True,
                                  overlap=overlap, progress=True, num_workers=0)[0]
            except (RuntimeError, NotImplementedError):
                if dev != "mps":
                    raise
                # Some Demucs ops are missing on older MPS builds: redo this run on the CPU.
                state["loop"] = 0
                out = apply_model(model, wav[None], device="cpu", shifts=shifts, split=True,
                                  overlap=overlap, progress=True, num_workers=0)[0]
        finally:
            _tls.cb = None
    out = out.cpu()
    out = out * std + mean
    return {src: out[i].numpy().astype(np.float32) for i, src in enumerate(model.sources)}


MODEL_LABELS = {
    "roformer_sw": "BS-RoFormer SW (6 stems, via audio-separator)",
    "htdemucs_6s": "Demucs htdemucs_6s",
    "htdemucs_ft:0": "Demucs htdemucs_ft drums specialist",
}


def run_backend(backend: str, x: np.ndarray, progress: Callable[[float], None]) -> dict[str, np.ndarray]:
    """Run one separation backend on (2, n) audio. Returns {source: (2, n)}."""
    from .device import empty_cache
    if backend == "roformer_sw":
        from . import roformer
        try:
            return roformer.separate(x, A.TARGET_SR, progress)
        finally:
            empty_cache()
    name, _, sub = backend.partition(":")
    model = get_model(name, int(sub) if sub else None)
    stems = run_demucs(x, model, progress=progress)
    if sub:  # single-source specialist: only its own stem is meaningful
        own = model.sources[[i for i, w in enumerate(get_model(name).weights[int(sub)]) if w][0]]
        stems = {own: stems[own]}
    return stems


def _share_db(s: np.ndarray, e_mix: float) -> float:
    return float(10 * np.log10(max(float(np.mean(s.astype(np.float64) ** 2)), 1e-12) / max(e_mix, 1e-12)))


def _second_opinion(x, stems, instrument, root, p):
    """BS-RoFormer SW sometimes files a guitar (e.g. a clean electric) under
    'other'. When its own stem is nearly empty while 'other' is loud, ask a
    backup model. Returns (stems, dir, label) or None.

    guitar: the dedicated guitar model (guitar_roformer) runs on SW's 'other' stem
            and its guitar is used when it is substantial. It only ever sees what SW
            already put in 'other', so it cannot pull piano back in, and it returns
            near silence for organ, strings or pads. If it cannot load, htdemucs_6s
            is used as before.
    piano:  htdemucs_6s, used only if its stem is substantial AND it is the same
            sound that SW put in 'other' (correlated), so an absent instrument is not
            resurrected from 6s's guitar/piano cross-talk."""
    e_mix = float(np.mean(x.astype(np.float64) ** 2))
    sw_share = _share_db(stems[instrument], e_mix)
    other_share = _share_db(stems["other"], e_mix)
    if sw_share >= -20 or other_share < -12:
        return None
    if instrument == "guitar":
        fb = _guitar_backup(stems, root, p, e_mix, sw_share)
        if fb is not None:
            return fb
    d = root / f"htdemucs_6s_v{SEP_VERSION}"
    if (d / "complete").exists():
        s6 = _read_stems(d)
    else:
        p(0.88, "Double-checking with backup model")
        s6 = run_backend("htdemucs_6s", x, lambda f: None)
        d.mkdir(exist_ok=True)
        for k, v in s6.items():
            A.write_wav(d / f"{k}.wav", v)
        (d / "complete").touch()
    cand = s6[instrument]
    cand_share = _share_db(cand, e_mix)
    a, b = cand.mean(0), stems["other"][:, : cand.shape[1]].mean(0)
    cos = float(abs(a @ b[: len(a)]) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    if cand_share >= -20 and cand_share - sw_share >= 10 and cos >= 0.4:
        return s6, d, MODEL_LABELS["htdemucs_6s"]
    return None


def _read_stems(d: Path) -> dict:
    import soundfile as sf
    return {f.stem: sf.read(str(f), dtype="float32", always_2d=True)[0].T for f in d.glob("*.wav")}


def _guitar_backup(stems, root, p, e_mix, sw_share):
    """Split SW's 'other' stem with the dedicated guitar model. The result keeps all
    SW stems, with the recovered guitar moved from 'other' into 'guitar'."""
    from . import guitar_roformer
    d = root / f"guitar_backup_v{SEP_VERSION}"
    if (d / "complete").exists():
        out = _read_stems(d)
    else:
        try:
            p(0.86, "Recovering guitar with dedicated guitar model")
            g = guitar_roformer.separate(stems["other"], lambda f: p(0.86 + 0.03 * f, "Recovering guitar"))
        except Exception:  # noqa: BLE001 - weights unavailable etc.: fall back to htdemucs_6s
            return None
        out = dict(stems)
        n = min(g.shape[1], stems["other"].shape[1])
        out["guitar"] = stems["guitar"][:, :n] + g[:, :n]
        out["other"] = stems["other"][:, :n] - g[:, :n]
        d.mkdir(exist_ok=True)
        for k, v in out.items():
            A.write_wav(d / f"{k}.wav", v)
        (d / "complete").touch()
    # Accept only a guitar that is clearly there: loud in the mix AND most of what SW put
    # in "other". Measured: misfiled clean electric (rock test song) -2.7 dB of the mix,
    # -0.1 dB of "other"; no-guitar songs where the same part was played on strings,
    # organ or a synth pad: at most -14.3 dB of the mix and -10.5 dB of "other".
    recovered = out["guitar"] - stems["guitar"][:, : out["guitar"].shape[1]]
    rec_share = _share_db(recovered, e_mix)
    rec_vs_other = rec_share - _share_db(stems["other"], e_mix)
    if rec_share >= -12 and rec_vs_other >= -6:
        return out, d, guitar_roformer.LABEL
    return None


@dataclass
class IsolationResult:
    instrument: str
    status: str  # "ok" | "low_confidence" | "not_detected"
    stem_wav: str  # the isolated instrument, 44.1 kHz stereo float WAV
    residual_wav: str  # mix minus stem (everything else), same format
    other_stems: dict  # {source: wav path} other stems from the same model run
    model: str
    quality: str
    sample_rate: int
    duration_s: float
    confidence: float  # 0..1 heuristic, NOT a calibrated probability
    reliable: bool
    warnings: list
    metrics: dict
    dominance_json: str  # per-frame stem-vs-rest curve, for transcription gating
    source_sha256: str
    elapsed_s: float
    presence_refined: dict | None = None  # presence from this full separation, when multi-stem
    cached: bool = False
    compute: dict | None = None  # {"device": "cuda", "precision": "autocast", "gpu": ...} used for this run
    separation_s: float | None = None  # model time only (excludes decode and quality checks)

    def to_dict(self):
        return asdict(self)


def _compute_info(backend: str) -> dict:
    from . import device as D
    try:
        info = D.describe()
        if backend == "roformer_sw":
            from . import roformer
            info.update(roformer.describe())  # what audio-separator actually resolved
        return {k: v for k, v in info.items() if k in ("device", "precision", "torch_compile", "gpu", "warning")}
    except Exception:  # noqa: BLE001 - informational only
        return {}


def _cache_root(cache_dir: str | Path, sha: str) -> Path:
    p = Path(cache_dir) / sha[:16]
    p.mkdir(parents=True, exist_ok=True)
    return p


def isolate(path: str | Path, instrument: str, cache_dir: str | Path = "./musifind_cache",
            quality: str = "standard",
            progress: Callable[[float, str], None] | None = None) -> IsolationResult:
    """Isolate one instrument from a recording and score the isolation.

    progress(fraction, message): fraction is real work done (0..1). Separation
    takes ~90% of the time and its share advances per processed audio chunk.
    Raises SeparationError (or its subclass AudioError) with a user-safe message.
    """
    instrument = (instrument or "").lower()
    if instrument not in INSTRUMENTS:
        raise SeparationError("bad_instrument", f"Instrument must be one of: {', '.join(INSTRUMENTS)}.")
    if quality not in QUALITY:
        raise SeparationError("bad_quality", f"Quality must be one of: {', '.join(QUALITY)}.")
    try:
        return _isolate(path, instrument, cache_dir, quality, progress or (lambda f, m: None))
    except SeparationError:
        raise
    except MemoryError as e:
        raise SeparationError("out_of_memory", "The server ran out of memory separating this file. Try a shorter recording.", repr(e))
    except Exception as e:  # noqa: BLE001 - convert to a typed, user-safe error
        raise SeparationError("separation_failed", "Instrument separation failed unexpectedly.", repr(e)) from e


def _isolate(path, instrument, cache_dir, quality, p) -> IsolationResult:
    t0 = time.time()
    p(0.0, "Reading audio")
    info = A.probe(path)
    root = _cache_root(cache_dir, info.sha256)
    backend, stem_name = QUALITY[quality][instrument]
    tag = f"{backend.replace(':', '-')}_v{SEP_VERSION}"
    result_json = root / f"{instrument}_{tag}.json"
    if result_json.exists():
        r = IsolationResult(**json.loads(result_json.read_text()))
        r.cached = True
        p(1.0, "Reused earlier separation")
        return r

    x = A.decode(path)
    if A.level_stats(x)["silent"]:
        raise A.AudioError("silent", "The recording is silent.")
    p(0.03, "Audio decoded")

    stems_dir = root / tag
    stems = None
    sep_s = None
    if (stems_dir / "complete").exists():
        import soundfile as sf
        stems = {f.stem: sf.read(str(f), dtype="float32", always_2d=True)[0].T
                 for f in stems_dir.glob("*.wav")}
        p(0.9, "Reused earlier separation")
    else:
        p(0.04, "Loading separation model")
        t_sep = time.time()
        stems = run_backend(backend, x, lambda f: p(0.05 + 0.85 * f, f"Separating {instrument}"))
        sep_s = round(time.time() - t_sep, 2)
        stems_dir.mkdir(exist_ok=True)
        for src, s_ in stems.items():
            A.write_wav(stems_dir / f"{src}.wav", s_)
        (stems_dir / "complete").touch()

    stem_path = stems_dir / f"{stem_name}.wav"
    model_label = MODEL_LABELS[backend]
    extra_warnings = []
    if backend == "roformer_sw" and instrument in ("guitar", "piano"):
        fb = _second_opinion(x, stems, instrument, root, p)
        if fb is not None:
            fb_stems, fb_dir, fb_label = fb
            full_stems = stems
            stems, stem_path = fb_stems, fb_dir / f"{stem_name}.wav"
            model_label = fb_label + " (backup: main model did not recognize the " + instrument + ")"
            if fb_label == MODEL_LABELS["htdemucs_6s"]:
                extra_warnings.append(
                    f"The main model put this part in its 'other' stem instead of {instrument}, so the backup "
                    f"model's {instrument} stem is used. The backup is less precise and may include some "
                    f"{'piano' if instrument == 'guitar' else 'guitar'}.")
            else:
                extra_warnings.append(
                    "The main model put this guitar in its 'other' stem, so a dedicated guitar model "
                    "recovered it from there. It may include other sounds that were in that stem.")
        else:
            full_stems = stems
    else:
        full_stems = stems

    p(0.9, "Checking isolation quality")
    stem = stems[stem_name]
    n = min(stem.shape[1], x.shape[1])
    stem, mix = stem[:, :n], x[:, :n]
    residual = mix - stem
    others = {k: v[:, :n] for k, v in stems.items() if k != stem_name}
    q = Q.assess(instrument, mix, stem, residual, others, A.TARGET_SR)
    if extra_warnings:
        q["warnings"] = extra_warnings + q["warnings"]
        q["confidence"] = round(min(q["confidence"], 0.6), 3)
        if q["status"] == "ok":
            q["status"] = "low_confidence"
            q["reliable"] = False
    presence = None
    if set(INSTRUMENTS) <= set(full_stems) and not extra_warnings:  # full multi-stem run: refine presence
        from .presence import refine_from_stems
        presence = refine_from_stems(root, mix, {k: v[:, :n] for k, v in full_stems.items()},
                                     MODEL_LABELS[backend], info.sha256)

    p(0.97, "Saving results")
    residual_path = root / f"{instrument}_{tag}_residual.wav"
    A.write_wav(residual_path, residual)
    dom_path = root / f"{instrument}_{tag}_dominance.json"
    dom_path.write_text(json.dumps(q.pop("dominance")))
    res = IsolationResult(
        instrument=instrument, status=q["status"], stem_wav=str(stem_path),
        residual_wav=str(residual_path),
        other_stems={k: str(stem_path.parent / f"{k}.wav") for k in others},
        model=model_label,
        quality=quality, sample_rate=A.TARGET_SR, duration_s=round(n / A.TARGET_SR, 3),
        confidence=q["confidence"], reliable=q["reliable"], warnings=q["warnings"],
        metrics=q["metrics"], dominance_json=str(dom_path), source_sha256=info.sha256,
        elapsed_s=round(time.time() - t0, 2), presence_refined=presence,
        compute=_compute_info(backend) if sep_s is not None else None, separation_s=sep_s,
    )
    tmp = result_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(res.to_dict(), indent=2))
    tmp.replace(result_json)
    p(1.0, "Isolation complete")
    return res
