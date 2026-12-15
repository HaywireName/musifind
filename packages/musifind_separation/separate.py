"""Instrument-specific source separation.

Default ("standard"): BS-RoFormer SW, one run yields guitar, piano, drums and the
rest, all cached, so switching instrument for the same upload costs nothing.
Backup and quality="fast": Demucs (htdemucs_6s guitar/piano, htdemucs_ft drums).
See QUALITY below and the README for the measurements behind these choices.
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
#   "standard" (default): BS-RoFormer SW for all three. Chunk overlap "auto":
#              1 (chunks side by side) on the CPU, 2 on a GPU. Best measured
#              quality on every test song; one run
#              yields all stems, so switching instrument afterwards is free.
#              On a 4-core CPU about 2.3x real time (a 3 min song takes ~7 min).
#   "high":    the same model always with overlapping chunks (overlap 2), the
#              model's own setting: every sample is computed twice, 0.1-0.4 dB
#              better on the test songs, twice as slow as "standard" on a CPU.
#   "fast":    htdemucs_6s for guitar and piano, htdemucs_ft drums specialist.
#              About 10x faster, but guitar and piano bleed into each other.
# See README "Speed" and "Measurements" for the numbers behind this.
QUALITY = {
    "standard": {"guitar": ("roformer_sw", "guitar"), "piano": ("roformer_sw", "piano"),
                 "drums": ("roformer_sw", "drums")},
    "high": {"guitar": ("roformer_sw@2", "guitar"), "piano": ("roformer_sw@2", "piano"),
             "drums": ("roformer_sw@2", "drums")},
    "fast": {"guitar": ("htdemucs_6s", "guitar"), "piano": ("htdemucs_6s", "piano"),
             "drums": ("htdemucs_ft:0", "drums")},
}

# Early results: once this much of the song is separated, the caller's on_preview
# gets an IsolationResult for that first part, then again every PREVIEW_STEP_S.
PREVIEW_FIRST_S = 30.0
PREVIEW_STEP_S = 60.0

SEP_VERSION = "4"  # bump when separation output would change; invalidates caches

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
    "roformer_sw@2": "BS-RoFormer SW (6 stems, overlapping chunks)",
    "htdemucs_6s": "Demucs htdemucs_6s",
    "htdemucs_ft:0": "Demucs htdemucs_ft drums specialist",
}


def run_backend(backend: str, x: np.ndarray, progress: Callable[[float], None],
                on_partial=None, cancel=None) -> dict[str, np.ndarray]:
    """Run one separation backend on (2, n) audio. Returns {source: (2, n)}.

    on_partial / cancel are honoured by the RoFormer backend only (see roformer.separate).
    """
    from .device import empty_cache
    if backend.startswith("roformer_sw"):
        from . import roformer
        ov = float(backend.partition("@")[2]) if "@" in backend else None
        try:
            return roformer.separate(x, A.TARGET_SR, progress, on_partial=on_partial, cancel=cancel,
                                     overlap=ov)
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


def _misfiled(x, stems, instrument) -> bool:
    """True when the instrument's stem is nearly empty while 'other' is loud: the
    sign that BS-RoFormer SW filed this part under 'other'."""
    e_mix = float(np.mean(x.astype(np.float64) ** 2))
    return _share_db(stems[instrument], e_mix) < -20 and _share_db(stems["other"], e_mix) >= -12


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
    if not _misfiled(x, stems, instrument):
        return None
    e_mix = float(np.mean(x.astype(np.float64) ** 2))
    sw_share = _share_db(stems[instrument], e_mix)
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
    preview_until_s: float | None = None  # set on early (partial-song) results from on_preview
    preview_mix_wav: str | None = None  # the mix cut to the same length, for transcription

    def to_dict(self):
        return asdict(self)


def _compute_info(backend: str) -> dict:
    from . import device as D
    try:
        info = D.describe()
        if backend.startswith("roformer_sw"):
            from . import roformer
            info.update(roformer.describe())  # what audio-separator actually resolved
        if "@" in backend:
            info["overlap"] = float(backend.partition("@")[2])
        return {k: v for k, v in info.items()
                if k in ("device", "precision", "torch_compile", "gpu", "warning", "overlap")}
    except Exception:  # noqa: BLE001 - informational only
        return {}


def _cache_root(cache_dir: str | Path, sha: str) -> Path:
    p = Path(cache_dir) / sha[:16]
    p.mkdir(parents=True, exist_ok=True)
    return p


def isolate(path: str | Path, instrument: str, cache_dir: str | Path = "./musifind_cache",
            quality: str = "standard",
            progress: Callable[[float, str], None] | None = None,
            on_preview: Callable[["IsolationResult"], None] | None = None,
            on_segment: Callable[[dict], None] | None = None,
            priority: Callable[[], float | None] | None = None) -> IsolationResult:
    """Isolate one instrument from a recording and score the isolation.

    progress(fraction, message): fraction is real work done (0..1). Separation
    takes ~90% of the time and its share advances per processed audio chunk.

    on_preview(result): optional. While the RoFormer models run, called with an
    IsolationResult for the part of the song separated so far (first after
    PREVIEW_FIRST_S seconds, then every PREVIEW_STEP_S). Its `preview_until_s` says
    how far it reaches and `preview_mix_wav` holds the matching slice of the mix.
    It is called on the separation thread, so it must return quickly. No preview
    is sent when the main model looks like it misfiled the instrument (the final
    result then uses the backup model) or the song is too short to gain anything.

    on_segment(seg): optional, for the streaming score. Called on the separation
    thread after each chunk with the newly finished range: {start_s, end_s, stem_wav,
    mix_wav, other_stems} (wavs hold exactly that range). Stops (for the rest of the
    run) if the main model looks like it misfiled the instrument; the caller then
    gets the rest from the final stem. priority() is accepted for future
    out-of-order chunk scheduling (unused: on CPU, parallel chunks gave no gain).

    If another call (e.g. prefetch()) is already separating the same file with the
    same model, this call joins it instead of starting a second run.
    Raises SeparationError (or its subclass AudioError) with a user-safe message.
    """
    instrument = (instrument or "").lower()
    if instrument not in INSTRUMENTS:
        raise SeparationError("bad_instrument", f"Instrument must be one of: {', '.join(INSTRUMENTS)}.")
    if quality not in QUALITY:
        raise SeparationError("bad_quality", f"Quality must be one of: {', '.join(QUALITY)}.")
    try:
        return _isolate(path, instrument, cache_dir, quality, progress or (lambda f, m: None), on_preview,
                        on_segment)
    except SeparationError:
        raise
    except MemoryError as e:
        raise SeparationError("out_of_memory", "The server ran out of memory separating this file. Try a shorter recording.", repr(e))
    except Exception as e:  # noqa: BLE001 - convert to a typed, user-safe error
        raise SeparationError("separation_failed", "Instrument separation failed unexpectedly.", repr(e)) from e


# ---- shared runs -------------------------------------------------------------------------
# One separation per (file, model) at a time. A second caller (a job that starts while
# prefetch() is still running for the same upload) subscribes to the running one.

class _Run:
    def __init__(self):
        self.done = threading.Event()
        self.listeners: list = []  # objects with .progress(f) and .partial(n_final, get)
        self.error: BaseException | None = None
        self.last_f = 0.0
        self.last_partial = None  # (n_final, stems) of the most recent partial
        self.lock = threading.Lock()

    def add(self, listener):
        with self.lock:
            self.listeners.append(listener)
            f, lp = self.last_f, self.last_partial
        if f:
            listener.progress(f)
        if lp:
            listener.partial(lp[0], lambda: lp[1])

    def remove(self, listener):
        with self.lock:
            if listener in self.listeners:
                self.listeners.remove(listener)

    def progress(self, f):
        with self.lock:
            self.last_f = f
            ls = list(self.listeners)
        for l in ls:
            l.progress(f)

    def partial(self, n_final, get):
        with self.lock:
            ls = list(self.listeners)
        cache = {}

        def once():
            if "v" not in cache:
                cache["v"] = get()
                with self.lock:
                    self.last_partial = (n_final, cache["v"])
            return cache["v"]
        for l in ls:
            l.partial(n_final, once)


_runs: dict[str, _Run] = {}
_runs_lock = threading.Lock()


def _load_stems(d: Path) -> dict[str, np.ndarray]:
    import soundfile as sf
    return {f.stem: sf.read(str(f), dtype="float32", always_2d=True)[0].T for f in d.glob("*.wav")}


def _separate_shared(backend: str, x: np.ndarray, stems_dir: Path, listener, cancel=None):
    """Separate x with backend into stems_dir (cached), sharing a run already in flight.
    Returns (stems, separation_seconds or None when this call did not run the model)."""
    while True:
        if (stems_dir / "complete").exists():
            return _load_stems(stems_dir), None
        key = str(stems_dir)
        with _runs_lock:
            run = _runs.get(key)
            owner = run is None
            if owner:
                run = _runs[key] = _Run()
        run.add(listener)
        try:
            if not owner:
                run.done.wait()
                if run.error is None:
                    continue  # the owner wrote the cache: load it
                from .roformer import Cancelled
                if isinstance(run.error, Cancelled):
                    continue  # a cancelled prefetch: start our own run
                raise run.error
            t_sep = time.time()
            try:
                stems = run_backend(backend, x, run.progress, on_partial=run.partial, cancel=cancel)
                stems_dir.mkdir(exist_ok=True)
                for src, s_ in stems.items():
                    A.write_wav(stems_dir / f"{src}.wav", s_)
                (stems_dir / "complete").touch()
                return stems, round(time.time() - t_sep, 2)
            except BaseException as e:
                run.error = e
                raise
            finally:
                with _runs_lock:
                    _runs.pop(key, None)
                run.done.set()
        finally:
            run.remove(listener)


class _Listener:
    def __init__(self, progress, partial=None):
        self.progress = progress
        self.partial = partial or (lambda n, get: None)


def prefetch(path: str | Path, cache_dir: str | Path = "./musifind_cache", quality: str = "standard",
             cancel: Callable[[], bool] | None = None) -> bool:
    """Separate a recording ahead of time (e.g. right after upload, while the user picks
    an instrument). BS-RoFormer SW yields every stem in one run, so the isolate() call
    that follows for any instrument finds the work done, or joins it while it runs.
    cancel() is polled between chunks. Returns True when the stems are cached."""
    backend = QUALITY[quality]["guitar"][0]
    if not backend.startswith("roformer_sw"):
        return False
    info = A.probe(path)
    root = _cache_root(cache_dir, info.sha256)
    stems_dir = root / _tag(backend)
    if (stems_dir / "complete").exists():
        return True
    x = A.decode(path)
    if A.level_stats(x)["silent"]:
        return False
    from .roformer import Cancelled
    try:
        _separate_shared(backend, x, stems_dir, _Listener(lambda f: None), cancel=cancel)
    except Cancelled:
        return False
    return True


def _tag(backend: str) -> str:
    return f"{backend.replace(':', '-').replace('@', '-ov')}_v{SEP_VERSION}"


def _assess_and_save(instrument, quality, backend, x, stems, stem_name, stem_path, out_prefix: Path,
                     model_label, extra_warnings, info, t0, sep_s, full_stems=None, root=None):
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
    if full_stems is not None and set(INSTRUMENTS) <= set(full_stems) and not extra_warnings:
        from .presence import refine_from_stems  # full multi-stem run: refine presence
        presence = refine_from_stems(root, mix, {k: v[:, :n] for k, v in full_stems.items()},
                                     MODEL_LABELS[backend], info.sha256)
    residual_path = Path(f"{out_prefix}_residual.wav")
    A.write_wav(residual_path, residual)
    dom_path = Path(f"{out_prefix}_dominance.json")
    dom_path.write_text(json.dumps(q.pop("dominance")))
    return IsolationResult(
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


def _make_preview(instrument, quality, backend, stem_name, x, root, tag, info, t0, n_final, stems):
    """IsolationResult for the first n_final samples, or None when it would mislead."""
    if instrument in ("guitar", "piano") and _misfiled(x[:, :n_final], stems, instrument):
        return None  # the final result will come from the backup model instead
    d = root / f"preview_{tag}" / f"{instrument}_{n_final}"
    d.mkdir(parents=True, exist_ok=True)
    for k, v in stems.items():
        A.write_wav(d / f"{k}.wav", v)
    A.write_wav(d / "mix.wav", x[:, :n_final])
    r = _assess_and_save(instrument, quality, backend, x[:, :n_final], stems, stem_name, d / f"{stem_name}.wav",
                         d / "result", MODEL_LABELS[backend], [], info, t0, None)
    if r.status == "not_detected":
        return None  # too little of the song to say the instrument is absent
    r.preview_until_s = round(n_final / A.TARGET_SR, 2)
    r.preview_mix_wav = str(d / "mix.wav")
    return r


def _isolate(path, instrument, cache_dir, quality, p, on_preview=None, on_segment=None) -> IsolationResult:
    t0 = time.time()
    p(0.0, "Reading audio")
    info = A.probe(path)
    root = _cache_root(cache_dir, info.sha256)
    backend, stem_name = QUALITY[quality][instrument]
    tag = _tag(backend)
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
    n_total = x.shape[1]
    nxt = {"at": int(PREVIEW_FIRST_S * A.TARGET_SR)}

    seg = {"from": 0, "off": False}

    def segment(n_final, get):
        """Report the newly finished range [from, n_final) to on_segment (streaming score).
        Stops for good when the main model looks like it misfiled the instrument, because
        the final stem will then come from a backup model."""
        if on_segment is None or seg["off"] or n_final <= seg["from"]:
            return
        stems = get()
        if instrument in ("guitar", "piano") and _misfiled(x[:, :n_final], stems, instrument):
            seg["off"] = True
            return
        a, b = seg["from"], n_final
        d = root / f"stream_{tag}" / f"{a}_{b}"
        d.mkdir(parents=True, exist_ok=True)
        for k, v in stems.items():
            A.write_wav(d / f"{k}.wav", v[:, a:b])
        A.write_wav(d / "mix.wav", x[:, a:b])
        seg["from"] = b
        on_segment({
            "start_s": round(a / A.TARGET_SR, 4), "end_s": round(b / A.TARGET_SR, 4),
            "stem_wav": str(d / f"{stem_name}.wav"), "mix_wav": str(d / "mix.wav"),
            "other_stems": {k: str(d / f"{k}.wav") for k in stems if k != stem_name},
        })

    def partial(n_final, get):
        try:
            segment(n_final, get)
        except Exception:  # noqa: BLE001 - streaming must never break the real run
            import logging
            logging.getLogger("musifind_separation").exception("segment report failed")
        # Skip when the rest of the song is only a few seconds away.
        if on_preview is None or n_final < nxt["at"] or n_total - n_final < 10 * A.TARGET_SR:
            return
        nxt["at"] = n_final + int(PREVIEW_STEP_S * A.TARGET_SR)
        try:
            r = _make_preview(instrument, quality, backend, stem_name, x, root, tag, info, t0, n_final, get())
            if r is not None:
                on_preview(r)
        except Exception:  # noqa: BLE001 - a preview must never break the real run
            import logging
            logging.getLogger("musifind_separation").exception("preview failed")

    if not (stems_dir / "complete").exists():
        p(0.04, "Loading separation model")
    stems, sep_s = _separate_shared(
        backend, x, stems_dir,
        _Listener(lambda f: p(0.05 + 0.85 * f, f"Separating {instrument}"), partial))
    if sep_s is None:
        p(0.9, "Reused earlier separation")

    stem_path = stems_dir / f"{stem_name}.wav"
    model_label = MODEL_LABELS[backend]
    extra_warnings = []
    full_stems = stems
    if backend.startswith("roformer_sw") and instrument in ("guitar", "piano"):
        fb = _second_opinion(x, stems, instrument, root, p)
        if fb is not None:
            fb_stems, fb_dir, fb_label = fb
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

    p(0.9, "Checking isolation quality")
    res = _assess_and_save(instrument, quality, backend, x, stems, stem_name, stem_path,
                           root / f"{instrument}_{tag}", model_label, extra_warnings, info, t0, sep_s,
                           full_stems=full_stems, root=root)
    p(0.97, "Saving results")
    tmp = result_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(res.to_dict(), indent=2))
    tmp.replace(result_json)
    p(1.0, "Isolation complete")
    return res
