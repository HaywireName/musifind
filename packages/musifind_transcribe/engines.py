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
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):   # the library prints its setup
        tr = PianoTranscription("Regress_onset_offset_frame_velocity_CRNN", device=device,
                                checkpoint_path=ckpt, segment_samples=10 * sample_rate, batch_size=8,
                                onset_threshold=HR_GUITAR["onset_threshold"][mode])
    if device == "cpu" and _guitar_engine() == "onnx":
        try:
            tr.model = _OrtGuitarModel(_guitar_onnx_session(ckpt, tr.model))
        except Exception as ex:  # noqa: BLE001 - torch on CPU still works, only slower
            log.warning("guitar model: ONNX Runtime unavailable, using PyTorch (%s)", ex)
    return tr


# The guitar CRNN through ONNX Runtime instead of PyTorch. Same weights and the library's own
# enframe/deframe/post-processing, so notes are unchanged (outputs equal to ~1e-5). Measured on a
# 4-core CPU: 2.2x faster than PyTorch. It is also the only way to put this model on an AMD GPU on
# Windows: with onnxruntime-directml installed, ORT lists "DmlExecutionProvider" and it is used.
# MUSIFIND_GUITAR_ENGINE=torch switches back to PyTorch. On CUDA the PyTorch GPU path is kept.
GUITAR_OUTPUTS = ("reg_onset_output", "reg_offset_output", "frame_output", "velocity_output")


def _guitar_engine():
    return os.environ.get("MUSIFIND_GUITAR_ENGINE", "onnx").strip().lower()


def ort_providers():
    """DirectML (AMD/Intel GPUs on Windows) or CUDA when this onnxruntime build has them, else CPU."""
    import onnxruntime as ort
    avail = ort.get_available_providers()
    want = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider") if p in avail]
    if os.environ.get("MUSIFIND_ORT_CPU_ONLY") == "1":
        want = []
    return want + ["CPUExecutionProvider"]


def _guitar_onnx_session(ckpt, torch_model):
    import onnxruntime as ort
    onnx_path = os.path.splitext(ckpt)[0] + ".onnx"
    stamp = f"{os.path.getsize(ckpt)}-{int(os.path.getmtime(ckpt))}"
    stamp_path = onnx_path + ".src"
    fresh = (os.path.exists(onnx_path) and os.path.exists(stamp_path)
             and open(stamp_path).read().strip() == stamp)
    if not fresh:
        _export_guitar_onnx(torch_model, onnx_path)
    providers = ort_providers()
    so = ort.SessionOptions()
    if "DmlExecutionProvider" in providers:   # settings DirectML requires
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(onnx_path, so, providers=providers)
    if not fresh:
        _check_guitar_onnx(sess, torch_model)
        with open(stamp_path, "w") as f:   # only a checked export is reused
            f.write(stamp)
    log.info("guitar model on ONNX Runtime, providers %s", sess.get_providers())
    return sess


def _export_guitar_onnx(torch_model, onnx_path):
    import torch

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            d = self.m(x)
            return tuple(d[k] for k in GUITAR_OUTPUTS)

    # eval() on the wrapper too: export restores the wrapper's mode recursively afterwards,
    # and a wrapper left in training mode would switch the shared torch model to training
    wrap = _Wrap(torch_model).eval()
    x = torch.zeros(1, 160000)
    tmp = onnx_path + ".tmp"
    with torch.no_grad():
        torch.onnx.export(wrap, x, tmp, input_names=["audio"], output_names=list(GUITAR_OUTPUTS),
                          dynamic_axes={"audio": {0: "batch", 1: "samples"}}, opset_version=17, dynamo=False)
    os.replace(tmp, onnx_path)


def _check_guitar_onnx(sess, torch_model):
    """After an export, compare ORT with PyTorch on 10 s of plucked guitar-like tones; refuse a
    bad export. (White noise is a poor test: the offset head is unstable on it in both engines.)"""
    import torch
    t = np.arange(160000) / 16000
    x = np.zeros(160000)
    for i, midi in enumerate([40, 45, 50, 55, 59, 64, 52, 57, 62, 67, 71, 76, 48, 60, 69, 74, 43, 55, 64, 72]):
        s0 = i * 8000
        tt = t[: 160000 - s0]
        f0 = 440 * 2 ** ((midi - 69) / 12)
        x[s0:] += sum(np.sin(2 * np.pi * f0 * h * tt) / h for h in (1, 2, 3)) * np.exp(-3 * tt) * 0.1
    x = x[None, :].astype(np.float32)
    with torch.no_grad():
        ref = torch_model(torch.from_numpy(x))
    out = sess.run(None, {"audio": x})
    for k, o in zip(GUITAR_OUTPUTS, out):
        err = float(np.abs(o - ref[k].numpy()).max())
        if err > 0.05:
            raise RuntimeError(f"ONNX export of the guitar model differs from PyTorch ({k} max error {err:.3g})")


class _OrtGuitarModel:
    """Duck-types the torch model for piano_transcription_inference.pytorch_utils.forward()."""

    def __init__(self, sess):
        import torch
        self.sess = sess
        self._p = torch.nn.Parameter(torch.zeros(1), requires_grad=False)   # gives forward() a device

    def parameters(self):
        return iter([self._p])

    def eval(self):
        return self

    def __call__(self, x):
        import torch
        out = self.sess.run(None, {"audio": np.ascontiguousarray(x.numpy(), dtype=np.float32)})
        return {k: torch.from_numpy(o) for k, o in zip(GUITAR_OUTPUTS, out)}


def _hr_transcribe(tr, audio):
    """PianoTranscription.transcribe(audio, None) without its progress prints, so no
    process-wide stdout redirect is needed and several calls can run at once. Same enframe
    (10 s segments, 50% overlap), batched forward, deframe and post-processing as the library."""
    import torch
    from piano_transcription_inference.utilities import RegressionPostProcessor
    x = audio[None, :]
    audio_len = x.shape[1]
    pad_len = int(np.ceil(audio_len / tr.segment_samples)) * tr.segment_samples - audio_len
    x = np.concatenate((x, np.zeros((1, pad_len))), axis=1)
    segments = tr.enframe(x, tr.segment_samples)
    dev = next(tr.model.parameters()).device
    tr.model.eval()   # as the library's forward() does: BatchNorm running stats, no dropout
    outs = {}
    with torch.inference_mode():
        for i in range(0, len(segments), tr.batch_size):
            batch = torch.Tensor(segments[i:i + tr.batch_size]).to(dev)
            for k, v in tr.model(batch).items():
                outs.setdefault(k, []).append(v.detach().cpu().numpy())
    output_dict = {k: tr.deframe(np.concatenate(v, axis=0))[0:audio_len] for k, v in outs.items()}
    pp = RegressionPostProcessor(tr.frames_per_second, classes_num=tr.classes_num,
                                 onset_threshold=tr.onset_threshold, offset_threshold=tr.offset_threshod,
                                 frame_threshold=tr.frame_threshold,
                                 pedal_offset_threshold=tr.pedal_offset_threshold)
    notes, _pedal = pp.output_dict_to_midi_events(output_dict)
    return {"output_dict": output_dict, "est_note_events": notes}


def hr_guitar_notes(stem_wav: str, mode: str = "standard", device: str | None = None):
    import librosa
    from piano_transcription_inference import sample_rate
    device = device or default_device()
    tr = _hr_guitar_model(mode, device)
    audio, _ = librosa.load(stem_wav, sr=sample_rate, mono=True)
    out = _hr_transcribe(tr, audio)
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
    _transkun_speedups(model)
    return model


def _tk_mha_forward(self, query, key=None, value=None):
    """MultiHeadAttentionKernel.forward (kernel=None) with q/k/v folded to 4-D, so
    scaled_dot_product_attention can use its fused (flash) kernels instead of the math
    fallback it takes for 5-D inputs. Same maths; ~1.5x faster forward on CPU."""
    import torch.nn.functional as F
    if key is None:
        key = query
    if value is None:
        value = key
    h, d = self.num_heads, self.head_dim
    q = (query @ self.q_proj_weight).unflatten(-1, (h, d)).transpose(-2, -3)
    k = (key @ self.k_proj_weight).unflatten(-1, (h, d)).transpose(-2, -3)
    v = (value @ self.v_proj_weight).unflatten(-1, (h, d)).transpose(-2, -3)
    lead = q.shape[:-3]
    out = F.scaled_dot_product_attention(q.reshape(-1, *q.shape[-3:]), k.reshape(-1, *k.shape[-3:]),
                                         v.reshape(-1, *v.shape[-3:]))
    out = out.reshape(*lead, *out.shape[-3:])
    return self.out_proj(out.transpose(-2, -3).flatten(-2, -1))


def _transkun_speedups(model):
    """Inference-only tweaks that keep Transkun's maths (notes identical up to float rounding)."""
    import types
    try:
        from transkun.LayersTransformer import MultiHeadAttentionKernel
    except Exception:
        return
    # gradient checkpointing is a training feature; at inference it only adds overhead
    if hasattr(model, "backbone") and hasattr(model.backbone, "useGradientCheckpoint"):
        model.backbone.useGradientCheckpoint = False
    for mod in model.modules():
        if isinstance(mod, MultiHeadAttentionKernel) and getattr(mod, "kernel", "x") is None:
            mod.forward = types.MethodType(_tk_mha_forward, mod)


def transkun_available():
    try:
        import transkun  # noqa: F401
        import moduleconf  # noqa: F401
        return True
    except Exception:
        return False


# ---- Transkun, batched -------------------------------------------------------------------
# Transkun.transcribe() runs one 16 s segment (8 s hop) at a time: transformer forward, then the
# semi-CRF Viterbi, then a backtrack whose start positions depend on the previous segment.
# Only the backtrack is sequential: the forward pass and the Viterbi DP do not depend on the
# start positions. So we run the forward + DP for TRANSKUN_GROUP segments at once and replay
# Transkun's own transcribe()/transcribeFrames() code over the precomputed results (through a
# proxy object), which keeps the note output the same as the stock path.
TRANSKUN_GROUP = int(os.environ.get("MUSIFIND_TRANSKUN_GROUP", "4"))

_tk_jit = {}


def _tk_crf_fns():
    """TorchScript copies of Transkun's viterbiBackward, split into the DP and the backtrack."""
    if _tk_jit:
        return _tk_jit["dp"], _tk_jit["bt"]
    import torch
    from typing import List, Tuple

    @torch.jit.script
    def dp(score: torch.Tensor, noiseScore: torch.Tensor):
        # score: [T(end), T(begin), nBatch], same as CRF.viterbiBackward
        T = score.shape[0]
        nBatch = score.shape[2]
        q = torch.zeros(T, nBatch, device=score.device)
        ptr = []
        scoreT = score.transpose(0, 1).contiguous()
        q[T - 1] = score[T - 1, T - 1, :] * (score[T - 1, T - 1, :] > 0)
        for i in range(1, T):
            subScore = scoreT[T - i - 1, T - i:, :]
            tmp = torch.cat([q[T - i:T - i + 1, :] + noiseScore[T - i - 1, :],
                             q[T - i:, :] + subScore], dim=0)
            curV, selection = tmp.max(dim=0)
            ptr.append(selection - 1)
            singletonMask = score[T - i - 1, T - i - 1, :] > 0
            q[T - i - 1] = curV + score[T - i - 1, T - i - 1, :] * singletonMask
        ptrT = torch.stack(ptr, dim=0).cpu()
        diag = (torch.diagonal(score, dim1=0, dim2=1) > 0).cpu()
        return ptrT, diag

    @torch.jit.script
    def bt(ptr: torch.Tensor, diagIncl: torch.Tensor, col0: int, nCol: int,
           forcedStartPos: List[int]) -> List[List[Tuple[int, int]]]:
        T = diagIncl.shape[1]
        result: List[List[Tuple[int, int]]] = []
        for c in range(nCol):
            idx = col0 + c
            j = forcedStartPos[c]
            cur: List[Tuple[int, int]] = []
            curDiag = diagIncl[idx]
            while j < T - 1:
                sel = int(ptr[T - j - 2][idx])
                if bool(curDiag[j]):
                    cur.append((j, j))
                if sel < 0:
                    j += 1
                else:
                    i = sel + j + 1
                    cur.append((j, i))
                    j = i
            if bool(curDiag[T - 1]):
                cur.append((T - 1, T - 1))
            result.append(cur)
        return result

    _tk_jit["dp"], _tk_jit["bt"] = dp, bt
    return dp, bt


class _TkSegCRF:
    """Stands in for CRF.NeuralSemiCRFInterval of one segment; DP already done for the group."""

    def __init__(self, ptr, diag, col0, ncol):
        self.ptr, self.diag, self.col0, self.ncol = ptr, diag, col0, ncol

    def decode(self, forcedStartPos=None, forward=False):
        _, bt = _tk_crf_fns()
        start = list(forcedStartPos) if forcedStartPos is not None else [0] * self.ncol
        return bt(self.ptr, self.diag, self.col0, self.ncol, start)


class _TkBatchedProxy:
    """Delegates to the Transkun model, but serves transcribeFrames' forward pass + CRF from
    batched precomputation over groups of segments."""

    def __init__(self, model, segments, group):
        self._m, self._segs, self._group = model, segments, max(1, group)
        self._k = 0            # index of the next segment transcribe() will ask for
        self._cache = {}

    def __getattr__(self, name):
        return getattr(self._m, name)

    def _compute(self, k0):
        import torch
        dp, _ = _tk_crf_fns()
        m = self._m
        frames = torch.stack(self._segs[k0:k0 + self._group], dim=0)
        crf, ctx = m.processFramesBatch(frames)          # stock forward (batch-safe, eval mode)
        nSym = len(m.targetMIDIPitch)
        ptr, diag = dp(crf.score, crf.noiseScore)
        del crf
        self._cache = {}
        for g in range(frames.shape[0]):
            self._cache[k0 + g] = (_TkSegCRF(ptr, diag, g * nSym, nSym), ctx[g:g + 1])

    def processFramesBatch(self, framesBatch):
        k = self._k
        self._k += 1
        if k not in self._cache:
            self._compute(k)
        return self._cache.pop(k)

    def transcribeFrames(self, framesBatch, *a, **kw):
        from transkun.ModelTransformer import TransKun
        return TransKun.transcribeFrames(self, framesBatch, *a, **kw)


def _transkun_segments(model, x):
    """The exact segment frames TransKun.transcribe() builds (x: [nSample, nCh])."""
    import math
    import torch.nn.functional as F
    from transkun.Util import makeFrame
    step_s, seg_s = model.segmentHopSizeInSecond, model.segmentSizeInSecond
    x = x.transpose(-1, -2)
    pad = seg_s - step_s
    x = F.pad(x, (math.ceil(pad * model.fs), math.ceil(model.fs * pad)))
    n = x.shape[-1]
    stepSize = math.ceil(step_s * model.fs / model.hopSize) * model.hopSize
    segSize = math.ceil(seg_s * model.fs)
    segs = []
    for i in range(0, n, stepSize):
        sl = x[:, i:min(i + segSize, n)]
        if sl.shape[-1] < segSize:
            sl = F.pad(sl, (0, segSize - sl.shape[-1]))
        segs.append(makeFrame(sl, model.hopSize, model.windowSize))
    return segs


def transkun_transcribe(model, x, group=None):
    """TransKun.transcribe(x, discardSecondHalf=False) with batched forward/DP."""
    from transkun.ModelTransformer import TransKun
    group = TRANSKUN_GROUP if group is None else group
    if group <= 1:
        return model.transcribe(x, discardSecondHalf=False)
    proxy = _TkBatchedProxy(model, _transkun_segments(model, x), group)
    out = TransKun.transcribe(proxy, x, discardSecondHalf=False)
    assert proxy._k == len(proxy._segs), (proxy._k, len(proxy._segs))
    return out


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
    with torch.inference_mode():
        est = transkun_transcribe(model, torch.from_numpy(np.ascontiguousarray(audio)).to(device))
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
