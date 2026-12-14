"""Audio loading, validation and preprocessing (FFmpeg based).

Decoding goes straight from the upload to float32 PCM in memory; nothing is
re-encoded to a lossy format. Stereo is preserved because Demucs uses the
stereo image to separate sources.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .errors import SeparationError

TARGET_SR = 44100  # every Demucs model used here runs at 44.1 kHz
MAX_DURATION_S = 15 * 60  # GUESS: 15 min upload cap, adjust with the backend
MAX_BYTES = 100 * 1024 * 1024  # GUESS: 100 MB
ALLOWED_CODECS = {"mp3", "pcm_s16le", "pcm_s24le", "pcm_f32le", "flac", "aac", "vorbis", "opus"}


class AudioError(SeparationError):
    """Raised for files we refuse to process (bad type, corrupt, too long...)."""

    def __init__(self, code: str, message: str):
        super().__init__(code, message)


@dataclass
class AudioInfo:
    path: str
    sha256: str
    codec: str
    container: str
    duration_s: float
    sample_rate: int
    channels: int
    bit_rate: int | None
    peak_dbfs: float | None = None
    rms_dbfs: float | None = None
    clipped_fraction: float | None = None
    silent: bool | None = None

    def to_dict(self):
        return asdict(self)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path: str | Path) -> AudioInfo:
    path = Path(path)
    if not path.is_file():
        raise AudioError("not_found", f"{path} does not exist")
    size = path.stat().st_size
    if size == 0:
        raise AudioError("empty_file", "The file is empty.")
    if size > MAX_BYTES:
        raise AudioError("too_large", f"File is {size/1e6:.0f} MB, limit is {MAX_BYTES/1e6:.0f} MB.")
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        meta = json.loads(out)
    except (subprocess.CalledProcessError, json.JSONDecodeError, subprocess.TimeoutExpired):
        raise AudioError("unreadable", "The file could not be read as audio (corrupt or unsupported).")
    streams = [s for s in meta.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise AudioError("no_audio", "The file has no audio stream.")
    s = streams[0]
    codec = s.get("codec_name", "")
    if codec not in ALLOWED_CODECS:
        raise AudioError("unsupported_codec", f"Audio codec '{codec}' is not supported.")
    fmt = meta.get("format", {})
    duration = float(s.get("duration") or fmt.get("duration") or 0)
    if duration <= 0.5:
        raise AudioError("too_short", "The recording is shorter than half a second.")
    if duration > MAX_DURATION_S:
        raise AudioError("too_long", f"The recording is {duration/60:.1f} min, limit is {MAX_DURATION_S/60:.0f} min.")
    br = s.get("bit_rate") or fmt.get("bit_rate")
    return AudioInfo(
        path=str(path), sha256=file_sha256(path), codec=codec,
        container=fmt.get("format_name", ""), duration_s=duration,
        sample_rate=int(s.get("sample_rate", 0)), channels=int(s.get("channels", 0)),
        bit_rate=int(br) if br else None,
    )


def decode(path: str | Path, sr: int = TARGET_SR, start_s: float | None = None,
           duration_s: float | None = None) -> np.ndarray:
    """Decode to float32 array of shape (2, n). Mono is duplicated to stereo."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start_s is not None:
        cmd += ["-ss", f"{start_s:.3f}"]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-i", str(path), "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", "2", "-ar", str(sr), "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=600, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise AudioError("decode_failed", f"FFmpeg could not decode the file: {e.stderr.decode()[-300:]}")
    x = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()
    if x.shape[1] == 0:
        raise AudioError("decode_failed", "Decoding produced no samples.")
    return x


def level_stats(x: np.ndarray) -> dict:
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    clipped = float(np.mean(np.abs(x) >= 0.999))
    db = lambda v: float(20 * np.log10(max(v, 1e-12)))
    return {"peak_dbfs": db(peak), "rms_dbfs": db(rms), "clipped_fraction": clipped,
            "silent": rms < 10 ** (-60 / 20)}


def load(path: str | Path) -> tuple[AudioInfo, np.ndarray]:
    """Validate, decode and annotate. Raises AudioError on bad input."""
    info = probe(path)
    x = decode(path)
    for k, v in level_stats(x).items():
        setattr(info, k, v)
    if info.silent:
        raise AudioError("silent", "The recording is silent (below -60 dBFS RMS).")
    return info, x


def write_wav(path: str | Path, x: np.ndarray, sr: int = TARGET_SR) -> None:
    """Write (2, n) float audio as 32-bit float WAV.

    Float keeps stems exact (no clipping, no rescaling), so stems still sum
    back to the mix and residual = mix - stem stays consistent. Browsers play
    float WAV; transcode for download if a smaller file is wanted.
    """
    import soundfile as sf
    tmp = Path(str(path) + ".part")
    sf.write(str(tmp), np.ascontiguousarray(x.T), sr, subtype="FLOAT", format="WAV")
    tmp.replace(path)
