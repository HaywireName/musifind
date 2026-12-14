"""Audio validation, metadata extraction and lossless preprocessing (FFmpeg)."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_SR = 44100  # what the separation models expect

# Containers/codecs we accept. MP3 is the primary format; lossless WAV/FLAC are also accepted.
ALLOWED_CODECS = {"mp3", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le", "flac"}
ALLOWED_FORMATS = {"mp3", "wav", "flac"}
ALLOWED_EXTENSIONS = {".mp3", ".wav", ".flac"}


class AudioValidationError(Exception):
    """Raised with a message that is safe to show to the user."""


@dataclass
class AudioInfo:
    format: str
    codec: str
    duration_s: float
    sample_rate: int
    channels: int
    bit_rate: int | None

    def to_dict(self) -> dict:
        return asdict(self)


def sniff_magic(head: bytes) -> str | None:
    """Identify the file from its first bytes, independent of the client's claimed type."""
    if head.startswith(b"ID3"):
        return "mp3"
    if len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:
        return "mp3"  # bare MPEG audio frame sync
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return "wav"
    if head.startswith(b"fLaC"):
        return "flac"
    return None


def probe(path: Path) -> AudioInfo:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, timeout=30, check=True,
        )
    except subprocess.CalledProcessError:
        raise AudioValidationError("This file could not be read as audio. It may be corrupted.")
    except subprocess.TimeoutExpired:
        raise AudioValidationError("Reading this file took too long. It may be corrupted.")
    data = json.loads(out.stdout or b"{}")
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise AudioValidationError("No audio stream was found in this file.")
    if any(s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic") for s in data.get("streams", [])):
        raise AudioValidationError("Video files are not supported. Please upload an MP3.")
    st = streams[0]
    fmt = data.get("format", {})
    fmt_names = set(fmt.get("format_name", "").split(","))
    codec = st.get("codec_name", "")
    if codec not in ALLOWED_CODECS or not (fmt_names & ALLOWED_FORMATS):
        raise AudioValidationError(f"Unsupported audio format ({codec or 'unknown'}). Please upload an MP3.")
    try:
        duration = float(fmt.get("duration") or st.get("duration"))
    except (TypeError, ValueError):
        raise AudioValidationError("The duration of this file could not be determined. It may be corrupted.")
    br = fmt.get("bit_rate")
    return AudioInfo(
        format=sorted(fmt_names & ALLOWED_FORMATS)[0],
        codec=codec,
        duration_s=round(duration, 3),
        sample_rate=int(st.get("sample_rate", 0)),
        channels=int(st.get("channels", 0)),
        bit_rate=int(br) if br else None,
    )


def decode_to_wav(src: Path, dst: Path) -> None:
    """Decode once to 44.1 kHz float32 WAV. Stereo is preserved; mono is duplicated to two
    channels (the separation models are stereo). No further lossy re-encoding happens after
    this step, and no loudness processing is applied, so dynamics are untouched."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src),
        "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(TARGET_SR), "-c:a", "pcm_f32le", str(dst),
    ]
    try:
        subprocess.run(cmd, capture_output=True, timeout=300, check=True)
    except subprocess.CalledProcessError as e:
        raise AudioValidationError("The audio could not be decoded. The file may be corrupted.") from e
    except subprocess.TimeoutExpired as e:
        raise AudioValidationError("Decoding took too long.") from e


def signal_report(wav: Path) -> dict:
    """Level statistics used to warn about silence and clipping. Read in blocks to bound memory."""
    peak = 0.0
    sumsq = 0.0
    n = 0
    clipped = 0
    silent_blocks = 0
    blocks = 0
    block = TARGET_SR // 2  # 0.5 s
    for chunk in sf.blocks(str(wav), blocksize=block, dtype="float32", always_2d=True):
        mono = chunk.mean(axis=1)
        a = np.abs(chunk)
        peak = max(peak, float(a.max(initial=0.0)))
        clipped += int((a >= 0.999).sum())
        sumsq += float((mono.astype(np.float64) ** 2).sum())
        n += mono.size
        blocks += 1
        rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0
        if rms < 10 ** (-60 / 20):
            silent_blocks += 1
    rms = (sumsq / n) ** 0.5 if n else 0.0
    db = lambda x: round(20 * np.log10(max(x, 1e-12)), 1)
    total_samples = n * 2
    report = {
        "peak_dbfs": db(peak),
        "rms_dbfs": db(rms),
        "clipped_fraction": round(clipped / total_samples, 6) if total_samples else 0.0,
        "silent_fraction": round(silent_blocks / blocks, 3) if blocks else 1.0,
        "warnings": [],
    }
    if report["rms_dbfs"] < -60 or report["silent_fraction"] > 0.98:
        raise AudioValidationError("This recording appears to be silent.")
    if report["clipped_fraction"] > 0.001:
        report["warnings"].append(
            "The recording clips (distorts) in places. Separation and note detection may be less accurate there."
        )
    if report["silent_fraction"] > 0.5:
        report["warnings"].append("More than half of the recording is silence.")
    if report["rms_dbfs"] < -40:
        report["warnings"].append("The recording is very quiet; faint notes may be missed.")
    return report


def encode_preview(src_wav: Path, dst_mp3: Path) -> None:
    """MP3 preview of an isolated stem, for listening only (never fed back into processing)."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(dst_mp3)],
        capture_output=True, timeout=300, check=True,
    )
