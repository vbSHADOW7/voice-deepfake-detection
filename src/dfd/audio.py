"""Audio I/O: every model sees 16 kHz mono float32, cropped or repeat-padded to 64,600 samples."""

from __future__ import annotations

import subprocess
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import N_SAMPLES, SAMPLE_RATE
from .utils import ffmpeg_exe

_SOUNDFILE_EXT = {".flac", ".wav", ".ogg"}


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def _decode_with_ffmpeg(path: Path, sr: int) -> np.ndarray:
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
           "-ar", str(sr), "pipe:1"]
    out = subprocess.run(cmd, capture_output=True, check=False)
    if out.returncode != 0 or not out.stdout:
        raise RuntimeError(f"ffmpeg could not decode {path}: {out.stderr.decode(errors='ignore')}")
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def _decode_flac(path: Path) -> tuple[np.ndarray, int]:
    """libsndfile 1.2.2 rejects many of the ASVspoof 2021 FLAC files. PyAV reads them in full."""
    import av

    with av.open(str(path)) as f:
        sr = f.streams.audio[0].rate
        x = np.concatenate([frame.to_ndarray().reshape(-1, frame.layout.nb_channels)
                            if frame.format.is_packed else frame.to_ndarray().T
                            for frame in f.decode(audio=0)])
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / (np.iinfo(x.dtype).max + 1)
    return x.astype(np.float32), sr


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Read any audio file as mono float32 at `sr`. Falls back to ffmpeg for MP3, M4A, Opus."""
    path = Path(path)
    if path.suffix.lower() in _SOUNDFILE_EXT:
        try:
            x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
            return resample(x.mean(axis=1), file_sr, sr)
        except sf.LibsndfileError:
            if path.suffix.lower() == ".flac":
                x, file_sr = _decode_flac(path)
                return resample(x.mean(axis=1), file_sr, sr)
    return _decode_with_ffmpeg(path, sr)


def save_audio(path: str | Path, x: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")


def fix_length(x: np.ndarray, n: int = N_SAMPLES, random_crop: bool = False,
               rng: np.random.Generator | None = None) -> np.ndarray:
    """Crop or repeat-pad to exactly `n` samples, the same way the official AASIST code does.

    Evaluation takes the first `n` samples; training takes a random window.
    """
    if len(x) == 0:
        return np.zeros(n, dtype=np.float32)
    if len(x) >= n:
        start = 0
        if random_crop and len(x) > n:
            rng = rng or np.random.default_rng()
            start = int(rng.integers(0, len(x) - n + 1))
        return x[start:start + n]
    return np.tile(x, n // len(x) + 1)[:n]


def rms_normalize(x: np.ndarray, target_dbfs: float = -23.0) -> np.ndarray:
    """Scale to a target RMS level, with a peak limit so nothing clips."""
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    if rms < 1e-8:
        return x
    y = x * (10 ** (target_dbfs / 20) / rms)
    peak = float(np.max(np.abs(y)))
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)
