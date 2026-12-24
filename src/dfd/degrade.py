"""Channel and codec degradations through ffmpeg, plus additive noise.

Every function takes and returns 16 kHz mono float32, so a degraded clip is a drop-in
replacement for the clean one.

TEST_CONDITIONS are the fixed conditions used for the degraded test sets.
Training augmentation (augment.py) deliberately uses *different* bitrates and never uses AAC,
so `aac_32k` measures robustness to a codec family the model has never seen.
"""

from __future__ import annotations

import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np

from . import SAMPLE_RATE
from .audio import load_audio, save_audio
from .utils import ffmpeg_exe

_TEL_FILTER = "highpass=f=300,lowpass=f=3400"


def _codec_args(kind: str, kbps: int | None = None) -> tuple[list[str], str]:
    """ffmpeg encoder arguments and the container extension for one codec family."""
    if kind == "mp3":
        return ["-c:a", "libmp3lame", "-b:a", f"{kbps}k"], ".mp3"
    if kind == "opus":
        return ["-c:a", "libopus", "-b:a", f"{kbps}k", "-application", "voip"], ".opus"
    if kind == "aac":
        return ["-c:a", "aac", "-b:a", f"{kbps}k"], ".m4a"
    if kind == "mulaw":
        return ["-af", _TEL_FILTER, "-ar", "8000", "-c:a", "pcm_mulaw"], ".wav"
    if kind == "alaw":
        return ["-af", _TEL_FILTER, "-ar", "8000", "-c:a", "pcm_alaw"], ".wav"
    if kind == "g722":
        return ["-ar", "16000", "-c:a", "g722"], ".wav"
    raise ValueError(f"unknown codec {kind}")


def codec_roundtrip(x: np.ndarray, kind: str, kbps: int | None = None) -> np.ndarray:
    """Encode with a lossy codec and decode back to 16 kHz, keeping the original length."""
    return codec_roundtrip_many([x], kind, kbps)[0]


def codec_roundtrip_many(xs: list[np.ndarray], kind: str, kbps: int | None = None) -> list[np.ndarray]:
    """Same for a list of clips. Starting ffmpeg is the slow part, so they share its two calls."""
    args, ext = _codec_args(kind, kbps)
    with tempfile.TemporaryDirectory(prefix="dfd_") as tmp:
        src = [Path(tmp) / f"{i}.in.wav" for i in range(len(xs))]
        enc = [Path(tmp) / f"{i}{ext}" for i in range(len(xs))]
        for path, x in zip(src, xs):
            save_audio(path, x, SAMPLE_RATE)
        _ffmpeg(src, enc, ["-ac", "1", *args])
        if ext == ".wav":
            ys = [load_audio(path, SAMPLE_RATE) for path in enc]
        else:
            raw = [Path(tmp) / f"{i}.f32" for i in range(len(xs))]
            _ffmpeg(enc, raw, ["-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE)])
            ys = [np.fromfile(path, dtype=np.float32) for path in raw]
    # Codecs add or drop a few samples of delay; keep the clip length unchanged.
    return [y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
            for x, y in zip(xs, ys)]


def _ffmpeg(inputs: list[Path], outputs: list[Path], args: list[str]) -> None:
    """Convert inputs[i] to outputs[i] in a single ffmpeg run."""
    cmd = [ffmpeg_exe(), "-v", "error", "-y"]
    for path in inputs:
        cmd += ["-i", str(path)]
    for i, path in enumerate(outputs):
        cmd += ["-map", f"{i}:a", *args, str(path)]
    run = subprocess.run(cmd, capture_output=True, check=False)
    if run.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {run.stderr.decode(errors='ignore')}")


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator,
              colour: str = "white") -> np.ndarray:
    """Add white or pink noise at a given signal-to-noise ratio."""
    noise = rng.standard_normal(len(x)).astype(np.float32)
    if colour == "pink":
        spec = np.fft.rfft(noise)
        spec[1:] /= np.sqrt(np.arange(1, len(spec)))
        noise = np.fft.irfft(spec, n=len(x)).astype(np.float32)
    p_sig = float(np.mean(x ** 2)) + 1e-12
    p_noise = float(np.mean(noise ** 2)) + 1e-12
    y = x + noise * np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    peak = float(np.max(np.abs(y)))
    return (y / peak * 0.99 if peak > 0.99 else y).astype(np.float32)


def _utt_rng(utt_id: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(utt_id.encode()))


_TEST_CODECS = {
    "mp3_64k": ("mp3", 64),
    "opus_16k": ("opus", 16),
    "aac_32k": ("aac", 32),  # held out from augmentation
    "tel_8k": ("mulaw", None),
}
TEST_CONDITIONS = [*_TEST_CODECS, "noise_15db"]


def load_eval_clip(path: str | Path, condition: str = "", utt_id: str = "") -> np.ndarray:
    """The exact 4 s input every model is scored on: first 64,600 samples, optionally degraded."""
    from .audio import fix_length

    x = fix_length(load_audio(path))
    if condition:
        x = fix_length(degrade(x, condition, utt_id))
    return np.ascontiguousarray(x, dtype=np.float32)


def degrade(x: np.ndarray, condition: str, utt_id: str = "") -> np.ndarray:
    """Apply one named test condition. Noise is seeded by utt_id, so reruns give identical files."""
    return degrade_many([x], condition, [utt_id])[0]


def degrade_many(xs: list[np.ndarray], condition: str, utt_ids: list[str]) -> list[np.ndarray]:
    if condition not in TEST_CONDITIONS:
        raise KeyError(f"unknown condition {condition}; choose from {sorted(TEST_CONDITIONS)}")
    if condition in _TEST_CODECS:
        return codec_roundtrip_many(xs, *_TEST_CODECS[condition])
    return [add_noise(x, 15.0, _utt_rng(utt)) for x, utt in zip(xs, utt_ids)]
