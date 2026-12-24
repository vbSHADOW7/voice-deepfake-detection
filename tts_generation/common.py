"""Helpers shared by the TTS scripts. Self-contained on purpose: the TTS environment does not
install the `dfd` package, so nothing here imports it."""

from __future__ import annotations

import os
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
SR = 16000


def data_root() -> Path:
    env = os.environ.get("DFD_DATA_ROOT")
    if env:
        return Path(env)
    cfg = ROOT / "configs" / "paths.yaml"
    if cfg.exists():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("data_root:"):
                p = Path(line.split(":", 1)[1].strip().strip("'\""))
                return p if p.is_absolute() else ROOT / p
    return ROOT / "data" / "raw"


def normalise(x: np.ndarray, sr: int, target_dbfs: float = -23.0) -> np.ndarray:
    """Mono, 16 kHz, trimmed of leading/trailing silence, fixed RMS level.

    Real and synthetic clips all go through this one function, so the detector cannot tell
    them apart by sample rate, loudness or padding.
    """
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float32)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    loud = np.flatnonzero(np.abs(x) > 10 ** (-45 / 20))
    if len(loud):
        pad = int(0.1 * SR)
        x = x[max(loud[0] - pad, 0): loud[-1] + pad]
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    if rms > 1e-8:
        x = x * (10 ** (target_dbfs / 20) / rms)
        peak = float(np.max(np.abs(x)))
        if peak > 0.99:
            x = x * (0.99 / peak)
    return x


def normalise_to_file(src: str | Path, dst: str | Path) -> float:
    """Normalise an audio file and save it as 16-bit FLAC. Returns the duration in seconds."""
    x, sr = sf.read(str(src), dtype="float32", always_2d=False)
    y = normalise(x, sr)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), y, SR, subtype="PCM_16")
    return len(y) / SR
