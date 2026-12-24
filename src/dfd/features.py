"""LFCC features (linear-frequency cepstral coefficients) for the classical GMM baseline."""

from __future__ import annotations

import numpy as np
from scipy.fft import dct

from . import SAMPLE_RATE


def _linear_filterbank(n_filters: int, n_fft: int) -> np.ndarray:
    edges = np.linspace(0, n_fft // 2, n_filters + 2)
    bins = np.arange(n_fft // 2 + 1)
    fb = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_filters):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)), 0, None)
    return fb


def _deltas(feat: np.ndarray, width: int = 2) -> np.ndarray:
    padded = np.pad(feat, ((width, width), (0, 0)), mode="edge")
    denom = 2 * sum(k * k for k in range(1, width + 1))
    out = np.zeros_like(feat)
    for k in range(1, width + 1):
        out += k * (padded[width + k: width + k + len(feat)] - padded[width - k: width - k + len(feat)])
    return out / denom


def lfcc(x: np.ndarray, sr: int = SAMPLE_RATE, n_fft: int = 512, win_ms: float = 20,
         hop_ms: float = 10, n_filters: int = 20, n_ceps: int = 20,
         with_deltas: bool = True) -> np.ndarray:
    """Return LFCCs with shape [frames, n_ceps * 3] (static + delta + delta-delta)."""
    win, hop = int(sr * win_ms / 1000), int(sr * hop_ms / 1000)
    x = np.append(x[0], x[1:] - 0.97 * x[:-1]) if len(x) > 1 else x  # pre-emphasis
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n_frames = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hamming(win)
    power = np.abs(np.fft.rfft(frames, n_fft)) ** 2
    energies = np.log(power @ _linear_filterbank(n_filters, n_fft).T + 1e-10)
    ceps = dct(energies, type=2, axis=1, norm="ortho")[:, :n_ceps].astype(np.float32)
    if not with_deltas:
        return ceps
    d1 = _deltas(ceps)
    return np.concatenate([ceps, d1, _deltas(d1)], axis=1).astype(np.float32)
