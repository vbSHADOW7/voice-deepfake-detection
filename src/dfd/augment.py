"""Training-time augmentation: RawBoost, codec simulation and additive noise.

RawBoost is re-implemented here from the paper (Tak et al., ICASSP 2022) with the default
parameters of the authors' release:
  1. LnL  - linear and non-linear convolutive noise (random notch filters on signal harmonics)
  2. ISD  - impulsive signal-dependent noise
  3. SSI  - stationary signal-independent coloured noise

build_augmenter(cfg) returns a function (waveform, rng) -> waveform used by AudioDataset.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from . import SAMPLE_RATE
from .degrade import add_noise, codec_roundtrip


def _normalise(x: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(x))
    return x / peak if peak > 0 else x


def _notch_filter(rng: np.random.Generator, n_bands=5, min_f=20, max_f=8000, min_bw=100,
                  max_bw=1000, min_coeff=10, max_coeff=100, min_g=0, max_g=0,
                  fs=SAMPLE_RATE) -> np.ndarray:
    """FIR filter made of `n_bands` random band-stop filters convolved together."""
    b = np.array([1.0])
    for _ in range(n_bands):
        fc = rng.uniform(min_f, max_f)
        bw = rng.uniform(min_bw, max_bw)
        c = int(rng.integers(min_coeff, max_coeff + 1))
        if c % 2 == 0:
            c += 1
        f1 = max(fc - bw / 2, 1e-3)
        f2 = min(fc + bw / 2, fs / 2 - 1e-3)
        b = np.convolve(signal.firwin(c, [f1, f2], window="hamming", fs=fs), b)
    gain = rng.uniform(min_g, max_g) if max_g > min_g else float(min_g)
    _, h = signal.freqz(b, 1, fs=fs)
    return 10 ** (gain / 20) * b / np.max(np.abs(h))


def _filter_same(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Zero-delay FIR filtering that keeps the input length."""
    n = len(b) + 1
    y = signal.lfilter(b, 1, np.pad(x, (0, n)))
    return y[n // 2: len(x) + n // 2]


def lnl_convolutive_noise(x: np.ndarray, rng: np.random.Generator, n_f: int = 5,
                          min_bias: float = 5, max_bias: float = 20) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.float64)
    min_g = max_g = 0.0
    for i in range(n_f):
        if i == 1:  # harmonics above the fundamental are attenuated
            min_g, max_g = min_g - min_bias, max_g - max_bias
            min_g, max_g = min(min_g, max_g), max(min_g, max_g)
        b = _notch_filter(rng, min_g=min_g, max_g=max_g)
        y += _filter_same(np.power(x.astype(np.float64), i + 1), b)
    return _normalise(y - np.mean(y)).astype(np.float32)


def isd_impulsive_noise(x: np.ndarray, rng: np.random.Generator, p: float = 10,
                        g_sd: float = 2) -> np.ndarray:
    y = x.astype(np.float64).copy()
    n = int(len(x) * rng.uniform(0, p) / 100)
    if n > 0:
        pos = rng.permutation(len(x))[:n]
        f_r = (2 * rng.random(n) - 1) * (2 * rng.random(n) - 1)
        y[pos] = x[pos] + g_sd * x[pos] * f_r
    return _normalise(y).astype(np.float32)


def ssi_additive_noise(x: np.ndarray, rng: np.random.Generator, snr_min: float = 10,
                       snr_max: float = 40) -> np.ndarray:
    noise = _filter_same(rng.standard_normal(len(x)), _notch_filter(rng))
    noise = _normalise(noise)
    snr = rng.uniform(snr_min, snr_max)
    scale = np.linalg.norm(x) / (np.linalg.norm(noise) * 10 ** (snr / 20) + 1e-12)
    return (x + noise * scale).astype(np.float32)


RAWBOOST = {1: lnl_convolutive_noise, 2: isd_impulsive_noise, 3: ssi_additive_noise}


def rawboost(x: np.ndarray, rng: np.random.Generator, algo: int) -> np.ndarray:
    """algo 1, 2, 3 as above; 4 = all three in series; 5 = 1 then 2 (as in the RawBoost release)."""
    if algo in RAWBOOST:
        return RAWBOOST[algo](x, rng)
    chain = {4: (1, 2, 3), 5: (1, 2)}[algo]
    for a in chain:
        x = RAWBOOST[a](x, rng)
    return x


# Codec settings used for training augmentation. None of these bitrates is used by the
# degraded test sets (64k MP3, 16k Opus), and AAC is never used here at all.
_TRAIN_CODECS = {
    "mp3": lambda rng: ("mp3", int(rng.choice([32, 48, 96, 128]))),
    "opus": lambda rng: ("opus", int(rng.choice([8, 12, 24, 32]))),
    "tel": lambda rng: (str(rng.choice(["alaw", "g722"])), None),
}


class Augmenter:
    """Callable (waveform, rng) -> waveform. A class rather than a closure so that DataLoader
    worker processes can pickle it on Windows."""

    def __init__(self, cfg: dict):
        self.rb, self.codec, self.noise = cfg.get("rawboost"), cfg.get("codec"), cfg.get("noise")

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        rb, codec, noise = self.rb, self.codec, self.noise
        if rb and rng.random() < rb.get("p", 0.5):
            x = rawboost(x, rng, int(rng.choice(rb.get("algos", [1, 2, 3]))))
        if noise and rng.random() < noise.get("p", 0.3):
            lo, hi = noise.get("snr_db", [10, 30])
            x = add_noise(x, rng.uniform(lo, hi), rng, colour=str(rng.choice(["white", "pink"])))
        if codec and rng.random() < codec.get("p", 0.4):
            kind, kbps = _TRAIN_CODECS[str(rng.choice(codec.get("kinds", list(_TRAIN_CODECS))))](rng)
            x = codec_roundtrip(x, kind, kbps)
        return np.asarray(x, dtype=np.float32)


def build_augmenter(cfg: dict | None) -> Augmenter | None:
    """Build an augmenter from a config block such as:

        rawboost: {p: 0.5, algos: [1, 2, 3]}
        codec:    {p: 0.4, kinds: [mp3, opus, tel]}
        noise:    {p: 0.3, snr_db: [10, 30]}

    Each stage fires independently with probability p. Returns None if cfg is empty.
    """
    return Augmenter(cfg) if cfg else None
