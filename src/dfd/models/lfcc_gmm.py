"""LFCC-GMM: the classical ASVspoof baseline. One GMM for bona fide frames, one for spoofed.

The score of a clip is its mean per-frame log-likelihood ratio (bona fide minus spoof).
The official baseline uses 512 components; 64 is the default here because it trains in
minutes on a CPU, and `n_components` is a config value if you want to go higher.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.mixture import GaussianMixture


class LFCCGMM:
    def __init__(self, n_components: int = 64, max_iter: int = 50, seed: int = 0):
        kw = dict(n_components=n_components, covariance_type="diag", max_iter=max_iter,
                  random_state=seed, reg_covar=1e-4, verbose=0)
        self.bona = GaussianMixture(**kw)
        self.spoof = GaussianMixture(**kw)

    def fit(self, bona_frames: np.ndarray, spoof_frames: np.ndarray) -> "LFCCGMM":
        self.bona.fit(bona_frames)
        self.spoof.fit(spoof_frames)
        return self

    def score(self, frames: np.ndarray) -> float:
        return float(self.bona.score(frames) - self.spoof.score(frames))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "LFCCGMM":
        return joblib.load(path)
