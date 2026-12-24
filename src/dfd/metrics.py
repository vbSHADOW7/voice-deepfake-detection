"""Metrics: EER, min t-DCF (ASVspoof 2019), FAR/FRR at a fixed threshold, bootstrap intervals.

Score convention everywhere: higher score = more likely bona fide.
compute_det_curve / compute_eer / compute_min_tdcf follow the official ASVspoof 2019 scoring
code (as shipped in clovaai/aasist evaluation.py); tests/test_metrics.py checks they give
identical numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def compute_det_curve(bona: np.ndarray, spoof: np.ndarray):
    """False rejection rate, false acceptance rate and thresholds over all operating points."""
    bona, spoof = np.asarray(bona, dtype=np.float64), np.asarray(spoof, dtype=np.float64)
    n = bona.size + spoof.size
    scores = np.concatenate((bona, spoof))
    labels = np.concatenate((np.ones(bona.size), np.zeros(spoof.size)))
    order = np.argsort(scores, kind="mergesort")
    labels = labels[order]
    bona_sums = np.cumsum(labels)
    spoof_sums = spoof.size - (np.arange(1, n + 1) - bona_sums)
    frr = np.concatenate((np.atleast_1d(0), bona_sums / bona.size))
    far = np.concatenate((np.atleast_1d(1), spoof_sums / spoof.size))
    thresholds = np.concatenate((np.atleast_1d(scores[order[0]] - 0.001), scores[order]))
    return frr, far, thresholds


def compute_eer(bona: np.ndarray, spoof: np.ndarray) -> tuple[float, float]:
    """Equal error rate as a fraction (0 to 1) and the threshold where it occurs."""
    frr, far, thresholds = compute_det_curve(bona, spoof)
    i = int(np.argmin(np.abs(frr - far)))
    return float(np.mean((frr[i], far[i]))), float(thresholds[i])


def far_frr_at_threshold(bona: np.ndarray, spoof: np.ndarray, threshold: float) -> tuple[float, float]:
    """Deployed behaviour: accept a clip as real when score >= threshold.

    FAR = share of spoofed clips accepted as real; FRR = share of real clips rejected.
    """
    far = float(np.mean(np.asarray(spoof) >= threshold)) if len(spoof) else float("nan")
    frr = float(np.mean(np.asarray(bona) < threshold)) if len(bona) else float("nan")
    return far, frr


def bootstrap_eer(bona: np.ndarray, spoof: np.ndarray, n_boot: int = 1000, seed: int = 0,
                  alpha: float = 0.05) -> tuple[float, float]:
    """95% confidence interval on EER by resampling each class with replacement."""
    rng = np.random.default_rng(seed)
    bona, spoof = np.asarray(bona), np.asarray(spoof)
    eers = np.empty(n_boot)
    for b in range(n_boot):
        eers[b] = compute_eer(rng.choice(bona, bona.size), rng.choice(spoof, spoof.size))[0]
    return float(np.quantile(eers, alpha / 2)), float(np.quantile(eers, 1 - alpha / 2))


# ASVspoof 2019 cost model (evaluation plan).
_PSPOOF = 0.05
COST_MODEL_2019 = {
    "Pspoof": _PSPOOF, "Ptar": (1 - _PSPOOF) * 0.99, "Pnon": (1 - _PSPOOF) * 0.01,
    "Cmiss_asv": 1, "Cfa_asv": 10, "Cmiss_cm": 1, "Cfa_cm": 10,
}


def load_asv_scores(path: str | Path):
    """Organisers' ASV scores: columns are source, key (target/nontarget/spoof), score."""
    data = np.genfromtxt(str(path), dtype=str)
    keys, scores = data[:, 1], data[:, 2].astype(np.float64)
    return scores[keys == "target"], scores[keys == "nontarget"], scores[keys == "spoof"]


def compute_min_tdcf(bona_cm: np.ndarray, spoof_cm: np.ndarray, tar_asv: np.ndarray,
                     non_asv: np.ndarray, spoof_asv: np.ndarray,
                     cost: dict = COST_MODEL_2019) -> float:
    """Minimum normalised tandem detection cost (ASVspoof 2019 definition), ASV fixed at its EER."""
    _, asv_thr = compute_eer(tar_asv, non_asv)
    pfa_asv = np.sum(non_asv >= asv_thr) / non_asv.size
    pmiss_asv = np.sum(tar_asv < asv_thr) / tar_asv.size
    pmiss_spoof_asv = np.sum(spoof_asv < asv_thr) / spoof_asv.size

    pmiss_cm, pfa_cm, _ = compute_det_curve(bona_cm, spoof_cm)
    c1 = cost["Ptar"] * (cost["Cmiss_cm"] - cost["Cmiss_asv"] * pmiss_asv) \
        - cost["Pnon"] * cost["Cfa_asv"] * pfa_asv
    c2 = cost["Cfa_cm"] * cost["Pspoof"] * (1 - pmiss_spoof_asv)
    if c1 < 0 or c2 < 0:
        raise ValueError("negative t-DCF weights: check the ASV score file")
    tdcf = (c1 * pmiss_cm + c2 * pfa_cm) / min(c1, c2)
    return float(np.min(tdcf))
