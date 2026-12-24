"""Metrics must agree exactly with the official ASVspoof scoring code shipped with AASIST."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from dfd import metrics
from dfd.utils import ROOT


@pytest.fixture(scope="module")
def official():
    spec = importlib.util.spec_from_file_location("official_eval", ROOT / "third_party/aasist/evaluation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def scores():
    rng = np.random.default_rng(1)
    return rng.normal(2.0, 1.5, 4000), rng.normal(-1.0, 1.5, 9000)


def test_eer_matches_official(official, scores):
    bona, spoof = scores
    ours, theirs = metrics.compute_eer(bona, spoof), official.compute_eer(bona, spoof)
    assert ours[0] == pytest.approx(theirs[0], abs=1e-12)
    assert ours[1] == pytest.approx(theirs[1], abs=1e-12)
    assert 0.10 < ours[0] < 0.22  # theoretical EER for these two Gaussians is about 15.9%


def test_eer_extremes():
    assert metrics.compute_eer(np.array([5.0, 6, 7]), np.array([-1.0, 0, 1]))[0] == 0.0
    assert metrics.compute_eer(np.array([-1.0, 0, 1]), np.array([5.0, 6, 7]))[0] == 1.0
    rng = np.random.default_rng(0)
    same = metrics.compute_eer(rng.normal(size=20000), rng.normal(size=20000))[0]
    assert same == pytest.approx(0.5, abs=0.02)


def test_min_tdcf_matches_official(official, scores):
    bona, spoof = scores
    rng = np.random.default_rng(2)
    tar, non, spf = rng.normal(3, 1, 3000), rng.normal(-3, 1, 3000), rng.normal(1.5, 1.5, 5000)
    _, thr = official.compute_eer(tar, non)
    pfa, pmiss, pmiss_spoof = official.obtain_asv_error_rates(tar, non, spf, thr)
    cost = {"Pspoof": 0.05, "Ptar": 0.95 * 0.99, "Pnon": 0.95 * 0.01, "Cmiss": 1, "Cfa": 10,
            "Cmiss_asv": 1, "Cfa_asv": 10, "Cmiss_cm": 1, "Cfa_cm": 10}
    curve, _ = official.compute_tDCF(bona, spoof, pfa, pmiss, pmiss_spoof, cost, False)
    assert metrics.compute_min_tdcf(bona, spoof, tar, non, spf) == pytest.approx(float(np.min(curve)), abs=1e-12)


def test_far_frr_at_threshold():
    bona, spoof = np.array([0.1, 0.6, 0.9, 0.95]), np.array([0.05, 0.2, 0.7, 0.3])
    far, frr = metrics.far_frr_at_threshold(bona, spoof, 0.5)
    assert far == 0.25 and frr == 0.25


def test_far_equals_frr_at_eer_threshold(scores):
    bona, spoof = scores
    eer, thr = metrics.compute_eer(bona, spoof)
    far, frr = metrics.far_frr_at_threshold(bona, spoof, thr)
    assert far == pytest.approx(eer, abs=2e-3) and frr == pytest.approx(eer, abs=2e-3)


def test_bootstrap_interval_contains_estimate(scores):
    bona, spoof = scores
    eer = metrics.compute_eer(bona, spoof)[0]
    lo, hi = metrics.bootstrap_eer(bona, spoof, n_boot=200, seed=0)
    assert lo < eer < hi and hi - lo < 0.03
    assert (lo, hi) == metrics.bootstrap_eer(bona, spoof, n_boot=200, seed=0)  # reproducible
