"""Score files: one CSV per (system, test set) at results/scores/<system>/<testset>.csv.

Every model writes the same format, so report.py can compare anything with anything.
Systems trained with several seeds are named <system>__seed<k>.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import PROTOCOL_DIR, RESULTS_DIR

SCORES_DIR = RESULTS_DIR / "scores"
DEV_SET = "asvspoof2019_la_dev"  # thresholds are chosen here and nowhere else
_KEEP = ["utt_id", "label", "attack_id", "dataset", "split", "speaker", "condition"]


def scores_path(system: str, testset: str) -> Path:
    return SCORES_DIR / system / f"{testset}.csv"


def save_scores(protocol: pd.DataFrame, scores: np.ndarray, system: str, testset: str) -> Path:
    if len(protocol) != len(scores):
        raise ValueError("number of scores does not match the protocol")
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{system}/{testset}: scores contain NaN or inf")
    out = protocol[[c for c in _KEEP if c in protocol.columns]].copy()
    out["score"] = np.asarray(scores, dtype=np.float64)
    path = scores_path(system, testset)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def load_scores(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["score"] = df["score"].astype(float)
    return df


def split_scores(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    bona = df.loc[df["label"] == "bonafide", "score"].to_numpy()
    spoof = df.loc[df["label"] == "spoof", "score"].to_numpy()
    return bona, spoof


def test_protocols(requested: list[str] | str | None = "all") -> list[str]:
    """Names of protocols to score. 'all' = every prepared protocol except the training split."""
    if requested in (None, "all", ["all"]):
        names = sorted(p.stem for p in PROTOCOL_DIR.glob("*.csv"))
        return [n for n in names if not n.endswith("_train") and "__limit" not in n]
    return [requested] if isinstance(requested, str) else list(requested)
