"""LFCC-GMM baseline: train on ASVspoof 2019 LA train, then score test sets. CPU only.

    python -m dfd.baseline_lfcc --config configs/lfcc_gmm.yaml              # train + score
    python -m dfd.baseline_lfcc --config configs/lfcc_gmm.yaml --score-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor

from .degrade import load_eval_clip
from .features import lfcc
from .models.lfcc_gmm import LFCCGMM
from .protocols import load_protocol
from .scoring import DEV_SET, save_scores, scores_path, test_protocols
from .utils import RESULTS_DIR, data_root, load_config

DEFAULTS = {
    "train": "asvspoof2019_la_train", "n_components": 64, "max_iter": 50,
    "max_clips_per_class": 2580,  # all bona fide training clips, and as many spoofed ones
    "n_jobs": 8, "seed": 0, "test": "all",
}


def _features(path: Path, condition: str = "", utt_id: str = "") -> np.ndarray:
    # Same 4 s input as every other model in the project.
    return lfcc(load_eval_clip(path, condition, utt_id))


def _frames(paths: list[Path], n_jobs: int) -> list[np.ndarray]:
    return Parallel(n_jobs=n_jobs, batch_size=32)(delayed(_features)(p) for p in paths)


def _score_one(model: LFCCGMM, path: Path, condition: str, utt_id: str) -> float:
    return model.score(_features(path, condition, utt_id))


def train(cfg: dict, limit: int | None = None, root: Path | None = None) -> Path:
    cfg = {**DEFAULTS, **cfg}
    root = Path(root or data_root())
    df = load_protocol(cfg["train"], limit=limit)
    frames = {}
    for label in ("bonafide", "spoof"):
        rows = df[df["label"] == label]
        if len(rows) > cfg["max_clips_per_class"]:
            rows = rows.sample(cfg["max_clips_per_class"], random_state=cfg["seed"])
        frames[label] = np.concatenate(_frames([root / p for p in rows["path"]], cfg["n_jobs"]))
        print(f"{label}: {len(rows):,} clips, {len(frames[label]):,} frames")
    get_reusable_executor().shutdown(wait=True)  # free the workers' memory before fitting
    model = LFCCGMM(cfg["n_components"], cfg["max_iter"], cfg["seed"])
    model.fit(frames["bonafide"], frames["spoof"])
    out = RESULTS_DIR / "runs" / cfg["name"] / "lfcc_gmm.joblib"
    model.save(out)
    print(f"[done] {out}")
    return out


def score(model: LFCCGMM, protocol: pd.DataFrame, n_jobs: int = 8, root: Path | None = None) -> np.ndarray:
    root = Path(root or data_root())
    conds = protocol["degrade"] if "degrade" in protocol else [""] * len(protocol)
    return np.array(Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(_score_one)(model, root / p, c, u)
        for p, c, u in zip(protocol["path"], conds, protocol["utt_id"])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = {**DEFAULTS, **load_config(args.config)}
    path = RESULTS_DIR / "runs" / cfg["name"] / "lfcc_gmm.joblib"
    if not args.score_only:
        path = train(cfg, args.limit)
    model = LFCCGMM.load(path)
    names = test_protocols(cfg["test"])
    for name in ([DEV_SET] if DEV_SET not in names else []) + names:
        if scores_path(cfg["name"], name).exists() and not args.overwrite:
            print(f"[skip] {name} already scored")
            continue
        protocol = load_protocol(name, limit=args.limit)
        print(f"[done] {save_scores(protocol, score(model, protocol, cfg['n_jobs']), cfg['name'], name)}")


if __name__ == "__main__":
    main()
