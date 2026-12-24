"""Train a small classifier on cached SSL embeddings, then score every test set (E1 to E5).

Runs on the CPU in minutes. For each seed (and each layer, if `layer` is a list) it
  1. fits the classifier on the training embeddings,
  2. picks the best epoch on ASVspoof 2019 LA dev (never on a test set),
  3. writes score files for dev and for every test embedding set it finds.

    python -m dfd.train_backend --config configs/e1_xlsr_frozen.yaml
    python -m dfd.train_backend --score-only     # score saved models on newly added test sets
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .extract_embeddings import EMB_DIR, iter_shards, load_embeddings, load_meta
from .metrics import compute_eer
from .models.backends import build_head
from .scoring import save_scores, scores_path
from .utils import RESULTS_DIR, RunLogger, load_config, set_seed

DEFAULTS = {
    "ssl_model": "xlsr300m", "backend": "mlp", "layer": 12, "train": ["asvspoof2019_la_train"],
    "dev": "asvspoof2019_la_dev", "test": "all", "seeds": [0, 1, 2], "epochs": 30,
    "batch_size": 256, "lr": 1e-3, "weight_decay": 1e-4, "hidden": 256, "dropout": 0.2,
    "wandb": False,
}


def _eer(scores: np.ndarray, labels: np.ndarray) -> float:
    return 100 * compute_eer(scores[labels == 1], scores[labels == 0])[0]


class Backend:
    """Uniform wrapper: fit on [N, L, D] or [N, D] float32, score any embedding array."""

    def __init__(self, kind: str, layer_index: int | None, cfg: dict):
        self.kind, self.layer_index, self.cfg = kind, layer_index, cfg
        self.mean = self.std = self.model = None
        self.history: list[dict] = []

    def _prep(self, emb: np.ndarray) -> np.ndarray:
        x = emb.astype(np.float32)
        if self.kind != "layer_attn" and x.ndim == 3:
            x = x[:, self.layer_index]
        return (x - self.mean) / self.std

    def fit(self, x: np.ndarray, y: np.ndarray, x_dev: np.ndarray, y_dev: np.ndarray, seed: int):
        self.mean = x.mean(axis=0, keepdims=True)
        self.std = x.std(axis=0, keepdims=True) + 1e-5
        x, x_dev = x - self.mean, x_dev - self.mean
        x /= self.std  # in place: with augmented copies the training set is over 1.5 GB
        x_dev /= self.std
        if self.kind == "logreg":
            from sklearn.linear_model import LogisticRegression

            self.model = LogisticRegression(C=self.cfg.get("C", 1.0), class_weight="balanced",
                                            max_iter=2000, random_state=seed).fit(x, y)
            self.history.append({"epoch": 1, "dev_eer": _eer(self.model.decision_function(x_dev), y_dev)})
            return self
        set_seed(seed)
        cfg = self.cfg
        n_layers = x.shape[1] if x.ndim == 3 else 1
        model = build_head(self.kind, n_layers, x.shape[-1], cfg["hidden"], cfg["dropout"])
        optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, cfg["epochs"])
        # The training set has about 9 spoofed clips per real one: weight the real class up.
        pos_weight = torch.tensor(float((y == 0).sum()) / max(float((y == 1).sum()), 1.0))
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
        xd = torch.from_numpy(x_dev)
        gen = torch.Generator().manual_seed(seed)
        best_eer, best_state = float("inf"), None
        for epoch in range(cfg["epochs"]):
            model.train()
            perm, total = torch.randperm(len(xt), generator=gen), 0.0
            for i in range(0, len(perm) - 1, cfg["batch_size"]):
                b = perm[i:i + cfg["batch_size"]]
                if len(b) < 2:
                    continue
                loss = criterion(model(xt[b]), yt[b])
                optim.zero_grad()
                loss.backward()
                optim.step()
                total += loss.item() * len(b)
            sched.step()
            model.eval()
            with torch.inference_mode():
                dev_scores = torch.cat([model(xd[i:i + 4096]) for i in range(0, len(xd), 4096)]).numpy()
            dev_eer = _eer(dev_scores, y_dev)
            self.history.append({"epoch": epoch + 1, "loss": total / len(xt), "dev_eer": dev_eer})
            if dev_eer < best_eer:
                best_eer = dev_eer
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        self.model = model.eval()
        return self

    def score(self, emb: np.ndarray) -> np.ndarray:
        x = self._prep(emb)
        if self.kind == "logreg":
            return self.model.decision_function(x)
        with torch.inference_mode():
            xt = torch.from_numpy(x)
            return torch.cat([self.model(xt[i:i + 4096]) for i in range(0, len(xt), 4096)]).numpy()

    @property
    def best_dev_eer(self) -> float:
        return min(h["dev_eer"] for h in self.history)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)


def score_embedding_set(backend: Backend, emb_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Score one cached test set shard by shard (large sets never have to fit in RAM)."""
    scores = np.concatenate([backend.score(emb) for emb, _, _ in iter_shards(emb_dir)])
    protocol = pd.read_csv(emb_dir / "protocol.csv", dtype=str, keep_default_na=False)
    return protocol, scores


def _test_sets(cfg: dict, model_dir: Path) -> list[str]:
    if cfg["test"] != "all":
        return list(cfg["test"])
    skip = set(cfg["train"])
    return sorted(d.name for d in model_dir.iterdir()
                  if d.is_dir() and (d / "meta.json").exists() and d.name not in skip
                  and "__aug" not in d.name and "__limit" not in d.name and not d.name.endswith("_train"))


def run(cfg: dict, emb_root: Path | None = None) -> pd.DataFrame:
    cfg = {**DEFAULTS, **cfg}
    model_dir = Path(emb_root or EMB_DIR) / cfg["ssl_model"]
    cached_layers = load_meta(model_dir / cfg["dev"])["layers"]
    layers = cfg["layer"] if isinstance(cfg["layer"], list) else [cfg["layer"]]
    if cfg["backend"] == "layer_attn":
        layers = [None]
    summary = []
    for layer in layers:
        if layer is not None and layer not in cached_layers:
            raise ValueError(f"layer {layer} was not cached; available layers: {cached_layers}")
        li = cached_layers.index(layer) if layer is not None else None
        tag = cfg["name"] + (f"_L{layer}" if len(layers) > 1 else "")
        parts = [load_embeddings(model_dir / t, li) for t in cfg["train"]]
        x, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        del parts
        x_dev, y_dev = load_embeddings(model_dir / cfg["dev"], li)
        print(f"[{tag}] {len(x):,} training embeddings ({int((y == 1).sum()):,} bona fide), "
              f"{len(x_dev):,} dev")
        for seed in cfg["seeds"]:
            system = f"{tag}__seed{seed}"
            run_dir = RESULTS_DIR / "runs" / system
            logger = RunLogger(run_dir, {**cfg, "layer": layer, "seed": seed}, use_wandb=cfg["wandb"])
            backend = Backend(cfg["backend"], li, cfg).fit(x, y, x_dev, y_dev, seed)
            for h in backend.history:
                logger.log(**h)
            backend.save(run_dir / "backend.joblib")
            for name in [cfg["dev"], *_test_sets(cfg, model_dir)]:
                protocol, scores = score_embedding_set(backend, model_dir / name)
                save_scores(protocol, scores, system, name)
            if cfg["backend"] == "layer_attn":
                weights = backend.model.layer_weights().tolist()
                logger.log(layer_weights=dict(zip(map(str, cached_layers), weights)))
            logger.close()
            summary.append({"system": system, "layer": layer, "seed": seed,
                            "dev_eer": backend.best_dev_eer})
            print(f"  seed {seed}: dev EER {backend.best_dev_eer:.3f}%")
    return pd.DataFrame(summary)


def score_saved(only: list[str] | None = None, emb_root: Path | None = None) -> int:
    """Score every saved classifier on the cached test sets it has no score file for yet."""
    todo: dict[tuple[str, str], list[tuple[str, Backend]]] = {}
    for path in sorted((RESULTS_DIR / "runs").glob("*/backend.joblib")):
        backend = joblib.load(path)
        model = backend.cfg["ssl_model"]
        for name in _test_sets({**backend.cfg, "test": only or "all"}, Path(emb_root or EMB_DIR) / model):
            if not scores_path(path.parent.name, name).exists():
                todo.setdefault((model, name), []).append((path.parent.name, backend))
    n = 0
    for (model, name), jobs in todo.items():
        emb_dir = Path(emb_root or EMB_DIR) / model / name
        parts: list[list[np.ndarray]] = [[] for _ in jobs]
        for emb, _, _ in iter_shards(emb_dir):  # read each shard once for all classifiers
            for k, (_, backend) in enumerate(jobs):
                parts[k].append(backend.score(emb))
        protocol = pd.read_csv(emb_dir / "protocol.csv", dtype=str, keep_default_na=False)
        for (system, _), scores in zip(jobs, parts):
            save_scores(protocol, np.concatenate(scores), system, name)
            n += 1
        print(f"{model}/{name}: scored {len(jobs)} classifiers", flush=True)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--score-only", action="store_true", help="no training, see above")
    ap.add_argument("--test", nargs="+", default=None, help="with --score-only: limit the test sets")
    args = ap.parse_args()
    if not args.config and not args.score_only:
        ap.error("--config is required unless --score-only is given")
    # Import under the package name so saved models unpickle anywhere (not as __main__.Backend).
    from dfd import train_backend

    if args.score_only:
        print(f"{train_backend.score_saved(args.test)} score files written")
        return
    print(train_backend.run(load_config(args.config)).to_string(index=False))
    print("Scores written to results/scores/. Now run: python -m dfd.report")


if __name__ == "__main__":
    main()
