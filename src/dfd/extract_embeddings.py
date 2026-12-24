"""Run a frozen SSL model once over a dataset and cache time-averaged layer embeddings.

Output: data/embeddings/<model>/<protocol>[__aug<k>]/shard_00000.npz ... plus protocol.csv and
meta.json. Each shard holds `shard_size` clips as float16 [n, n_layers, dim] (about 10 KB per
clip for XLS-R with 5 layers). Shards are written atomically and existing shards are skipped,
so an interrupted job loses at most one shard and resumes with the same command.

    python -m dfd.extract_embeddings --protocol asvspoof2019_la_train --model xlsr300m
    python -m dfd.extract_embeddings --protocol asvspoof2019_la_train --model xlsr300m \
        --augment configs/augment.yaml --copy 1        # an augmented copy for E3/E4
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .augment import build_augmenter
from .datasets import AudioDataset, make_loader
from .models.ssl_frontend import SSLExtractor
from .protocols import load_protocol, numeric_labels
from .utils import ROOT, get_device, load_yaml

EMB_DIR = ROOT / "data" / "embeddings"


def embedding_dir(model: str, name: str) -> Path:
    return EMB_DIR / model / name


def extract(protocol: pd.DataFrame, extractor: SSLExtractor, out_dir: Path, shard_size: int = 5000,
            batch_size: int = 16, num_workers: int = 4, augment_cfg: dict | None = None,
            seed: int = 0, root=None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = protocol.reset_index(drop=True)
    protocol.to_csv(out_dir / "protocol.csv", index=False)
    n_shards = (len(protocol) + shard_size - 1) // shard_size
    meta = {"model": extractor.name, "layers": extractor.layers, "dim": extractor.dim,
            "n_total": len(protocol), "shard_size": shard_size, "n_shards": n_shards,
            "augment": augment_cfg, "seed": seed}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    labels = numeric_labels(protocol)
    augmenter = build_augmenter(augment_cfg)

    for s in range(n_shards):
        path = out_dir / f"shard_{s:05d}.npz"
        if path.exists():
            continue
        rows = protocol.iloc[s * shard_size:(s + 1) * shard_size]
        # Augmented copies use random crops and augmentation; clean copies use the first 4 s.
        dataset = AudioDataset(rows, train=augmenter is not None, augment=augmenter,
                               seed=seed * 100003 + s, root=root,
                               threads=8)
        loader = make_loader(dataset, batch_size, num_workers=num_workers)
        emb = np.zeros((len(rows), len(extractor.layers), extractor.dim), dtype=np.float16)
        t0 = time.time()
        for x, _, idx in tqdm(loader, desc=f"shard {s + 1}/{n_shards}", leave=False):
            emb[idx.numpy()] = extractor(x).numpy().astype(np.float16)
        tmp = out_dir / f"shard_{s:05d}.tmp.npz"
        np.savez(tmp, emb=emb, utt_id=rows["utt_id"].to_numpy().astype(str),
                 label=labels[s * shard_size:(s + 1) * shard_size].astype(np.int8))
        os.replace(tmp, path)
        rate = len(rows) / max(time.time() - t0, 1e-6)
        left = (n_shards - s - 1) * shard_size / rate / 60
        print(f"shard {s + 1}/{n_shards} saved ({rate:.0f} clips/s, about {left:.0f} min left)")
    return out_dir


def iter_shards(emb_dir: str | Path):
    """Yield (embeddings float16 [n, L, D], utt_ids, labels) one shard at a time."""
    emb_dir = Path(emb_dir)
    meta = json.loads((emb_dir / "meta.json").read_text(encoding="utf-8"))
    for s in range(meta["n_shards"]):
        path = emb_dir / f"shard_{s:05d}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: the extraction did not finish, rerun it")
        with np.load(path) as z:
            yield z["emb"], z["utt_id"], z["label"].astype(np.int64)


def load_meta(emb_dir: str | Path) -> dict:
    return json.loads((Path(emb_dir) / "meta.json").read_text(encoding="utf-8"))


def load_embeddings(emb_dir: str | Path, layer_index: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load a whole embedding set into RAM as float32: (X, labels).

    layer_index picks one cached layer ([N, D]); None keeps all ([N, L, D]).
    Use this for training sets only; test sets are scored shard by shard to save memory.
    """
    xs, ys = [], []
    for emb, _, label in iter_shards(emb_dir):
        xs.append((emb if layer_index is None else emb[:, layer_index]).astype(np.float32))
        ys.append(label)
    return np.concatenate(xs), np.concatenate(ys)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--protocol", required=True, nargs="+", help="protocol names, e.g. in_the_wild")
    ap.add_argument("--model", default="xlsr300m", help="xlsr300m, wavlm_base_plus or a HF model id")
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--shard-size", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--augment", default=None, help="YAML with an `augment:` block")
    ap.add_argument("--copy", type=int, default=1, help="index of the augmented copy (sets the seed)")
    ap.add_argument("--limit", type=int, default=None, help="random subset, for a dry run")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    augment_cfg = load_yaml(args.augment).get("augment") if args.augment else None
    extractor = SSLExtractor(args.model, args.layers, get_device(args.device), fp16=not args.no_fp16)
    model_tag = args.model.replace("/", "_")
    for name in args.protocol:
        protocol = load_protocol(name, limit=args.limit)
        tag = name + (f"__aug{args.copy}" if augment_cfg else "") + (f"__limit{args.limit}" if args.limit else "")
        out = extract(protocol, extractor, embedding_dir(model_tag, tag), args.shard_size,
                      args.batch_size, args.workers, augment_cfg, seed=args.copy if augment_cfg else 0)
        print(f"[done] {out}")


if __name__ == "__main__":
    main()
