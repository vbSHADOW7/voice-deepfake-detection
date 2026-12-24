"""Train AASIST / AASIST-L from scratch on ASVspoof 2019 LA (the reproduction run).

Follows the official recipe: Adam, cosine learning-rate decay per step, class-weighted
cross-entropy, model selection on dev EER, and weight averaging (SWA) over the epochs that
improved dev EER.

Safe to interrupt: a checkpoint is written after every epoch and the same command resumes.

    python -m dfd.train_aasist --config configs/aasist_l.yaml
    python -m dfd.train_aasist --config configs/aasist_l.yaml --dry-run   # 2 minutes, tiny subset
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, update_bn
from tqdm import tqdm

from .augment import build_augmenter
from .datasets import AudioDataset, make_loader
from .evaluate import score_aasist
from .metrics import compute_eer
from .models.aasist import build_aasist, count_parameters
from .protocols import load_protocol
from .utils import RESULTS_DIR, RunLogger, get_device, load_config, set_seed

DEFAULTS = {
    "variant": "AASIST-L", "train": "asvspoof2019_la_train", "dev": "asvspoof2019_la_dev",
    "epochs": 100, "batch_size": 24, "accum_steps": 1, "eval_batch_size": 16,
    "lr": 1e-4, "lr_min": 5e-6, "weight_decay": 1e-4,
    "class_weights": [0.1, 0.9],  # [spoof, bona fide], as in the official code
    "freq_aug": False, "amp": False, "swa": True, "num_workers": 6, "seed": 1234,
    "augment": None, "wandb": False,
}


def _save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-write never corrupts the checkpoint


def _dev_eer(model, dev, device, cfg) -> float:
    scores = score_aasist(model, dev, device, cfg["eval_batch_size"], cfg["num_workers"], desc="dev",
                          root=cfg.get("data_root"), amp=cfg["amp"])
    is_bona = (dev["label"] == "bonafide").to_numpy()
    return 100 * compute_eer(scores[is_bona], scores[~is_bona])[0]


def train(cfg: dict, limit: int | None = None, run_dir: Path | None = None,
          resume: bool = True) -> Path:
    cfg = {**DEFAULTS, **cfg}
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    run_dir = Path(run_dir or RESULTS_DIR / "runs" / cfg["name"])
    logger = RunLogger(run_dir, cfg, use_wandb=cfg["wandb"])

    train_df = load_protocol(cfg["train"], limit=limit)
    dev_df = load_protocol(cfg["dev"], limit=limit)
    root = cfg.get("data_root")
    train_set = AudioDataset(train_df, train=True, augment=build_augmenter(cfg["augment"]),
                             seed=cfg["seed"], root=root)
    loader = make_loader(train_set, cfg["batch_size"], shuffle=True,
                         num_workers=cfg["num_workers"], drop_last=True)
    if len(loader) == 0:
        raise ValueError("training set is smaller than one batch")

    model = build_aasist(cfg["variant"]).to(device)
    print(f"{cfg['variant']}: {count_parameters(model):,} parameters on {device}; "
          f"{len(train_df):,} train / {len(dev_df):,} dev clips")
    optim = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    accum = max(int(cfg["accum_steps"]), 1)  # gradient accumulation: effective batch = batch_size * accum
    steps_per_epoch = len(loader) // accum
    if steps_per_epoch == 0:
        raise ValueError("training set is smaller than batch_size * accum_steps")
    total_steps = cfg["epochs"] * steps_per_epoch
    floor = cfg["lr_min"] / cfg["lr"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: floor + 0.5 * (1 - floor) * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cfg["class_weights"], device=device))
    scaler = torch.amp.GradScaler(enabled=cfg["amp"] and device.type == "cuda")
    swa = AveragedModel(model) if cfg["swa"] else None

    start_epoch, best_eer, n_swa = 0, float("inf"), 0
    last = run_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if swa is not None and ck.get("swa"):
            swa.load_state_dict(ck["swa"])
        start_epoch, best_eer, n_swa = ck["epoch"] + 1, ck["best_eer"], ck["n_swa"]
        print(f"Resuming from epoch {start_epoch} (best dev EER so far {best_eer:.3f}%)")

    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        bar = tqdm(loader, desc=f"epoch {epoch + 1}/{cfg['epochs']}", leave=False)
        optim.zero_grad(set_to_none=True)
        for step, (x, y, _) in enumerate(bar):
            if step >= steps_per_epoch * accum:  # leftover batches that cannot fill an update
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                _, out = model(x, Freq_aug=cfg["freq_aug"])
                loss = criterion(out.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError("loss is NaN/inf; if amp is on, set `amp: false` and resume")
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                sched.step()
            running += loss.item() * len(y)
            seen += len(y)
            bar.set_postfix(loss=f"{running / seen:.4f}")

        dev_eer = _dev_eer(model, dev_df, device, cfg)
        improved = dev_eer < best_eer
        if improved:
            best_eer = dev_eer
            _save({"model": model.state_dict(), "epoch": epoch, "dev_eer": dev_eer,
                   "variant": cfg["variant"]}, run_dir / "best.pt")
            if swa is not None:
                swa.update_parameters(model)
                n_swa += 1
        _save({"model": model.state_dict(), "optim": optim.state_dict(), "sched": sched.state_dict(),
               "scaler": scaler.state_dict(), "swa": swa.state_dict() if swa is not None else None,
               "epoch": epoch, "best_eer": best_eer, "n_swa": n_swa, "variant": cfg["variant"]}, last)
        logger.log(epoch=epoch + 1, train_loss=running / seen, dev_eer=dev_eer, best_dev_eer=best_eer,
                   lr=sched.get_last_lr()[0], minutes=(time.time() - t0) / 60)
        print(f"epoch {epoch + 1:3d}  loss {running / seen:.4f}  dev EER {dev_eer:.3f}%"
              f"{'  *best*' if improved else ''}  ({(time.time() - t0) / 60:.1f} min)")

    # Final model: SWA average or the single best epoch, whichever is better on dev.
    final = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    final["source"] = "best_epoch"
    if swa is not None and n_swa > 1:
        update_bn(loader, swa, device=device)
        swa_eer = _dev_eer(swa.module, dev_df, device, cfg)
        logger.log(swa_dev_eer=swa_eer, n_swa=n_swa)
        print(f"SWA over {n_swa} epochs: dev EER {swa_eer:.3f}% (best single epoch {best_eer:.3f}%)")
        if swa_eer < best_eer:
            final = {"model": swa.module.state_dict(), "dev_eer": swa_eer, "variant": cfg["variant"],
                     "source": "swa"}
    _save(final, run_dir / "final.pt")
    logger.log(final_dev_eer=final["dev_eer"], final_source=final["source"])
    logger.close()
    print(f"Final model ({final['source']}, dev EER {final['dev_eer']:.3f}%): {run_dir / 'final.pt'}")
    return run_dir / "final.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="use a random subset of N clips")
    ap.add_argument("--epochs", type=int, default=None, help="override the config")
    ap.add_argument("--dry-run", action="store_true",
                    help="1 epoch on 200 clips into results/runs/<name>__dryrun, to test the pipeline")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_dir = None
    if args.dry_run:
        cfg.update(epochs=1, swa=False, wandb=False)
        args.limit = args.limit or 200
        run_dir = RESULTS_DIR / "runs" / f"{cfg['name']}__dryrun"
    if args.epochs:
        cfg["epochs"] = args.epochs
    train(cfg, limit=args.limit, run_dir=run_dir, resume=not args.dry_run)


if __name__ == "__main__":
    main()
