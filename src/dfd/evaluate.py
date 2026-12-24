"""Score test sets with an AASIST model (released checkpoint or one you trained).

Examples:
    python -m dfd.evaluate --system aasist_pretrained --variant AASIST --checkpoint pretrained
    python -m dfd.evaluate --system aasist_l_mine --variant AASIST-L \
        --checkpoint results/runs/aasist_l/final.pt --test asvspoof2019_la_eval in_the_wild
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .datasets import AudioDataset, make_loader
from .models.aasist import load_aasist
from .protocols import load_protocol
from .scoring import save_scores, scores_path, test_protocols
from .utils import get_device


@torch.inference_mode()
def score_aasist(model: torch.nn.Module, protocol: pd.DataFrame, device: torch.device,
                 batch_size: int = 16, num_workers: int = 4, desc: str = "score",
                 root=None, amp: bool = False) -> np.ndarray:
    """Bona fide score (logit of class 1) for every clip in the protocol, in protocol order.

    AASIST needs about 0.18 GB of GPU memory per clip even for scoring, so 16 clips per batch
    is the limit on a 6 GB card (measured on an RTX 4050: 48 clips/s; larger batches are slower).
    """
    model.eval()
    loader = make_loader(AudioDataset(protocol, train=False, root=root, threads=4), batch_size,
                         num_workers=num_workers)
    scores = np.zeros(len(protocol), dtype=np.float64)
    for x, _, idx in tqdm(loader, desc=desc, leave=False):
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            _, out = model(x.to(device, non_blocking=True))
        scores[idx.numpy()] = out[:, 1].float().cpu().numpy()
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--system", required=True, help="name used for the score folder")
    ap.add_argument("--variant", default="AASIST-L", choices=["AASIST", "AASIST-L"])
    ap.add_argument("--checkpoint", default="pretrained")
    ap.add_argument("--test", nargs="+", default=["all"], help="protocol names, or 'all'")
    ap.add_argument("--batch-size", type=int, default=16, help="16 is the most a 6 GB GPU can hold")
    ap.add_argument("--amp", action="store_true", help="mixed precision: faster, tiny score changes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="score a random subset (dry run)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = get_device(args.device)
    model = load_aasist(args.variant, args.checkpoint, device)
    for name in test_protocols(args.test):
        if scores_path(args.system, name).exists() and not args.overwrite:
            print(f"[skip] {args.system}/{name} already scored (use --overwrite to redo)")
            continue
        protocol = load_protocol(name, limit=args.limit)
        scores = score_aasist(model, protocol, device, args.batch_size, args.workers, desc=name, amp=args.amp)
        print(f"[done] {save_scores(protocol, scores, args.system, name)}")


if __name__ == "__main__":
    main()
