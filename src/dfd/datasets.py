"""One PyTorch Dataset for every corpus, driven by the unified protocol CSVs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from . import N_SAMPLES, SAMPLE_RATE
from .audio import fix_length, load_audio
from .degrade import load_eval_clip
from .protocols import numeric_labels
from .utils import data_root

Augmenter = Callable[[np.ndarray, np.random.Generator], np.ndarray]


class AudioDataset(Dataset):
    """Returns (waveform [n_samples], label, row index). Label 1 = bona fide, 0 = spoof.

    train=True takes a random 4 s window and applies `augment` (if given) to the raw waveform;
    train=False always takes the first 4 s so scores are reproducible. If the protocol has a
    `degrade` column (written by degrade/make_degraded.py), that codec or noise condition is
    applied on the fly, so degraded test sets cost no disk space.

    threads > 0 loads the clips of a batch in parallel threads. Codec work mostly waits for
    ffmpeg, so this is far faster than more worker processes and needs little memory. Random
    choices are then seeded per clip, so use it for single passes (feature extraction, scoring),
    not for multi-epoch training.
    """

    def __init__(self, protocol: pd.DataFrame, train: bool = False, augment: Augmenter | None = None,
                 n_samples: int = N_SAMPLES, root: str | Path | None = None, seed: int = 0,
                 threads: int = 0):
        self.df = protocol.reset_index(drop=True)
        self.paths = self.df["path"].tolist()
        self.labels = numeric_labels(self.df)
        self.utt_ids = self.df["utt_id"].tolist()
        self.degrade = self.df["degrade"].tolist() if "degrade" in self.df else None
        self.train = train
        self.augment = augment
        self.n_samples = n_samples
        self.root = Path(root) if root else data_root()
        self.seed = seed
        self.threads = threads
        self._rng: np.random.Generator | None = None
        self._pool: ThreadPoolExecutor | None = None

    def __len__(self) -> int:
        return len(self.paths)

    def _get_rng(self) -> np.random.Generator:
        # Created lazily so each DataLoader worker gets its own stream.
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            worker = info.id if info else 0
            self._rng = np.random.default_rng([self.seed, worker, int(torch.initial_seed()) % 2**31])
        return self._rng

    def __getitem__(self, i: int):
        return self._load(i, self._get_rng() if self.train else None)

    def __getitems__(self, idx: list[int]) -> list:
        """Batched fetch, called by the DataLoader."""
        if not self.threads:
            return [self[i] for i in idx]
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.threads)
        return list(self._pool.map(
            lambda i: self._load(i, np.random.default_rng([self.seed, i]) if self.train else None), idx))

    def _load(self, i: int, rng: np.random.Generator | None):
        if not self.train:
            cond = self.degrade[i] if self.degrade else ""
            x = load_eval_clip(self.root / self.paths[i], cond, self.utt_ids[i])
            return torch.from_numpy(x), int(self.labels[i]), i
        x = load_audio(self.root / self.paths[i], SAMPLE_RATE)
        x = fix_length(x, self.n_samples, random_crop=True, rng=rng)
        if self.augment is not None:
            x = fix_length(np.asarray(self.augment(x, rng), dtype=np.float32), self.n_samples)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), int(self.labels[i]), i


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool = False, num_workers: int = 4,
                drop_last: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      drop_last=drop_last, pin_memory=torch.cuda.is_available(),
                      persistent_workers=num_workers > 0)
