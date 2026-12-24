"""Shared helpers: project paths, config loading, seeding, device choice, run logging."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_DIR = ROOT / "data" / "protocols"
RESULTS_DIR = ROOT / "results"


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path) -> dict:
    """Load an experiment YAML. Relative paths inside it are relative to the project root."""
    cfg = load_yaml(path)
    cfg.setdefault("name", Path(path).stem)
    return cfg


def data_root() -> Path:
    """Folder that holds all audio.

    Order of precedence: the DFD_DATA_ROOT environment variable, then `data_root` in
    configs/paths.yaml, then data/raw inside the project.
    """
    env = os.environ.get("DFD_DATA_ROOT")
    if env:
        return Path(env)
    paths_file = ROOT / "configs" / "paths.yaml"
    if paths_file.exists():
        value = load_yaml(paths_file).get("data_root")
        if value:
            p = Path(value)
            return p if p.is_absolute() else ROOT / p
    return ROOT / "data" / "raw"


def project_path(p: str | Path) -> Path:
    """Resolve a path from a config: absolute stays, relative is taken from the project root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto"):
    import torch

    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(prefer)


def ffmpeg_exe() -> str:
    """Path to ffmpeg: a system install if present, otherwise the binary bundled by imageio-ffmpeg."""
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


class RunLogger:
    """Append-only JSONL log per run, mirrored to Weights & Biases when it is installed and enabled.

    The local file is the source of truth, so runs are traceable even without a wandb account.
    """

    def __init__(self, run_dir: str | Path, config: dict | None = None, use_wandb: bool = False):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "log.jsonl"
        if config is not None:
            with open(self.run_dir / "config.yaml", "w", encoding="utf-8") as f:
                yaml.safe_dump(config, f, sort_keys=False)
        self._wandb = None
        if use_wandb:
            try:
                import wandb

                self._wandb = wandb.init(
                    project="deepfake-voice-detection",
                    name=self.run_dir.name,
                    config=config,
                    resume="allow",
                    dir=str(self.run_dir),
                )
            except Exception as e:  # wandb is optional; never let it stop a run
                print(f"[log] wandb disabled ({type(e).__name__}: {e})")

    def log(self, **metrics: Any) -> None:
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **metrics}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if self._wandb is not None:
            self._wandb.log({k: v for k, v in metrics.items() if isinstance(v, (int, float))})

    def close(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()
