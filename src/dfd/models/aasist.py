"""AASIST and AASIST-L, using the official model code vendored in third_party/aasist.

The architecture numbers below are copied from the official config files, so the released
checkpoints load without changes. The model returns (embedding, logits); logits[:, 1] is the
bona fide score.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from ..utils import ROOT

AASIST_DIR = ROOT / "third_party" / "aasist"

ARCH = {
    "AASIST": {
        "architecture": "AASIST", "nb_samp": 64600, "first_conv": 128,
        "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
        "gat_dims": [64, 32], "pool_ratios": [0.5, 0.7, 0.5, 0.5],
        "temperatures": [2.0, 2.0, 100.0, 100.0],
    },
    "AASIST-L": {
        "architecture": "AASIST", "nb_samp": 64600, "first_conv": 128,
        "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]],
        "gat_dims": [24, 32], "pool_ratios": [0.4, 0.5, 0.7, 0.5],
        "temperatures": [2.0, 2.0, 100.0, 100.0],
    },
}

_module = None


def _official_module():
    global _module
    if _module is None:
        src = AASIST_DIR / "models" / "AASIST.py"
        if not src.exists():
            raise FileNotFoundError(f"{src} is missing: third_party/aasist must contain clovaai/aasist")
        spec = importlib.util.spec_from_file_location("aasist_official", src)
        _module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_module)
    return _module


def build_aasist(variant: str = "AASIST-L") -> torch.nn.Module:
    import copy

    return _official_module().Model(copy.deepcopy(ARCH[variant]))


def pretrained_path(variant: str) -> Path:
    return AASIST_DIR / "models" / "weights" / f"{variant}.pth"


def load_aasist(variant: str = "AASIST-L", checkpoint: str | Path | None = None,
                device: str | torch.device = "cpu") -> torch.nn.Module:
    """Load a model for scoring. checkpoint=None or 'pretrained' loads the released weights.

    Accepts both a bare state_dict (official format) and this project's training checkpoints.
    """
    model = build_aasist(variant)
    path = pretrained_path(variant) if checkpoint in (None, "pretrained") else Path(checkpoint)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    return model.to(device).eval()


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
