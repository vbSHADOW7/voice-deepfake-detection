"""Test fixtures: a tiny synthetic dataset laid out exactly like ASVspoof 2019 LA.

No real data is needed. 'Real' clips are harmonic tones with noise; 'spoofed' clips add a strong
6 kHz component, so even small models can separate them and the whole pipeline can be exercised.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

SR = 16000


def toy_clip(rng: np.random.Generator, spoof: bool, seconds: float = 1.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    f0 = rng.uniform(100, 220)
    x = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6)) / k for k in range(1, 6))
    x = x * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) + 0.05 * rng.standard_normal(len(t))
    if spoof:
        x = x + 1.5 * np.sin(2 * np.pi * 6000 * t)
    return (0.3 * x / np.max(np.abs(x))).astype(np.float32)


@pytest.fixture(scope="session")
def toy_root(tmp_path_factory):
    """Data root holding a miniature LA/ folder: 24 train, 16 dev and 16 eval clips."""
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    proto_dir = root / "LA" / "ASVspoof2019_LA_cm_protocols"
    proto_dir.mkdir(parents=True)
    names = {"train": ("T", "trn", 24), "dev": ("D", "trl", 16), "eval": ("E", "trl", 16)}
    for split, (letter, kind, n) in names.items():
        audio_dir = root / "LA" / f"ASVspoof2019_LA_{split}" / "flac"
        audio_dir.mkdir(parents=True)
        lines = []
        for i in range(n):
            spoof = i % 2 == 1
            utt = f"LA_{letter}_{1000000 + i}"
            sf.write(str(audio_dir / f"{utt}.flac"), toy_clip(rng, spoof), SR, subtype="PCM_16")
            attack = f"A{1 + i % 4:02d}" if spoof else "-"
            lines.append(f"LA_{i % 4:04d} {utt} - {attack} {'spoof' if spoof else 'bonafide'}")
        (proto_dir / f"ASVspoof2019.LA.cm.{split}.{kind}.txt").write_text("\n".join(lines) + "\n")
    return root


@pytest.fixture()
def project(toy_root, tmp_path, monkeypatch):
    """Point the package at the toy data and at temporary protocol/result folders."""
    import dfd.extract_embeddings as ee
    import dfd.protocols as protocols
    import dfd.scoring as scoring
    import dfd.utils as utils
    from dfd import baseline_lfcc, report, train_aasist, train_backend

    monkeypatch.setenv("DFD_DATA_ROOT", str(toy_root))
    proto, results, emb = tmp_path / "protocols", tmp_path / "results", tmp_path / "embeddings"
    for mod in (utils, protocols, scoring):
        monkeypatch.setattr(mod, "PROTOCOL_DIR", proto, raising=False)
    for mod in (utils, scoring, report, train_aasist, train_backend, baseline_lfcc):
        monkeypatch.setattr(mod, "RESULTS_DIR", results, raising=False)
    monkeypatch.setattr(scoring, "SCORES_DIR", results / "scores")
    monkeypatch.setattr(report, "SCORES_DIR", results / "scores")
    monkeypatch.setattr(ee, "EMB_DIR", emb)
    monkeypatch.setattr(train_backend, "EMB_DIR", emb)

    df = protocols.parse_asvspoof2019_la("LA")
    for split in ("train", "dev", "eval"):
        protocols.save_protocol(df[df["split"] == split], f"asvspoof2019_la_{split}")
    return {"root": toy_root, "protocols": proto, "results": results, "embeddings": emb}
