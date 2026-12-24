"""Turn every dataset's label file into one common CSV format.

Columns: utt_id, path, label, attack_id, dataset, split, speaker, condition
  - path is relative to the data root (see utils.data_root), with forward slashes
  - label is 'bonafide' or 'spoof'
  - attack_id is the generator (A01.., a TTS system name, a vocoder type) or '-' for real speech
  - condition is the channel or codec ('clean' when there is none)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import BONAFIDE, SPOOF
from .utils import PROTOCOL_DIR, data_root

COLUMNS = ["utt_id", "path", "label", "attack_id", "dataset", "split", "speaker", "condition"]

# Clip counts from the ASVspoof 2019 evaluation plan; scripts/check_data.py verifies them.
EXPECTED_COUNTS = {
    ("asvspoof2019_la", "train"): {"bonafide": 2580, "spoof": 22800},
    ("asvspoof2019_la", "dev"): {"bonafide": 2548, "spoof": 22296},
    ("asvspoof2019_la", "eval"): {"bonafide": 7355, "spoof": 63882},
    ("asvspoof2021_la", "eval"): {"bonafide": 14816, "spoof": 133360},
}


def _finish(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    if df["utt_id"].duplicated().any():
        raise ValueError("duplicate utt_id values in protocol")
    return df


def parse_asvspoof2019_la(la_dir: str | Path = "LA") -> pd.DataFrame:
    """ASVspoof 2019 LA. Protocol line: `LA_0079 LA_T_1138215 - A01 spoof`."""
    la_dir = Path(la_dir)
    root = data_root()
    files = {"train": "ASVspoof2019.LA.cm.train.trn.txt",
             "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
             "eval": "ASVspoof2019.LA.cm.eval.trl.txt"}
    rows = []
    for split, name in files.items():
        proto = root / la_dir / "ASVspoof2019_LA_cm_protocols" / name
        for line in proto.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            speaker, utt, _, attack, label = parts
            rows.append({
                "utt_id": utt,
                "path": (la_dir / f"ASVspoof2019_LA_{split}" / "flac" / f"{utt}.flac").as_posix(),
                "label": label, "attack_id": attack, "dataset": "asvspoof2019_la",
                "split": split, "speaker": speaker, "condition": "clean",
            })
    return _finish(rows)


def parse_asvspoof2021(track: str, audio_dir: str | Path | None = None,
                       keys_file: str | Path | None = None,
                       only_existing: bool = False) -> pd.DataFrame:
    """ASVspoof 2021 LA or DF eval, labelled from the separately downloaded keys.

    LA line: `LA_0009 LA_E_9332881 alaw ita_tx A07 spoof notrim eval`
    DF line: `LA_0023 DF_E_2000011 nocodec asvspoof A14 spoof notrim progress traditional_vocoder ...`
    Only rows whose subset column is 'eval' are kept, to match published numbers.
    Set only_existing=True when you downloaded just part of DF: rows without audio are dropped.
    """
    track = track.upper()
    assert track in {"LA", "DF"}
    root = data_root()
    audio_dir = Path(audio_dir or f"ASVspoof2021_{track}_eval")
    keys_file = Path(keys_file or audio_dir / "keys" / track / "CM" / "trial_metadata.txt")
    rows = []
    for line in (root / keys_file).read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 8 or p[7] != "eval":
            continue
        rel = audio_dir / "flac" / f"{p[1]}.flac"
        if only_existing and not (root / rel).exists():
            continue
        # For DF, column 8 is the vocoder family: more useful than the attack ID for breakdowns.
        attack = p[4] if track == "LA" else (p[8] if len(p) > 8 else p[4])
        rows.append({
            "utt_id": p[1], "path": rel.as_posix(), "label": p[5],
            "attack_id": attack if p[5] == "spoof" else "-",
            "dataset": f"asvspoof2021_{track.lower()}", "split": "eval",
            "speaker": p[0], "condition": "clean" if p[2] in {"none", "nocodec"} else p[2],
        })
    return _finish(rows)


def parse_in_the_wild(itw_dir: str | Path = "in_the_wild/release_in_the_wild") -> pd.DataFrame:
    """In-the-Wild. meta.csv has columns file, speaker, label ('bona-fide' or 'spoof')."""
    itw_dir = Path(itw_dir)
    meta = pd.read_csv(data_root() / itw_dir / "meta.csv")
    rows = []
    for file, speaker, label in zip(meta["file"], meta["speaker"], meta["label"]):
        label = "bonafide" if str(label).replace("-", "").lower() == "bonafide" else "spoof"
        rows.append({
            "utt_id": f"itw_{Path(str(file)).stem}", "path": (itw_dir / str(file)).as_posix(),
            "label": label, "attack_id": "-" if label == "bonafide" else "unknown",
            "dataset": "in_the_wild", "split": "eval", "speaker": str(speaker),
            "condition": "clean",
        })
    return _finish(rows)


def parse_manifest(manifest: str | Path, dataset: str, split: str = "eval") -> pd.DataFrame:
    """Generic CSV manifest with columns path, label and optionally utt_id, attack_id, speaker.

    Used for your own TTS test set (tts_generation/ writes this manifest) and for MLAAD subsets.
    Paths in the manifest are relative to the manifest's own folder.
    """
    manifest = data_root() / manifest
    base = manifest.parent.relative_to(data_root())
    meta = pd.read_csv(manifest)
    rows = []
    for i, r in meta.iterrows():
        rel = base / str(r["path"])
        label = str(r["label"])
        rows.append({
            "utt_id": str(r.get("utt_id") or f"{dataset}_{i:06d}"), "path": rel.as_posix(),
            "label": label,
            "attack_id": str(r.get("attack_id", "-")) if label == "spoof" else "-",
            "dataset": dataset, "split": split, "speaker": str(r.get("speaker", "-")),
            "condition": str(r.get("condition", "clean")),
        })
    return _finish(rows)


def save_protocol(df: pd.DataFrame, name: str) -> Path:
    PROTOCOL_DIR.mkdir(parents=True, exist_ok=True)
    out = PROTOCOL_DIR / f"{name}.csv"
    df[COLUMNS + [c for c in ("degrade",) if c in df.columns]].to_csv(out, index=False)
    return out


def load_protocol(name_or_path: str | Path, limit: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Load a unified protocol by name ('asvspoof2019_la_train') or by CSV path.

    `limit` keeps a random subset with the same class balance: use it for quick dry runs.
    """
    p = Path(name_or_path)
    if p.suffix != ".csv":
        p = PROTOCOL_DIR / f"{name_or_path}.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"Protocol {p} not found. Run `python scripts/prepare_protocols.py` after downloading "
            "the dataset (see data/README.md).")
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    if limit and limit < len(df):
        df = subsample(df, limit, seed)
    return df.reset_index(drop=True)


def subsample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Random subset of about n rows that keeps the bona fide / spoof ratio (at least 2 of each)."""
    frac = n / len(df)
    parts = []
    for _, g in df.groupby("label"):
        k = min(len(g), max(2, round(len(g) * frac)))
        parts.append(g.sample(n=k, random_state=seed))
    return pd.concat(parts).sort_index()


def numeric_labels(df: pd.DataFrame) -> np.ndarray:
    return np.where(df["label"].to_numpy() == "bonafide", BONAFIDE, SPOOF).astype(np.int64)
