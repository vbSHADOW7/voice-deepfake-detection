"""Collect the real and generated clips into own_tts/manifest.csv.

    python tts_generation/build_manifest.py
    python tts_generation/build_manifest.py --spot-check 50   # also lists 50 random clips per system to listen to

Then, in the detection environment:  python scripts/prepare_protocols.py own_tts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import data_root  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--spot-check", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = data_root() / "own_tts"
    plan = pd.read_csv(root / "plan.csv").set_index("sent_id")

    rows = []
    for f in sorted((root / "bonafide").glob("*.flac")):
        rows.append({"utt_id": f"real_{f.stem}", "path": f"bonafide/{f.name}", "label": "bonafide",
                     "attack_id": "-", "speaker": f.stem.split("_")[0]})
    systems = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name != "bonafide")
    for system in systems:
        for f in sorted((root / system).glob("*.flac")):
            speaker = plan.loc[f.stem, "speaker"] if f.stem in plan.index else "-"
            rows.append({"utt_id": f"{system}_{f.stem}", "path": f"{system}/{f.name}",
                         "label": "spoof", "attack_id": system, "speaker": str(speaker)})
    df = pd.DataFrame(rows)
    df.to_csv(root / "manifest.csv", index=False)
    print(df.groupby(["label", "attack_id"]).size().to_string())
    n_real, n_fake = (df["label"] == "bonafide").sum(), (df["label"] == "spoof").sum()
    print(f"\n{n_real} real and {n_fake} generated clips -> {root / 'manifest.csv'}")
    if systems and n_real < n_fake / len(systems):
        print("Note: fewer real clips than clips per system; consider adding more real speech.")
    if args.spot_check:
        picks = pd.concat([g.sample(min(args.spot_check, len(g)), random_state=args.seed)
                           for _, g in df[df["label"] == "spoof"].groupby("attack_id")])
        picks[["attack_id", "path"]].to_csv(root / "spot_check.csv", index=False)
        print(f"Listen to the clips listed in {root / 'spot_check.csv'} and delete broken ones.")


if __name__ == "__main__":
    main()
