"""Check every prepared protocol: class counts, missing files, and that audio really loads.

    python scripts/check_data.py            # quick: tests 20 random files per protocol
    python scripts/check_data.py --full     # checks that every file exists (slower)
"""

from __future__ import annotations

import argparse

from dfd.audio import load_audio
from dfd.protocols import EXPECTED_COUNTS, load_protocol
from dfd.utils import PROTOCOL_DIR, data_root


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    root = data_root()
    print(f"Data root: {root}\n")
    files = sorted(PROTOCOL_DIR.glob("*.csv"))
    if not files:
        print("No protocols yet. Download a dataset, then run scripts/prepare_protocols.py.")
        return
    problems = 0
    for f in files:
        df = load_protocol(f)
        counts = df["label"].value_counts().to_dict()
        line = f"{f.stem}: {len(df):,} clips, {counts}"
        key = (df["dataset"].iloc[0], df["split"].iloc[0])
        if key in EXPECTED_COUNTS and "degrade" not in df:
            ok = counts == EXPECTED_COUNTS[key]
            line += "  [counts OK]" if ok else f"  [COUNT MISMATCH, expected {EXPECTED_COUNTS[key]}]"
            problems += not ok
        sample = df if args.full else df.sample(min(20, len(df)), random_state=0)
        missing = [p for p in sample["path"] if not (root / p).exists()]
        if missing:
            problems += 1
            line += f"  [{len(missing)} of {len(sample)} checked files MISSING, e.g. {missing[0]}]"
        else:
            x = load_audio(root / sample["path"].iloc[0])
            line += f"  [audio OK, first clip {len(x) / 16000:.1f} s]"
        print(line)
    print("\nAll good." if not problems else f"\n{problems} problem(s) found.")


if __name__ == "__main__":
    main()
