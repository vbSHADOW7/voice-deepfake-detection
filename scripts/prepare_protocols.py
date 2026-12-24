"""Build the unified protocol CSVs in data/protocols/ from each dataset's own label files.

Run it after downloading a dataset (see data/README.md for where each one goes):

    python scripts/prepare_protocols.py asvspoof2019_la
    python scripts/prepare_protocols.py asvspoof2021_la
    python scripts/prepare_protocols.py asvspoof2021_df --only-existing   # if you have 1 of 4 parts
    python scripts/prepare_protocols.py in_the_wild
    python scripts/prepare_protocols.py own_tts
    python scripts/prepare_protocols.py manifest --manifest some/folder/manifest.csv --name my_set
"""

from __future__ import annotations

import argparse

from dfd import protocols as P


def _report(name: str, df) -> None:
    counts = df["label"].value_counts().to_dict()
    print(f"  {name}: {len(df):,} clips {counts} -> {P.save_protocol(df, name)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dataset", choices=["asvspoof2019_la", "asvspoof2021_la", "asvspoof2021_df",
                                        "in_the_wild", "own_tts", "manifest"])
    ap.add_argument("--dir", default=None, help="dataset folder inside the data root, if not the default")
    ap.add_argument("--only-existing", action="store_true",
                    help="ASVspoof 2021: keep only clips whose audio file is present")
    ap.add_argument("--manifest", default=None, help="manifest CSV path inside the data root")
    ap.add_argument("--name", default=None, help="protocol name for a manifest")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--subset", type=int, default=None,
                    help="in_the_wild: also save a random subset of N clips, e.g. 10000 -> in_the_wild_10k")
    args = ap.parse_args()

    if args.dataset == "asvspoof2019_la":
        df = P.parse_asvspoof2019_la(args.dir or "LA")
        for split in ("train", "dev", "eval"):
            part = df[df["split"] == split]
            _report(f"asvspoof2019_la_{split}", part)
            expected = P.EXPECTED_COUNTS[("asvspoof2019_la", split)]
            got = part["label"].value_counts().to_dict()
            print("    counts match the evaluation plan" if got == expected
                  else f"    WARNING: expected {expected}")
    elif args.dataset in ("asvspoof2021_la", "asvspoof2021_df"):
        track = args.dataset[-2:]
        df = P.parse_asvspoof2021(track, args.dir, only_existing=args.only_existing)
        _report(f"{args.dataset}_eval", df)
        if args.only_existing:
            print("    report this as 'a subset of the eval set' with the clip count above")
    elif args.dataset == "in_the_wild":
        df = P.parse_in_the_wild(args.dir or "in_the_wild/release_in_the_wild").reset_index(drop=True)
        _report("in_the_wild", df)
        if args.subset:
            part = df.sample(args.subset, random_state=0).sort_index().reset_index(drop=True)
            _report(f"in_the_wild_{args.subset // 1000}k", part)
    elif args.dataset == "own_tts":
        _report("own_tts", P.parse_manifest(args.manifest or "own_tts/manifest.csv", "own_tts"))
    else:
        if not (args.manifest and args.name):
            ap.error("manifest needs --manifest and --name")
        _report(args.name, P.parse_manifest(args.manifest, args.name, args.split))


if __name__ == "__main__":
    main()
