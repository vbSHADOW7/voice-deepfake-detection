"""Create degraded versions of a test set: MP3, Opus, AAC, telephone band, noise.

By default this writes only new protocol files (<protocol>__<condition>.csv). The degradation
is then applied on the fly when a model scores the clip, which is deterministic and needs no
extra disk space. Add --materialize to also write the degraded audio, for listening checks or
to copy elsewhere.

    python degrade/make_degraded.py --protocol in_the_wild own_tts
    python degrade/make_degraded.py --protocol own_tts --conditions mp3_64k tel_8k --materialize

Conditions: mp3_64k, opus_16k, aac_32k (never used in training augmentation), tel_8k, noise_15db
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from dfd.audio import save_audio
from dfd.degrade import TEST_CONDITIONS, degrade_many, load_eval_clip
from dfd.protocols import load_protocol, save_protocol
from dfd.utils import data_root

BATCH = 25


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--protocol", nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", default=sorted(TEST_CONDITIONS))
    ap.add_argument("--materialize", action="store_true", help="write degraded FLAC files too")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    root = data_root()

    for name in args.protocol:
        base = load_protocol(name)
        for cond in args.conditions:
            if cond not in TEST_CONDITIONS:
                ap.error(f"unknown condition {cond}; choose from {sorted(TEST_CONDITIONS)}")
            df = base.copy()
            df["utt_id"] = df["utt_id"] + f"__{cond}"
            df["condition"] = cond
            if args.materialize:
                out_rel = [f"degraded/{name}/{cond}/{u}.flac" for u in base["utt_id"]]

                def work(start: int) -> None:
                    todo = [i for i in range(start, min(start + BATCH, len(base)))
                            if not (root / out_rel[i]).exists()]
                    if not todo:
                        return
                    clips = [load_eval_clip(root / base["path"][i]) for i in todo]
                    for i, y in zip(todo, degrade_many(clips, cond, [base["utt_id"][i] for i in todo])):
                        dst = root / out_rel[i]
                        tmp = dst.with_suffix(".part.flac")  # an interrupted run leaves no half files
                        save_audio(tmp, y)
                        tmp.replace(dst)

                with ThreadPoolExecutor(args.workers) as pool:
                    starts = range(0, len(base), BATCH)
                    list(tqdm(pool.map(work, starts), total=len(starts), desc=f"{name} {cond}"))
                df["path"] = out_rel
            else:
                df["degrade"] = cond
            print(f"{name} + {cond}: {len(df):,} clips -> {save_protocol(df, f'{name}__{cond}')}")


if __name__ == "__main__":
    main()
