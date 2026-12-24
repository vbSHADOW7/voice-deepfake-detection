"""Choose speakers, sentences and real clips for the own test set from LibriTTS.

LibriTTS is used instead of VCTK on purpose: ASVspoof 2019 is built from VCTK, so VCTK real
speech would be in-domain for the detector and would make the results look better than they are.

Download one small LibriTTS subset first (test-clean, about 1.2 GB, https://www.openslr.org/60/)
and unpack it to <data root>/LibriTTS/test-clean. Then:

    python tts_generation/prepare_sources.py --n-sentences 400 --n-speakers 20 --n-bonafide 2000

Writes into <data root>/own_tts/:
    plan.csv        sent_id, text, speaker, ref_wav, ref_text   (what each TTS system must say)
    bonafide/*.flac real clips, 16 kHz mono, loudness-normalised
Real clips, reference clips and synthesised sentences never share an utterance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import data_root, normalise_to_file  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--libritts", default="LibriTTS/test-clean", help="folder inside the data root")
    ap.add_argument("--n-sentences", type=int, default=400)
    ap.add_argument("--n-speakers", type=int, default=20)
    ap.add_argument("--n-bonafide", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    src, out = data_root() / args.libritts, data_root() / "own_tts"

    rows = []
    for wav in sorted(src.rglob("*.wav")):
        txt = wav.with_suffix(".normalized.txt")
        if not txt.exists():
            continue
        info = sf.info(str(wav))
        text = txt.read_text(encoding="utf-8").strip()
        rows.append({"wav": wav, "speaker": wav.name.split("_")[0], "text": text,
                     "seconds": info.frames / info.samplerate, "words": len(text.split())})
    utts = pd.DataFrame(rows)
    if utts.empty:
        raise SystemExit(f"No LibriTTS utterances found under {src}")

    speakers = utts.groupby("speaker").size().sort_values(ascending=False)
    speakers = sorted(rng.choice(speakers.index[:max(args.n_speakers * 2, args.n_speakers)],
                                 args.n_speakers, replace=False))
    utts = utts[utts["speaker"].isin(speakers)].reset_index(drop=True)
    used: set[int] = set()

    # One clean 5 to 12 s reference clip per speaker, for the voice-cloning systems.
    refs = {}
    for spk, g in utts.groupby("speaker"):
        cand = g[(g["seconds"] >= 5) & (g["seconds"] <= 12)]
        pick = (cand if len(cand) else g).sample(1, random_state=args.seed).iloc[0]
        refs[spk] = pick
        used.add(pick.name)

    # Sentences to synthesise: medium length, spread across speakers.
    pool = utts[(utts["words"] >= 6) & (utts["words"] <= 25) & ~utts.index.isin(used)]
    sent = pool.sample(min(args.n_sentences, len(pool)), random_state=args.seed)
    used.update(sent.index)
    plan = pd.DataFrame({
        "sent_id": [f"s{i:04d}" for i in range(len(sent))], "text": sent["text"].to_numpy(),
        "speaker": sent["speaker"].to_numpy(),
        "ref_wav": [str(refs[s]["wav"]) for s in sent["speaker"]],
        "ref_text": [refs[s]["text"] for s in sent["speaker"]],
    })
    out.mkdir(parents=True, exist_ok=True)
    plan.to_csv(out / "plan.csv", index=False)

    # Real clips: other utterances from the same speakers, about 2 to 12 s like the fakes.
    real = utts[~utts.index.isin(used) & (utts["seconds"] >= 2) & (utts["seconds"] <= 12)]
    real = real.sample(min(args.n_bonafide, len(real)), random_state=args.seed)
    for _, r in real.iterrows():
        normalise_to_file(r["wav"], out / "bonafide" / f"{r['wav'].stem}.flac")
    print(f"{len(plan)} sentences from {len(speakers)} speakers -> {out / 'plan.csv'}")
    print(f"{len(real)} real clips -> {out / 'bonafide'}")
    if len(real) < args.n_bonafide:
        print("Fewer real clips than requested: add another LibriTTS subset (e.g. dev-clean).")


if __name__ == "__main__":
    main()
