"""Transcribe every generated clip and set aside the ones that do not say their sentence.

    python tts_generation/check_words.py

A small speech recogniser (Whisper tiny.en) transcribes each clip. Clips with more than half of
the words wrong are moved to own_tts_rejected/. Run this before scoring any detector, so the
choice of clips cannot depend on the results. Word error rates go to own_tts/word_check.csv.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, data_root  # noqa: E402

MODEL = "openai/whisper-tiny.en"
MAX_WER = 0.5


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z ]", "", text.lower().replace("-", " ")).split()


def word_errors(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        diag, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (r != h))
    return row[-1]


@torch.inference_mode()
def main() -> None:
    root = data_root() / "own_tts"
    text = pd.read_csv(root / "plan.csv").set_index("sent_id")["text"]
    files = sorted(f for f in root.glob("*/*.flac") if f.parent.name != "bonafide")
    files.sort(key=lambda f: sf.info(str(f)).frames)
    processor = WhisperProcessor.from_pretrained(MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL).eval()

    rows = []
    for i in tqdm(range(0, len(files), 12)):
        batch = files[i:i + 12]
        audio = [sf.read(str(f), dtype="float32")[0] for f in batch]
        feats = processor(audio, sampling_rate=SR, return_tensors="pt").input_features
        heard = processor.batch_decode(model.generate(feats, max_new_tokens=100), skip_special_tokens=True)
        for f, hyp in zip(batch, heard):
            ref = words(text[f.stem])
            rows.append({"system": f.parent.name, "sent_id": f.stem, "words": len(ref),
                         "errors": word_errors(ref, words(hyp)), "text": text[f.stem], "heard": hyp.strip()})
    df = pd.DataFrame(rows)
    df["rejected"] = df["errors"] > MAX_WER * df["words"]
    df.sort_values(["system", "sent_id"]).to_csv(root / "word_check.csv", index=False)
    for r in df[df["rejected"]].itertuples():
        dst = root.parent / "own_tts_rejected" / r.system / f"{r.sent_id}.flac"
        dst.parent.mkdir(parents=True, exist_ok=True)
        (root / r.system / dst.name).replace(dst)
    total = df.groupby("system")[["words", "errors", "rejected"]].sum()
    total["wer_%"] = (100 * total["errors"] / total["words"]).round(1)
    print(total.to_string())


if __name__ == "__main__":
    main()
