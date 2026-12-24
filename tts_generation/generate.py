"""Synthesise the sentences in plan.csv with one TTS system. Run in the TTS environment.

    python tts_generation/generate.py --engine kokoro
    python tts_generation/generate.py --engine piper --piper-model path/to/en_US-lessac-medium.onnx
    python tts_generation/generate.py --engine xtts
    python tts_generation/generate.py --engine f5tts --limit 20      # try 20 clips first

Output: <data root>/own_tts/<engine>/<sent_id>.flac (16 kHz mono, loudness-normalised) and a line
in own_tts/generation_log.jsonl recording the engine version and settings for the datasheet.
Existing clips are skipped, so the command can be rerun after an interruption.

Ethics: only public research corpora are used as voices. Do not publish the generated audio.

Kokoro 0.9.4, Piper 1.9.2 and F5-TTS 1.2.0 were used for the results. The XTTS adapter follows
the documented API but was not run. Try --limit 5 first with a new engine or version.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, data_root, normalise  # noqa: E402


class Kokoro:
    """Kokoro-82M: small and fast, preset voices only. Cycles through several American voices."""
    package, cloning = "kokoro", False
    voices = ["af_heart", "af_bella", "af_nicole", "am_michael", "am_fenrir", "am_puck"]

    def __init__(self, args):
        from kokoro import KPipeline

        self.pipe = KPipeline(lang_code="a")

    def synth(self, row, i):
        chunks = [np.asarray(audio) for _, _, audio in self.pipe(row.text, voice=self.voices[i % len(self.voices)])]
        return np.concatenate(chunks), 24000


class Piper:
    """Piper: light VITS voices. Download a voice first: python -m piper.download_voices en_US-lessac-medium"""
    package, cloning = "piper-tts", False

    def __init__(self, args):
        if not args.piper_model:
            raise SystemExit("--piper-model path/to/voice.onnx is required for piper")
        self.model = args.piper_model

    def synth(self, row, i):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.wav"
            subprocess.run([sys.executable, "-m", "piper", "-m", self.model, "-f", str(out)],
                           input=row.text.encode("utf-8"), check=True, capture_output=True)
            return sf.read(str(out), dtype="float32")


class XTTS:
    """Coqui XTTS-v2: zero-shot voice cloning from the reference clip."""
    package, cloning = "coqui-tts", True

    def __init__(self, args):
        import torch
        from TTS.api import TTS

        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(
            "cuda" if torch.cuda.is_available() else "cpu")

    def synth(self, row, i):
        wav = self.tts.tts(text=row.text, speaker_wav=row.ref_wav, language="en")
        return np.asarray(wav, dtype=np.float32), 24000


class F5:
    """F5-TTS: zero-shot voice cloning from the reference clip and its transcript."""
    package, cloning = "f5-tts", True

    def __init__(self, args):
        import torch
        import torchaudio
        from f5_tts.api import F5TTS

        def load(path, *args, **kwargs):
            x, sr = sf.read(str(path), dtype="float32", always_2d=True)
            return torch.from_numpy(x.T), sr

        torchaudio.load = load  # the stock loader needs FFmpeg DLLs that Windows does not have
        self.f5 = F5TTS()

    def synth(self, row, i):
        wav, sr, _ = self.f5.infer(ref_file=row.ref_wav, ref_text=row.ref_text, gen_text=row.text,
                                  seed=i, show_info=lambda *_: None)
        return np.asarray(wav, dtype=np.float32), sr


ENGINES = {"kokoro": Kokoro, "piper": Piper, "xtts": XTTS, "f5tts": F5}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--engine", required=True, choices=sorted(ENGINES))
    ap.add_argument("--limit", type=int, default=None, help="only the first N sentences")
    ap.add_argument("--piper-model", default=None)
    args = ap.parse_args()

    out_root = data_root() / "own_tts"
    plan = pd.read_csv(out_root / "plan.csv")
    if args.limit:
        plan = plan.head(args.limit)
    engine = ENGINES[args.engine](args)
    out_dir = out_root / args.engine
    out_dir.mkdir(parents=True, exist_ok=True)

    done = failed = 0
    t0 = time.time()
    for i, row in enumerate(tqdm(plan.itertuples(), total=len(plan), desc=args.engine)):
        dst = out_dir / f"{row.sent_id}.flac"
        if dst.exists():
            continue
        try:
            wav, sr = engine.synth(row, i)
            y = normalise(np.asarray(wav, dtype=np.float32), sr)
            if len(y) < SR // 2 or not np.all(np.isfinite(y)):
                raise ValueError("output too short or not finite")
            sf.write(str(dst), y, SR, subtype="PCM_16")
            done += 1
        except Exception as e:  # one bad sentence must not stop a long job
            failed += 1
            print(f"[failed] {row.sent_id}: {type(e).__name__}: {e}")
    try:
        version = metadata.version(engine.package)
    except metadata.PackageNotFoundError:
        version = "unknown"
    log = {"date": time.strftime("%Y-%m-%d"), "engine": args.engine, "package": engine.package,
           "version": version, "voice_cloning": engine.cloning, "new_clips": done, "failed": failed,
           "total_clips": len(list(out_dir.glob("*.flac"))), "minutes": round((time.time() - t0) / 60, 1)}
    with open(out_root / "generation_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(log) + "\n")
    print(log)
    print("Next: listen to 50 random clips, then run tts_generation/build_manifest.py")


if __name__ == "__main__":
    main()
