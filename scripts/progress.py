"""Live progress of the whole project run. Read-only, so it cannot disturb the jobs.

    python scripts/progress.py          # refreshes every 3 s, Ctrl+C closes the viewer only
    python scripts/progress.py --once   # print once
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS, SCORES, EMB = ROOT / "results/logs", ROOT / "results/scores", ROOT / "data/embeddings"
CONDITIONS = ("aac_32k", "mp3_64k", "noise_15db", "opus_16k", "tel_8k")
SUBSET = "in_the_wild_10k"
N_2021, N_AUG, N_HARD = 148176, 25380, 10000


def tail(name: str) -> str:
    try:
        with open(LOGS / name, "rb") as f:
            f.seek(max(f.seek(0, 2) - 4000, 0))
            return f.read().decode("utf-8", "ignore")
    except OSError:
        return ""


def log_fraction(name: str) -> float:
    """Progress from the last 'NN%' in a job's log. A line with [done] or OK means finished."""
    text = tail(name)
    if "[all done]" in text or "CHECKSUM OK" in text:
        return 1.0
    found = re.findall(r"(\d+)%", text)
    return min(int(found[-1]) / 100, 0.99) if found else 0.0


def features(model: str, sets: dict[str, int], log: str) -> float:
    """Saved shards, plus the shard that is being worked on."""
    done, total = 0.0, sum(sets.values())
    for name, n in sets.items():
        done += sum(min(5000, n - int(f.stem[6:]) * 5000) for f in (EMB / model / name).glob("shard_?????.npz"))
    if done < total and (now := re.findall(r"(\d+)/(\d+) \[", tail(log))):
        done += min(int(now[-1][0]) * 16, 4900)
    return min(done / total, 1.0)


def scored(pattern: str, sets: list[str], expected: int) -> float:
    n = sum((d / f"{s}.csv").exists() for d in SCORES.glob(pattern) for s in sets)
    return min(n / expected, 1.0)


def aasist(sets: list[str], log: str) -> float:
    n = sum((SCORES / "aasist_pretrained" / f"{s}.csv").exists() for s in sets)
    part = 0.0
    if n < len(sets) and (now := re.findall(r"(\d+)%", tail(log))):
        part = min(int(now[-1]) / 100, 0.99)
    return min((n + part) / len(sets), 1.0)


def own_voices() -> float:
    """300 clips from each of 3 generators, then the scores."""
    if scored("aasist_pretrained", ["own_tts"], 1):
        return 1.0
    clips = len(list((ROOT / "data/raw/own_tts").glob("[!b]*/*.flac")))
    return 0.8 * min(clips / 900, 1.0)


def degraded() -> float:
    """The log restarts at 0% for each of the five conditions."""
    n = sum((ROOT / "data/protocols" / f"{SUBSET}__{c}.csv").exists() for c in CONDITIONS)
    return 1.0 if n == 5 else (n + log_fraction("degrade.log") % 1) / 5


def stages() -> list[tuple[str, float, float]]:
    """(label, planned minutes, fraction done)"""
    aug = {f"asvspoof2019_la_train__aug{k}": N_AUG for k in (1, 2)}
    s21, hard = {"asvspoof2021_la_eval": N_2021}, {f"{SUBSET}__{c}": N_HARD for c in CONDITIONS}
    return [
        ("1 Download ASVspoof 2021", 30, log_fraction("download_2021.log")),
        ("1 Altered training clips", 25, features("xlsr300m", aug, tail_name("aug2.log", "aug1.log"))),
        ("1 Train new models (E3, E4)", 12, scored("e[34]_*", ["in_the_wild"], 6)),
        ("2 Unpack ASVspoof 2021", 12, log_fraction("unpack_2021.log")),
        ("2 ASVspoof 2021: XLS-R", 31, features("xlsr300m", s21, "xlsr_2021.log")),
        ("2 ASVspoof 2021: WavLM", 20, features("wavlm_base_plus", s21, "wavlm_2021.log")),
        ("2 ASVspoof 2021: AASIST", 38, aasist(["asvspoof2021_la_eval"], "aasist_2021.log")),
        ("3 Make harder conditions", 25, degraded()),
        ("3 Harder: XLS-R", 11, features("xlsr300m", hard, "xlsr_hard.log")),
        ("3 Harder: WavLM", 8, features("wavlm_base_plus", hard, "wavlm_hard.log")),
        ("3 Harder: AASIST", 13, aasist(list(hard), "aasist_hard.log")),
        ("4 Own fake-voice test", 60, own_voices()),
        ("5 Tables, slides, demo", 45, log_fraction("wrapup.log")),
    ]


def tail_name(*names: str) -> str:
    return next((n for n in names if (LOGS / n).exists()), names[-1])


def bar(frac: float, width: int = 30) -> str:
    fill = int(width * frac)
    return f"[{'#' * fill}{'-' * (width - fill)}] {frac:4.0%}"


def render() -> str:
    rows = stages()
    total = sum(m for _, m, _ in rows)
    done = sum(m * f for _, m, f in rows)
    out = [f"{'WHOLE PROJECT':<29}{bar(done / total)}", ""]
    for label, _, f in rows:
        state = "done" if f >= 1 else "running" if f > 0 else "waiting"
        out.append(f"{label:<29}{bar(f)}  {state}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--once", action="store_true")
    if ap.parse_args().once:
        print(render())
        return
    while True:
        text = render()
        os.system("cls" if os.name == "nt" else "clear")
        print("Voice deepfake detection: live progress", time.strftime("(%H:%M:%S)"), "\n")
        print(text, "\n\nCtrl+C closes this viewer only. The work carries on.", flush=True)
        time.sleep(3)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
