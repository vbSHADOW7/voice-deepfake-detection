"""Turn score files into the project's tables and figures.

Reads every results/scores/<system>/<testset>.csv and writes to results/:
  tables/summary.csv     one row per system, seed and test set: EER, 95% CI, FAR/FRR at the
                         dev-set threshold, min t-DCF (2019 LA eval only)
  tables/main_table.csv  the experiment matrix: systems x test sets, EER % as mean ± std over seeds
  tables/breakdown.csv   EER per attack system / TTS model / codec condition
  tables/errors/         the worst false accepts and false rejects per system and test set
  figures/det_<testset>.png  DET curves comparing systems

    python -m dfd.report
    python -m dfd.report --systems aasist_pretrained e1_xlsr_frozen --n-boot 1000 --worst 20
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .metrics import (
    bootstrap_eer,
    compute_det_curve,
    compute_eer,
    compute_min_tdcf,
    far_frr_at_threshold,
    load_asv_scores,
)
from .scoring import DEV_SET, SCORES_DIR, load_scores, split_scores
from .utils import RESULTS_DIR, data_root

ASV_SCORES = "LA/ASVspoof2019_LA_asv_scores/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt"
_SEED = re.compile(r"__seed(\d+)$")


def split_seed(system: str) -> tuple[str, int | None]:
    m = _SEED.search(system)
    return (system[:m.start()], int(m.group(1))) if m else (system, None)


def evaluate_scores(df: pd.DataFrame, dev_threshold: float | None = None, n_boot: int = 1000,
                    asv=None) -> dict:
    """All headline metrics for one score file. EER and rates are in percent."""
    bona, spoof = split_scores(df)
    out = {"n_bonafide": len(bona), "n_spoof": len(spoof)}
    if len(bona) == 0 or len(spoof) == 0:
        return out
    eer, thr = compute_eer(bona, spoof)
    out.update(eer=100 * eer, eer_threshold=thr)
    if n_boot:
        lo, hi = bootstrap_eer(bona, spoof, n_boot)
        out.update(eer_ci_low=100 * lo, eer_ci_high=100 * hi)
    if dev_threshold is not None:
        far, frr = far_frr_at_threshold(bona, spoof, dev_threshold)
        out.update(far_at_dev_thr=100 * far, frr_at_dev_thr=100 * frr)
    if asv is not None:
        out["min_tdcf"] = compute_min_tdcf(bona, spoof, *asv)
    return out


def breakdown(df: pd.DataFrame) -> list[dict]:
    """EER per generator (its spoofed clips against all bona fide clips) and per condition."""
    rows = []
    bona_all = df.loc[df["label"] == "bonafide", "score"].to_numpy()
    spoof = df[df["label"] == "spoof"]
    if len(bona_all) and spoof["attack_id"].nunique() > 1:
        for attack, g in spoof.groupby("attack_id"):
            rows.append({"by": "attack_id", "group": attack, "n_spoof": len(g),
                         "eer": 100 * compute_eer(bona_all, g["score"].to_numpy())[0]})
    if df["condition"].nunique() > 1:
        for cond, g in df.groupby("condition"):
            b, s = split_scores(g)
            if len(b) and len(s):
                rows.append({"by": "condition", "group": cond, "n_spoof": len(s),
                             "eer": 100 * compute_eer(b, s)[0]})
    return rows


def worst_errors(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """The k most confident mistakes of each kind, for listening-based error analysis."""
    fa = df[df["label"] == "spoof"].nlargest(k, "score").assign(error="false_accept")
    fr = df[df["label"] == "bonafide"].nsmallest(k, "score").assign(error="false_reject")
    return pd.concat([fa, fr])


# Display names, and a fixed colour per system so it looks the same in every figure.
SYSTEM_STYLE = {
    "aasist_pretrained": ("AASIST", "#257de0"),
    "aasist_l_pretrained": ("AASIST-L", "#f47230"),
    "lfcc_gmm": ("LFCC-GMM", "#00b894"),
    "e1_xlsr_frozen": ("XLS-R, layer 12 (E1)", "#f2a600"),
    "e2_xlsr_layer_attn": ("XLS-R, learned layer mix (E2)", "#ee7fac"),
    "e2_wavlm_L3": ("WavLM, layer 3 (E2)", "#008a17"),  # the WavLM layer with the best dev EER
    "e3_augmentation": ("XLS-R, layer 12 + augmentation (E3)", "#f2a600"),
    "e4_combined": ("XLS-R, layer mix + augmentation (E4)", "#ee7fac"),
}
# Same colour as the model without augmentation, drawn dashed or hatched to tell them apart.
AUGMENTED = {"e3_augmentation", "e4_combined"}
# The DET plots show these when there are too many systems to read.
DET_SYSTEMS = ["aasist_pretrained", "e2_xlsr_layer_attn", "e2_wavlm_L3", "e4_combined"]
TESTSET_NAMES = {
    "asvspoof2019_la_dev": "ASVspoof 2019 LA dev",
    "asvspoof2019_la_eval": "ASVspoof 2019 LA eval",
    "asvspoof2021_la_eval": "ASVspoof 2021 LA eval",
    "in_the_wild": "In-the-Wild",
    "in_the_wild_10k__mp3_64k": "In-the-Wild, MP3 64 kbit/s",
    "in_the_wild_10k__aac_32k": "In-the-Wild, AAC 32 kbit/s",
    "in_the_wild_10k__opus_16k": "In-the-Wild, Opus 16 kbit/s",
    "in_the_wild_10k__tel_8k": "In-the-Wild, telephone",
    "in_the_wild_10k__noise_15db": "In-the-Wild, noise at 15 dB",
    "own_tts": "Own TTS set",
}


def plot_det(curves: dict[str, tuple[np.ndarray, np.ndarray]], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    ticks = [0.1, 0.5, 1, 2, 5, 10, 20, 40, 60]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, (frr, far) in curves.items():
        keep = (frr > 0) & (frr < 1) & (far > 0) & (far < 1)
        label, color = SYSTEM_STYLE.get(name, (name, None))
        ax.plot(norm.ppf(far[keep]), norm.ppf(frr[keep]), label=label, color=color, linewidth=2,
                linestyle="--" if name in AUGMENTED else "-")
    pos = norm.ppf(np.array(ticks) / 100)
    ax.set_xticks(pos, [str(t) for t in ticks])
    ax.set_yticks(pos, [str(t) for t in ticks])
    ax.set_xlim(pos[0], pos[-1])
    ax.set_ylim(pos[0], pos[-1])
    ax.plot(pos, pos, color="grey", linewidth=0.6, linestyle=":")
    ax.set_xlabel("False acceptance rate (%)")
    ax.set_ylabel("False rejection rate (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _summary_row(system: str, seed: int | None, path: Path, dev_thr: float | None, asv, n_boot: int) -> dict:
    return {"system": system, "seed": seed, "testset": path.stem,
            **evaluate_scores(load_scores(path), dev_thr, n_boot, asv)}


def build_report(systems: list[str] | None = None, n_boot: int = 1000, worst: int = 20,
                 scores_dir: Path | None = None, out_dir: Path | None = None) -> pd.DataFrame:
    scores_dir, out_dir = Path(scores_dir or SCORES_DIR), Path(out_dir or RESULTS_DIR)
    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    asv_file = data_root() / ASV_SCORES
    asv = load_asv_scores(asv_file) if asv_file.exists() else None

    jobs, breakdowns, det = [], [], {}
    for sys_dir in sorted(p for p in scores_dir.iterdir() if p.is_dir()):
        base, seed = split_seed(sys_dir.name)
        if systems and base not in systems and sys_dir.name not in systems:
            continue
        dev_thr = None
        if (sys_dir / f"{DEV_SET}.csv").exists():
            dev_thr = compute_eer(*split_scores(load_scores(sys_dir / f"{DEV_SET}.csv")))[1]
        for f in sorted(sys_dir.glob("*.csv")):
            df = load_scores(f)
            use_asv = asv if f.stem == "asvspoof2019_la_eval" and len(df) > 70000 else None
            jobs.append((base, seed, f, dev_thr, use_asv))
            if df["label"].nunique() < 2:
                continue
            for b in breakdown(df):
                breakdowns.append({"system": base, "seed": seed, "testset": f.stem, **b})
            if seed in (None, 0):  # one curve per system keeps the DET plots readable
                frr, far, _ = compute_det_curve(*split_scores(df))
                det.setdefault(f.stem, {})[base] = (frr, far)
            if worst:
                (tables / "errors").mkdir(exist_ok=True)
                worst_errors(df, worst).to_csv(tables / "errors" / f"{sys_dir.name}__{f.stem}.csv",
                                               index=False)
    # The bootstrap is slow and independent per file, so spread it over a few processes.
    summary = Parallel(n_jobs=min(4, len(jobs)) if n_boot and len(jobs) > 8 else 1)(
        delayed(_summary_row)(*job, n_boot) for job in jobs)
    if not summary:
        raise SystemExit(f"No score files found in {scores_dir}. Score a model first (see README).")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(tables / "summary.csv", index=False)
    if breakdowns:
        bd = pd.DataFrame(breakdowns)
        bd = bd.groupby(["system", "testset", "by", "group"], as_index=False).agg(
            n_spoof=("n_spoof", "first"), eer_mean=("eer", "mean"), eer_std=("eer", "std"))
        bd.to_csv(tables / "breakdown.csv", index=False)

    ok = summary_df.dropna(subset=["eer"]) if "eer" in summary_df else summary_df.iloc[0:0]
    agg = ok.groupby(["system", "testset"])["eer"].agg(["mean", "std", "count"]).reset_index()
    agg["cell"] = [f"{m:.2f} ± {s:.2f}" if c > 1 else f"{m:.2f}"
                   for m, s, c in zip(agg["mean"], agg["std"], agg["count"])]
    main = agg.pivot(index="system", columns="testset", values="cell")
    main.to_csv(tables / "main_table.csv", encoding="utf-8-sig")
    for testset, curves in det.items():
        if len(curves) > 6:  # too many lines to read
            curves = {k: curves[k] for k in DET_SYSTEMS if k in curves} or curves
        plot_det(curves, TESTSET_NAMES.get(testset, testset), out_dir / "figures" / f"det_{testset}.png")
    return main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--systems", nargs="+", default=None, help="limit to these system names")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples (0 to skip)")
    ap.add_argument("--worst", type=int, default=20, help="errors to list per kind (0 to skip)")
    args = ap.parse_args()
    table = build_report(args.systems, args.n_boot, args.worst)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("EER (%) per system and test set:\n")
        print(table.fillna("-").to_string())
    print(f"\nTables and figures written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
