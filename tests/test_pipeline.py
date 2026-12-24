"""End-to-end run of every stage on the toy dataset (CPU, about a minute).

This is the 'does the whole thing work before I download 7 GB' test. It uses tiny models and
a few seconds of synthetic audio, so the numbers mean nothing; only the plumbing is checked.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from test_models import tiny_ssl_model

from dfd import baseline_lfcc, report, train_aasist, train_backend
from dfd.evaluate import score_aasist
from dfd.extract_embeddings import extract, iter_shards, load_embeddings
from dfd.models.aasist import load_aasist
from dfd.models.ssl_frontend import SSLExtractor
from dfd.protocols import load_protocol
from dfd.scoring import load_scores, save_scores, scores_path

AASIST_CFG = {"name": "toy_aasist", "variant": "AASIST-L", "epochs": 2, "batch_size": 4,
              "num_workers": 0, "device": "cpu", "lr": 1e-3, "swa": True}


def test_aasist_train_resume_and_score(project):
    run_dir = project["results"] / "runs" / "toy_aasist"
    train_aasist.train({**AASIST_CFG, "epochs": 1})
    first = torch.load(run_dir / "last.pt", weights_only=False)
    assert first["epoch"] == 0

    final = train_aasist.train(AASIST_CFG)  # resumes at epoch 2 instead of starting again
    assert torch.load(run_dir / "last.pt", weights_only=False)["epoch"] == 1
    log = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log if "epoch" in r] == [1, 2]
    assert (run_dir / "config.yaml").exists() and (run_dir / "best.pt").exists()

    model = load_aasist("AASIST-L", final)
    eval_df = load_protocol("asvspoof2019_la_eval")
    scores = score_aasist(model, eval_df, torch.device("cpu"), batch_size=8, num_workers=0)
    assert scores.shape == (16,) and np.all(np.isfinite(scores))
    path = save_scores(eval_df, scores, "toy_aasist", "asvspoof2019_la_eval")
    back = load_scores(path)
    assert back["utt_id"].tolist() == eval_df["utt_id"].tolist()
    assert np.allclose(back["score"], scores)


def test_lfcc_gmm_separates_toy_classes(project):
    cfg = {"name": "toy_gmm", "n_components": 2, "max_iter": 20, "n_jobs": 1}
    model = baseline_lfcc.LFCCGMM.load(baseline_lfcc.train(cfg))
    eval_df = load_protocol("asvspoof2019_la_eval")
    scores = baseline_lfcc.score(model, eval_df, n_jobs=1)
    is_bona = (eval_df["label"] == "bonafide").to_numpy()
    assert scores[is_bona].min() > scores[~is_bona].max()  # the toy classes are trivially separable


def _extract_all(project, augment_copy: bool = False):
    ex = SSLExtractor("tiny", layers=[1, 2, 4], model=tiny_ssl_model())
    out = project["embeddings"] / "tiny"
    for split in ("train", "dev", "eval"):
        name = f"asvspoof2019_la_{split}"
        extract(load_protocol(name), ex, out / name, shard_size=10, batch_size=4, num_workers=0)
    if augment_copy:
        extract(load_protocol("asvspoof2019_la_train"), ex, out / "asvspoof2019_la_train__aug1",
                shard_size=10, batch_size=4, num_workers=0, seed=1,
                augment_cfg={"rawboost": {"p": 1.0, "algos": [3]}})
    return ex, out


def test_embedding_cache_is_sharded_and_resumable(project):
    ex, out = _extract_all(project)
    d = out / "asvspoof2019_la_train"
    assert sorted(p.name for p in d.glob("shard_*.npz")) == ["shard_00000.npz", "shard_00001.npz",
                                                             "shard_00002.npz"]
    x, y = load_embeddings(d)
    assert x.shape == (24, 3, 32) and y.tolist() == [1, 0] * 12
    assert next(iter_shards(d))[0].dtype == np.float16
    assert load_embeddings(d, layer_index=1)[0].shape == (24, 32)

    # Delete one shard: rerunning recreates exactly that shard and leaves the others untouched.
    stamp = (d / "shard_00000.npz").stat().st_mtime_ns
    (d / "shard_00001.npz").unlink()
    extract(load_protocol("asvspoof2019_la_train"), ex, d, shard_size=10, batch_size=4, num_workers=0)
    assert (d / "shard_00000.npz").stat().st_mtime_ns == stamp
    assert np.allclose(load_embeddings(d)[0], x, atol=1e-3)


def test_backends_and_report(project):
    _extract_all(project, augment_copy=True)
    base = {"ssl_model": "tiny", "seeds": [0, 1], "epochs": 3, "batch_size": 8, "hidden": 16}
    train_backend.run({**base, "name": "toy_mlp", "backend": "mlp", "layer": [2, 4]})
    train_backend.run({**base, "name": "toy_attn", "backend": "layer_attn",
                       "train": ["asvspoof2019_la_train", "asvspoof2019_la_train__aug1"]})
    out = train_backend.run({**base, "name": "toy_logreg", "backend": "logreg", "layer": 4, "seeds": [0]})
    assert out["system"].tolist() == ["toy_logreg__seed0"]
    for system in ["toy_mlp_L2__seed0", "toy_mlp_L4__seed1", "toy_attn__seed0", "toy_logreg__seed0"]:
        for testset in ["asvspoof2019_la_dev", "asvspoof2019_la_eval"]:
            assert len(load_scores(scores_path(system, testset))) == 16
        assert not scores_path(system, "asvspoof2019_la_train").exists()  # never scored as a test set

    table = report.build_report(n_boot=50, worst=3)
    assert set(table.index) == {"toy_mlp_L2", "toy_mlp_L4", "toy_attn", "toy_logreg"}
    assert "±" in table.loc["toy_mlp_L2", "asvspoof2019_la_eval"]  # mean ± std over two seeds
    assert "±" not in table.loc["toy_logreg", "asvspoof2019_la_eval"]
    tables = project["results"] / "tables"
    summary = pd.read_csv(tables / "summary.csv")
    for col in ["eer", "eer_ci_low", "eer_ci_high", "far_at_dev_thr", "frr_at_dev_thr"]:
        assert col in summary and summary[col].between(0, 100).all()
    breakdown = pd.read_csv(tables / "breakdown.csv")
    assert set(breakdown["group"]) == {"A02", "A04"}  # the two attacks in the toy data
    assert (tables / "errors" / "toy_attn__seed0__asvspoof2019_la_eval.csv").exists()
    assert (project["results"] / "figures" / "det_asvspoof2019_la_eval.png").stat().st_size > 5000
