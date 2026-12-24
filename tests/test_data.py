"""Audio loading, protocol parsing, the Dataset class, augmentation and degradation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from conftest import toy_clip

from dfd import N_SAMPLES, augment, degrade, protocols
from dfd.audio import fix_length, load_audio, rms_normalize
from dfd.datasets import AudioDataset, make_loader
from dfd.features import lfcc


def test_fix_length():
    short, long = np.arange(10, dtype=np.float32), np.arange(100000, dtype=np.float32)
    padded = fix_length(short, 25)
    assert len(padded) == 25 and np.array_equal(padded[10:20], short)  # repeat padding
    assert np.array_equal(fix_length(long), long[:N_SAMPLES])  # evaluation: first 4 s
    crop = fix_length(long, random_crop=True, rng=np.random.default_rng(0))
    assert len(crop) == N_SAMPLES and crop[0] > 0 and np.all(np.diff(crop) == 1)
    assert len(fix_length(np.zeros(0, dtype=np.float32))) == N_SAMPLES


def test_load_audio_resamples_and_mixes_down(tmp_path):
    t = np.arange(48000) / 48000
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=1)
    sf.write(str(tmp_path / "a.wav"), stereo.astype(np.float32), 48000)
    x = load_audio(tmp_path / "a.wav")
    assert x.dtype == np.float32 and x.ndim == 1 and abs(len(x) - 16000) <= 1
    peak_hz = np.argmax(np.abs(np.fft.rfft(x))) * 16000 / len(x)
    assert abs(peak_hz - 440) < 2


def test_rms_normalize():
    x = toy_clip(np.random.default_rng(0), False) * 0.01
    y = rms_normalize(x, -23.0)
    assert 20 * np.log10(np.sqrt(np.mean(y ** 2))) == pytest.approx(-23.0, abs=0.1)


def test_parse_2019(project):
    train = protocols.load_protocol("asvspoof2019_la_train")
    assert list(train.columns) == protocols.COLUMNS and len(train) == 24
    assert train["label"].value_counts().to_dict() == {"bonafide": 12, "spoof": 12}
    assert set(train.loc[train["label"] == "bonafide", "attack_id"]) == {"-"}
    assert train["path"][0] == "LA/ASVspoof2019_LA_train/flac/LA_T_1000000.flac"
    assert (project["root"] / train["path"][0]).exists()
    assert protocols.numeric_labels(train)[:2].tolist() == [1, 0]


def test_parse_2021_and_in_the_wild(toy_root, monkeypatch, tmp_path):
    monkeypatch.setenv("DFD_DATA_ROOT", str(tmp_path))
    keys = tmp_path / "ASVspoof2021_LA_eval/keys/LA/CM"
    keys.mkdir(parents=True)
    (keys / "trial_metadata.txt").write_text(
        "LA_0009 LA_E_9332881 alaw ita_tx A07 spoof notrim eval\n"
        "LA_0010 LA_E_1111111 none loc_tx bonafide bonafide notrim eval\n"
        "LA_0011 LA_E_2222222 gsm loc_tx A09 spoof notrim progress\n")
    la = protocols.parse_asvspoof2021("LA")
    assert len(la) == 2  # the 'progress' row is dropped
    assert la.iloc[0].to_dict() == {
        "utt_id": "LA_E_9332881", "path": "ASVspoof2021_LA_eval/flac/LA_E_9332881.flac",
        "label": "spoof", "attack_id": "A07", "dataset": "asvspoof2021_la", "split": "eval",
        "speaker": "LA_0009", "condition": "alaw"}
    assert la.iloc[1]["attack_id"] == "-" and la.iloc[1]["condition"] == "clean"
    assert len(protocols.parse_asvspoof2021("LA", only_existing=True)) == 0

    keys = tmp_path / "ASVspoof2021_DF_eval/keys/DF/CM"
    keys.mkdir(parents=True)
    (keys / "trial_metadata.txt").write_text(
        "LA_0023 DF_E_2000011 nocodec asvspoof A14 spoof notrim eval traditional_vocoder - - - -\n"
        "LA_0043 DF_E_2000013 low_mp3 asvspoof - bonafide notrim eval bonafide - - - -\n")
    df = protocols.parse_asvspoof2021("DF")
    assert df["attack_id"].tolist() == ["traditional_vocoder", "-"]
    assert df["condition"].tolist() == ["clean", "low_mp3"]

    itw = tmp_path / "in_the_wild/release_in_the_wild"
    itw.mkdir(parents=True)
    pd.DataFrame({"file": ["0.wav", "1.wav"], "speaker": ["A B", "C D"],
                  "label": ["spoof", "bona-fide"]}).to_csv(itw / "meta.csv", index=False)
    w = protocols.parse_in_the_wild()
    assert w["label"].tolist() == ["spoof", "bonafide"] and w["utt_id"].tolist() == ["itw_0", "itw_1"]

    own = tmp_path / "own_tts"
    own.mkdir()
    pd.DataFrame({"utt_id": ["real_1", "kokoro_s1"], "path": ["bonafide/1.flac", "kokoro/s1.flac"],
                  "label": ["bonafide", "spoof"], "attack_id": ["-", "kokoro"],
                  "speaker": ["12", "12"]}).to_csv(own / "manifest.csv", index=False)
    m = protocols.parse_manifest("own_tts/manifest.csv", "own_tts")
    assert m["path"].tolist() == ["own_tts/bonafide/1.flac", "own_tts/kokoro/s1.flac"]
    assert m["attack_id"].tolist() == ["-", "kokoro"]


def test_subsample_keeps_both_classes(project):
    df = protocols.load_protocol("asvspoof2019_la_train", limit=6)
    assert 4 <= len(df) <= 8 and df["label"].nunique() == 2


def test_dataset_and_loader(project):
    df = protocols.load_protocol("asvspoof2019_la_dev")
    ds = AudioDataset(df)
    x, y, i = ds[1]
    assert x.shape == (N_SAMPLES,) and x.dtype == torch.float32 and y == 0 and i == 1
    assert np.array_equal(ds[1][0].numpy(), x.numpy())  # evaluation is deterministic
    xb, yb, ib = next(iter(make_loader(ds, 4, num_workers=0)))
    assert xb.shape == (4, N_SAMPLES) and yb.tolist() == [1, 0, 1, 0]
    train = AudioDataset(df, train=True, augment=augment.build_augmenter({"rawboost": {"p": 1.0}}))
    assert train[0][0].shape == (N_SAMPLES,) and bool(np.isfinite(train[0][0].numpy()).all())


@pytest.mark.parametrize("algo", [1, 2, 3, 4, 5])
def test_rawboost(algo):
    x = fix_length(toy_clip(np.random.default_rng(0), False))
    y = augment.rawboost(x, np.random.default_rng(1), algo)
    assert y.shape == x.shape and np.all(np.isfinite(y)) and np.max(np.abs(y)) <= 1.5
    assert not np.allclose(x, y)
    assert np.corrcoef(x, y)[0, 1] > 0.3  # still recognisably the same signal


@pytest.mark.parametrize("condition", sorted(degrade.TEST_CONDITIONS))
def test_test_conditions(condition):
    x = fix_length(toy_clip(np.random.default_rng(0), False))
    y = degrade.degrade(x, condition, "utt1")
    assert y.shape == x.shape and y.dtype == np.float32 and np.all(np.isfinite(y))
    assert not np.allclose(x, y, atol=1e-4)
    assert np.sqrt(np.mean(y ** 2)) > 0.2 * np.sqrt(np.mean(x ** 2))  # not silence
    if condition == "noise_15db":
        assert np.array_equal(y, degrade.degrade(x, condition, "utt1"))  # seeded by utt_id


def test_telephone_band_removes_high_frequencies():
    x = fix_length(toy_clip(np.random.default_rng(0), True))  # has a 6 kHz tone
    y = degrade.degrade(x, "tel_8k")
    hi = lambda s: np.abs(np.fft.rfft(s))[int(5000 * len(s) / 16000):].sum()  # noqa: E731
    assert hi(y) < 0.05 * hi(x)


def test_noise_snr():
    x = fix_length(toy_clip(np.random.default_rng(0), False))
    y = degrade.add_noise(x, 10.0, np.random.default_rng(0))
    snr = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
    assert snr == pytest.approx(10.0, abs=0.5)


def test_augmenter_config():
    assert augment.build_augmenter(None) is None
    aug = augment.build_augmenter({"rawboost": {"p": 1.0}, "codec": {"p": 1.0}, "noise": {"p": 1.0}})
    x = fix_length(toy_clip(np.random.default_rng(0), False))
    y = aug(x, np.random.default_rng(0))
    assert y.shape == x.shape and y.dtype == np.float32 and np.all(np.isfinite(y))


def test_on_the_fly_degradation(project):
    df = protocols.load_protocol("asvspoof2019_la_eval").head(2).copy()
    clean = AudioDataset(df)[0][0].numpy()
    df["degrade"] = "mp3_64k"
    degraded = AudioDataset(df)[0][0].numpy()
    assert degraded.shape == clean.shape and not np.allclose(clean, degraded, atol=1e-4)


def test_lfcc_shape():
    feats = lfcc(fix_length(toy_clip(np.random.default_rng(0), False)))
    assert feats.shape == (1 + (N_SAMPLES - 320) // 160, 60) and np.all(np.isfinite(feats))
