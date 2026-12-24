# Voice Deepfake Detection

Voice deepfake detectors look almost perfect on lab benchmarks. This project measures how they do
on phone lines, real-world clips, compressed or noisy audio and new voice generators, and tests
what makes them hold up better.

![EER by test set](results/figures/generalisation_gap.png)

## Results in short

Equal error rate (EER), lower is better, 50% is guessing. Everything is trained on ASVspoof 2019
LA only.

| System | 2019 LA (lab) | 2021 LA (phone lines) | In-the-Wild | New voice generators |
|---|---|---|---|---|
| AASIST, released weights | 0.83% | 8.15% | 43.02% | 48.70% |
| XLS-R features, learned layer mix | **0.48%** | 8.55% | 23.81% | 31.31% |
| WavLM features, layer 3 | 1.43% | 6.39% | **19.08%** | 35.87% |
| **XLS-R layer mix + augmentation** | 1.54% | **3.69%** | 20.82% | **30.99%** |

- A strong lab model (AASIST) drops to near guessing on real-world clips and new generators.
- Features from a large pretrained speech model, plus training on noisy and compressed copies,
  more than halve the error on phone lines and real-world clips.
- That model also stays between 18% and 22% on In-the-Wild clips after MP3, AAC, Opus, telephone
  and noise damage.
- Cloned voices (F5-TTS) still fool every system tested: 32% to 42% EER.

These detectors are not ready for real decisions. All tables, intervals and limits are in
[RESULTS.md](RESULTS.md).

## Quick start

Python 3.11, written on Windows with an NVIDIA GPU (6 GB is enough).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .

python scripts/check_env.py     # GPU, libraries, ffmpeg codecs, AASIST weights
pytest                          # 38 tests, about 1 minute, no data needed
python demo/app.py              # demo page, runs on the CPU
```

`requirements.lock.txt` lists the exact versions used. The demo works at once with the released
AASIST weights; the new models appear in its list after you train them (below).

## Reproducing the results

Download links and folder layout are in [data/README.md](data/README.md).

```powershell
# 1. Protocols: one CSV per dataset
python scripts/prepare_protocols.py asvspoof2019_la
python scripts/prepare_protocols.py asvspoof2021_la
python scripts/prepare_protocols.py in_the_wild --subset 10000
python scripts/check_data.py

# 2. Baselines
python -m dfd.evaluate --system aasist_pretrained   --variant AASIST   --checkpoint pretrained
python -m dfd.evaluate --system aasist_l_pretrained --variant AASIST-L --checkpoint pretrained
python -m dfd.baseline_lfcc --config configs/lfcc_gmm.yaml

# 3. Features, cached once per dataset (repeat with --model wavlm_base_plus)
python -m dfd.extract_embeddings --model xlsr300m --protocol asvspoof2019_la_train asvspoof2019_la_dev asvspoof2019_la_eval asvspoof2021_la_eval in_the_wild
python -m dfd.extract_embeddings --model xlsr300m --protocol asvspoof2019_la_train --augment configs/augment.yaml --copy 1
python -m dfd.extract_embeddings --model xlsr300m --protocol asvspoof2019_la_train --augment configs/augment.yaml --copy 2

# 4. Classifiers: minutes on the CPU, 3 seeds each
python -m dfd.train_backend --config configs/e1_xlsr_frozen.yaml
python -m dfd.train_backend --config configs/e2_xlsr_layers.yaml
python -m dfd.train_backend --config configs/e2_xlsr_layer_attn.yaml
python -m dfd.train_backend --config configs/e2_wavlm.yaml
python -m dfd.train_backend --config configs/e3_augmentation.yaml
python -m dfd.train_backend --config configs/e4_combined.yaml

# 5. Damaged audio, and the own TTS set (see tts_generation/README.md)
python degrade/make_degraded.py --protocol in_the_wild_10k --materialize
python scripts/prepare_protocols.py own_tts
#    extract features for the new sets as in step 3, then score the saved classifiers on them
python -m dfd.train_backend --score-only

# 6. Tables and figures
python -m dfd.report
```

Interrupted jobs continue where they stopped: run the same command again.
`python scripts/progress.py` shows a live progress bar. `notebooks/analysis.ipynb` draws the charts.

| Job, on an RTX 4050 Laptop (6 GB) | Speed |
|---|---|
| XLS-R features | about 80 clips per second |
| WavLM features | about 120 to 150 clips per second |
| AASIST scoring | about 70 clips per second |
| Training one classifier | under 2 minutes on the CPU |

## How it works

1. **Input.** Every model gets the same thing: 16 kHz mono, the first 64,600 samples (about 4 s).
2. **Features.** A frozen XLS-R 300M or WavLM Base+ turns the clip into one vector per layer,
   averaged over time. This runs once and is cached.
3. **Classifier.** A small network is trained on those vectors: on one layer, or on a learned mix
   of five layers.
4. **Augmentation.** E3 and E4 also train on two altered copies of the training set (RawBoost,
   MP3, Opus, telephone, noise). AAC is never used in training, so it is a fair unseen codec.

Rules that keep the numbers honest:

- Epochs, layers and thresholds are chosen on 2019 LA dev, never on a test set.
- EER and min t-DCF are tested against the official ASVspoof scoring code.
- Real speech for the own test set comes from LibriTTS, because ASVspoof 2019 is built from VCTK.
- Generated clips were filtered for wrong words before any detector saw them.

## Known limitations

- **Voice cloning is not solved.** On F5-TTS clips the best main system still has 32% EER.
- **A threshold set in the lab does not carry over.** With one, the XLS-R + augmentation model
  accepts about a third of the In-the-Wild fakes and 85% of those from the new generators.
- **Augmentation is not a gain everywhere.** On Piper clips it raised the error of the XLS-R layer
  mix from 9.4% to 19.0%. The cause was not tested.
- **The own test set is small and clean:** 891 fakes from three tools, read English only.
- **Only the first 4 seconds of a clip are scored** in the experiments.
- **XLS-R and WavLM are not fine-tuned,** so the numbers are not directly comparable with systems
  that do. Overlap between their pretraining data and In-the-Wild was not checked.
- **Three seeds per model.** Gaps of 2 to 3 points on In-the-Wild are within the noise.

## Layout

```
configs/            one YAML per experiment
data/               protocols (audio and cached features are not in git)
src/dfd/            the package: audio, datasets, metrics, features, training, evaluation, report
scripts/            environment check, protocols, data check, progress viewer
degrade/            damaged copies of a test set
tts_generation/     build the own TTS test set (separate environment)
demo/app.py         Gradio demo
notebooks/          charts
results/            tables and figures
tests/              pytest suite on synthetic audio
third_party/aasist  official AASIST code and released weights
```

## Credits and licences

- AASIST code and weights: [clovaai/aasist](https://github.com/clovaai/aasist), MIT licence,
  copyright NAVER Corp. The licence text is in `third_party/aasist/`.
- Speech models: XLS-R 300M (Meta) and WavLM Base+ (Microsoft), downloaded from Hugging Face.
- Data: ASVspoof 2019 and 2021, In-the-Wild, LibriTTS. None of the audio is in this repository;
  each dataset has its own terms.
- Generated audio is not published.
