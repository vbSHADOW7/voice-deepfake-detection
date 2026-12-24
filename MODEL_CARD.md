# Model card

## Models

| Model | Input | Trained on | Source |
|---|---|---|---|
| AASIST (297,866 parameters) | 4 s raw waveform, 16 kHz | ASVspoof 2019 LA train | Released checkpoint, clovaai/aasist |
| AASIST-L (85,306 parameters) | 4 s raw waveform, 16 kHz | ASVspoof 2019 LA train | Released checkpoint, clovaai/aasist |
| LFCC-GMM | 60-dim LFCC frames | ASVspoof 2019 LA train | This repo |
| XLS-R / WavLM + small classifier | Time-averaged frozen SSL embeddings | ASVspoof 2019 LA train (+ augmentation) | This repo |

Output: a score where higher means more likely bona fide. The decision threshold is the equal
error rate point on ASVspoof 2019 LA dev.

## Intended use

Research and teaching on audio anti-spoofing. The demo shows how a detector behaves.

## Not intended for

- Deciding whether a real recording is genuine, in any legal, journalistic or security setting.
- Languages other than English, or singing, music and heavily edited audio.

## Results

| Model | 2019 LA eval | 2021 LA eval | In-the-Wild | Own TTS set |
|---|---|---|---|---|
| AASIST | 0.83 | 8.15 | 43.02 | 48.70 |
| XLS-R layer mix (E2) | 0.48 | 8.55 | 23.81 | 31.31 |
| WavLM layer 3 (E2) | 1.43 | 6.39 | 19.08 | 35.87 |
| XLS-R layer mix + augmentation (E4) | 1.54 | 3.69 | 20.82 | 30.99 |

EER in percent. Full tables and limits: [RESULTS.md](RESULTS.md).

## Known failure cases

- Generators newer than the training data, above all voice cloning: F5-TTS is close to guessing.
- A threshold set in the lab. On new generators E4 then accepts 85% of the fakes.
- Noise, for WavLM and AASIST. Phone lines, for models trained without augmentation.

## Ethics

The analysis that improves a detector also shows which conditions evade it. Generated audio
from this project is not published.
