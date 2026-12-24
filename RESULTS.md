# Results

Run in December 2026. EER = equal error rate, lower is better, 50% is guessing. All systems are
trained on ASVspoof 2019 LA only. Tables come from `python -m dfd.report`, charts from
`notebooks/analysis.ipynb`. New models: mean ± standard deviation over 3 seeds.

## Main table

| System | 2019 LA eval | 2021 LA eval | In-the-Wild | Own TTS set |
|---|---|---|---|---|
| AASIST (released weights) | 0.83% | 8.15% | 43.02% | 48.70% |
| E1: XLS-R, layer 12 | 0.79 ± 0.14% | 7.33 ± 0.26% | 27.80 ± 3.29% | 37.74 ± 0.70% |
| E2: XLS-R, learned layer mix | **0.48 ± 0.07%** | 8.55 ± 0.56% | 23.81 ± 2.32% | 31.31 ± 2.84% |
| E2: WavLM Base+, layer 3 | 1.43 ± 0.09% | 6.39 ± 0.74% | **19.08 ± 1.47%** | 35.87 ± 1.91% |
| E3: E1 + augmentation | 2.43 ± 0.26% | 4.43 ± 0.35% | 24.41 ± 2.64% | 31.34 ± 1.96% |
| **E4: E2 layer mix + augmentation** | 1.54 ± 0.17% | **3.69 ± 0.33%** | 20.82 ± 3.33% | **30.99 ± 0.64%** |

![EER by test set](results/figures/generalisation_gap.png)

| Test set | Real clips | Fake clips | What it tests |
|---|---|---|---|
| ASVspoof 2019 LA eval | 7,355 | 63,882 | the lab benchmark |
| ASVspoof 2021 LA eval | 14,816 | 133,360 | the same attacks sent over phone and VoIP lines |
| In-the-Wild | 19,963 | 11,816 | clips of public figures from the internet |
| Own TTS set | 1,000 | 891 | Piper, Kokoro and F5-TTS, all newer than the training data |

What this shows:

- **Lab scores say little about real use.** AASIST goes from 0.83% to 43% on real-world clips and
  to guessing on new voice generators.
- **E4 is the best all-round system.** It more than halves AASIST's error on 2021 LA and
  In-the-Wild, and ties for the lowest error on the own set. The price is a higher lab error
  (1.54% against 0.83%).
- **Augmentation is what fixes the phone-line test.** Without it the XLS-R layer mix is no better
  than AASIST there (8.55% against 8.15%). With it the error drops to 3.69%.
- **New generators are still unsolved.** Every system in this table gets about a third of the own
  set wrong or worse. Two single-layer variants do better (22% and 25%, see "Choosing a layer"),
  but that is only known from the test set.
- E4 and WavLM layer 3 are too close on In-the-Wild to call: the gap is smaller than the spread
  between seeds.

## Compressed, phone-quality and noisy audio

The same 10,000 In-the-Wild clips (6,250 real, 3,750 fake), damaged in five ways: 50,000 tests
per model.

| Condition | AASIST | XLS-R layer mix (E2) | WavLM layer 3 | E4 |
|---|---|---|---|---|
| Original | 42.6% | 23.9% | 19.4% | 20.9% |
| MP3, 64 kbit/s | 42.7% | 25.3% | 19.4% | 20.9% |
| AAC, 32 kbit/s (never used in training) | 45.3% | 24.1% | 19.3% | 19.0% |
| Opus, 16 kbit/s | 45.4% | 26.6% | 20.7% | 21.9% |
| Telephone (G.711, 300 to 3,400 Hz) | 47.2% | 13.6% | 16.0% | 17.9% |
| White noise, 15 dB | 53.7% | 21.6% | 29.3% | 19.1% |

![EER by condition](results/figures/harder_conditions.png)

- E4 is the steadiest: 18% to 22% in every condition. Noise takes WavLM from 19% to 29%.
- Telephone audio *lowers* the error of the XLS-R and WavLM systems. The files and labels were
  checked and the effect is real, but the reason was not investigated.

## New voice generators

| Generator | AASIST | XLS-R layer mix (E2) | WavLM layer 3 | E4 |
|---|---|---|---|---|
| Piper (preset voice) | 51.0% | **9.4%** | 31.4% | 19.0% |
| Kokoro (preset voices) | 52.7% | 35.6% | 35.2% | **33.7%** |
| F5-TTS (voice cloning) | 41.4% | 40.0% | 41.6% | **38.5%** |

![EER by generator](results/figures/own_voices.png)

- F5-TTS, the only one that copies a real person's voice, is close to guessing for every system
  here.
- **Augmentation did not help everywhere.** On Piper the layer mix has 9.4 ± 2.6% without it (E2)
  and 19.0 ± 0.8% with it (E4), and the gap shows in all three seeds. With the single layer it went
  the other way: 28.3% (E1) to 24.3% (E3). The cause was not tested.

## With a fixed threshold

EER picks the best threshold for each test set. A deployed detector cannot do that, so here the
threshold is set once on 2019 LA dev. Fakes accepted / real speech rejected:

| System | 2019 LA eval | 2021 LA eval | In-the-Wild | Own TTS set |
|---|---|---|---|---|
| AASIST | 9.9% / 0.2% | 3.3% / 12.9% | 42.2% / 43.6% | 22.3% / 72.4% |
| XLS-R layer mix (E2) | 9.1% / 0.0% | 5.3% / 15.3% | 26.7% / 23.6% | 67.5% / 7.7% |
| WavLM layer 3 | 7.6% / 0.4% | 5.9% / 6.7% | 32.7% / 9.7% | 74.4% / 12.7% |
| E4 | 14.5% / 0.0% | 12.2% / 0.6% | 32.9% / 15.3% | 85.0% / 2.4% |

None of these is ready to use. At this threshold E4 lets through a third of the fakes in the wild
and most of the ones from new generators.

## Choosing a layer

| Layer | 2019 LA dev | 2019 LA eval | 2021 LA eval | In-the-Wild | Own TTS set |
|---|---|---|---|---|---|
| XLS-R 4 | 0.00% | 0.45% | 13.55% | 35.25% | 32.73% |
| XLS-R 8 | 0.01% | 0.53% | 5.86% | 26.37% | 25.40% |
| XLS-R 12 | 0.09% | 0.79% | 7.33% | 27.80% | 37.74% |
| XLS-R 16 | 0.09% | 1.06% | 6.01% | 28.17% | 34.09% |
| XLS-R 24 | 0.06% | 0.92% | 11.66% | 24.14% | 22.39% |
| WavLM 3 | 0.10% | 1.43% | 6.39% | 19.08% | 35.87% |
| WavLM 6 | 0.69% | 1.46% | 6.26% | 15.54% | 39.52% |
| WavLM 8 | 1.66% | 3.07% | 9.61% | 22.41% | 39.94% |
| WavLM 10 | 2.60% | 4.19% | 10.76% | 22.66% | 35.08% |
| WavLM 12 | 4.62% | 6.36% | 14.18% | 18.14% | 35.40% |

![EER by layer](results/figures/layer_choice.png)

- XLS-R layer 4 has the best dev error and is one of the worst choices outside the lab.
- No layer wins everywhere. WavLM 6 is best on In-the-Wild and among the worst on the own set, so
  its 15.54% should not be quoted as the project's result: it is only known from the test set.
- E1, E2 (layer mix), E3 and E4 were fixed before any test. WavLM layer 3 was picked on dev.

## Baselines

| System | 2019 LA dev | 2019 LA eval (95% CI) | In-the-Wild (95% CI) | min t-DCF, 2019 LA eval |
|---|---|---|---|---|
| AASIST (released weights) | 0.51% | **0.83%** (0.73 to 0.97) | **43.02%** (42.43 to 43.54) | 0.0275 |
| AASIST-L (released weights) | 0.51% | 0.99% (0.87 to 1.11) | 44.46% (43.92 to 45.01) | 0.0309 |
| LFCC-GMM (trained here) | 6.13% | 12.62% (12.25 to 12.93) | 56.07% (55.38 to 56.70) | 0.3400 |

AASIST-L and LFCC-GMM were not run on the 2021, damaged or own sets.

## Comparison with published figures

| Figure | Published | Measured here |
|---|---|---|
| AASIST, 2019 LA eval | 0.83% EER, 0.0275 min t-DCF (arXiv:2110.01200, best seed) | 0.83%, 0.0275 |
| AASIST-L, 2019 LA eval | 0.99% EER (arXiv:2110.01200, best seed) | 0.99% |
| AASIST, 2021 LA eval | 8.16% (arXiv:2506.02401, their own run); 11.46% (quoted in arXiv:2509.00186) | 8.15% |
| AASIST, In-the-Wild | 43.01% (Speech Anti-Spoofing Benchmarks, Hugging Face) | 43.02% |
| AASIST-L, In-the-Wild | 44.45% (same source) | 44.46% |
| LFCC-GMM, 2019 LA eval | 8.09% EER, 0.2116 min t-DCF (baseline B02, arXiv:1911.01601) | 12.62%, 0.3400 |

The LFCC-GMM here is a lighter version of B02, not a reproduction: 64 mixture components instead
of 512, 2,580 of the 22,800 spoofed training clips, and the first 4 s of each clip.

## Limits

- XLS-R and WavLM are used as they come, with features averaged over the first 4 s. Published
  systems that fine-tune the whole model are not directly comparable.
- XLS-R and WavLM were pretrained on very large public speech collections. Overlap with the
  In-the-Wild recordings has not been checked.
- The own set is small and clean: read English, three generators, 19 target speakers. Its pauses
  are also quieter in the Piper and Kokoro clips than in the real ones.
- Only 3 seeds per model. Differences of 2 to 3 points on In-the-Wild are within the noise.
