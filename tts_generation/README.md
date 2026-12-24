# Own test set: fakes from new voice generators

Goal: clips from recent text-to-speech and voice-cloning systems that ASVspoof 2019 has never seen,
paired with real speech from the same corpus.

These scripts run in a **separate environment**, because TTS libraries pin conflicting
dependencies. Setup is described at the top of `requirements-tts.txt`.

## Steps

```powershell
# 1. Unpack LibriTTS test-clean to data/raw/LibriTTS/test-clean, then choose sentences and real clips
python tts_generation/prepare_sources.py --n-sentences 300 --n-speakers 20 --n-bonafide 1000

# 2. Generate with each system. Try 5 clips first, then the full run.
python tts_generation/generate.py --engine kokoro --limit 5
python tts_generation/generate.py --engine kokoro
python tts_generation/generate.py --engine piper --piper-model path\to\en_US-lessac-medium.onnx
python tts_generation/generate.py --engine f5tts

# 3. Set aside clips that do not say their sentence (before scoring any detector)
python tts_generation/check_words.py

# 4. Build the manifest and a list of 50 random clips per system to listen to
python tts_generation/build_manifest.py --spot-check 50

# 5. Back in the detection environment
python scripts/prepare_protocols.py own_tts
```

What was built is described in `DATASHEET.md`. `own_tts/generation_log.jsonl` has the versions and counts.

## Systems

| Engine | Voice cloning | Runs on | Licence to check |
|---|---|---|---|
| Kokoro | No, preset voices | CPU | Apache-2.0 |
| Piper | No, preset voices | CPU | MIT (each voice has its own licence) |
| XTTS-v2 | Yes, from a reference clip | GPU preferred | Coqui Public Model License, non-commercial |
| F5-TTS | Yes, from a reference clip | GPU | Code MIT, weights CC-BY-NC |

Kokoro, Piper and F5-TTS were used here. XTTS-v2 was left out because its licence has to be
accepted by whoever runs it, so its adapter has not been run. If a sentence fails, the error names
it and the job continues.
To add a system, write a class with a `synth(row, i)` method that returns `(waveform, sample_rate)`
and add it to `ENGINES`.

## Why the design is what it is

- **LibriTTS, not VCTK.** ASVspoof 2019 is built from VCTK. VCTK real speech would be
  in-domain for the detector and make it look better than it is.
- **One normalisation function for everything.** Real and generated clips are all converted to
  16 kHz mono, silence-trimmed and set to the same loudness, so the detector cannot separate
  them by format.
- **No shared utterances.** Reference clips, synthesised sentences and real clips are disjoint.

## Ethics

- Only voices from public research corpora are used. Never clone a private person's voice.
- Do not publish the generated audio.
- Every generated file sits in a folder named after its generator, so it is always labelled synthetic.
