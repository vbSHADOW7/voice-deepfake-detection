# Datasheet: own TTS test set

| | |
|---|---|
| Purpose | Test detectors on voice generators released after ASVspoof 2019 |
| Date built | 2026-12-23 |
| Clips | 1,000 real, 891 generated |
| Audio format | 16 kHz, mono, 16-bit FLAC, RMS -23 dBFS, silence-trimmed |
| Language | English, read speech |

## Source speech

| | |
|---|---|
| Corpus | LibriTTS, `test-clean` |
| Licence | CC BY 4.0 |
| Speakers | 19 target speakers, listed in `plan.csv` |
| Sentences | 300, the same for every generator |
| Selection seed | 0 |

## Generators

| System | Version | Voice | Cloning | Generated | Kept | Licence |
|---|---|---|---|---|---|---|
| Piper | piper-tts 1.9.2 | en_US-lessac-medium | no | 300 | 298 | see the voice's model card |
| Kokoro-82M | kokoro 0.9.4 | 6 American preset voices in turn | no | 300 | 298 | Apache-2.0 |
| F5-TTS v1 Base | f5-tts 1.2.0 | copies the LibriTTS speaker from one 5 to 11 s clip | yes | 300 | 295 | weights CC-BY-NC |

## Quality check

`check_words.py` transcribed every clip with Whisper tiny.en before any detector was run. Clips
with more than half of the words wrong were removed: 9 of 900. A few of those were fine and failed
only because the transcript wrote numbers as digits. Word error rates before removal: Piper 5.5%,
Kokoro 4.3%, F5-TTS 5.3%. This checks the words, not how natural the clips sound.

## Known limits

- Clean read speech only.
- Piper and Kokoro use preset voices, so their speakers differ from the real ones.
- Pauses are quieter in Piper and Kokoro clips than in the real recordings.
- Generated clips are a little shorter (median about 4 s, against 5 s for the real ones).

## Use and sharing

For evaluation only. The audio is not published.
