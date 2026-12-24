# Data

No audio is stored in git. Everything goes under one data root, by default `data/raw/`.
To keep it elsewhere, edit `configs/paths.yaml` or set the `DFD_DATA_ROOT` environment variable.

Allow about 40 GB: roughly 15 GB for ASVspoof 2019 LA with its zip, 8 GB for In-the-Wild, 14 GB for
ASVspoof 2021 LA with its archive, and 3 GB for the damaged copies. Archives can sit on an external
drive. ASVspoof 2021 DF is supported by the code but was not used.

## Expected layout

```
data/raw/
├── LA/                                  ASVspoof 2019 LA (unpacked LA.zip)
│   ├── ASVspoof2019_LA_train/flac/
│   ├── ASVspoof2019_LA_dev/flac/
│   ├── ASVspoof2019_LA_eval/flac/
│   ├── ASVspoof2019_LA_cm_protocols/
│   └── ASVspoof2019_LA_asv_scores/      needed for min t-DCF
├── ASVspoof2021_LA_eval/
│   ├── flac/
│   └── keys/LA/CM/trial_metadata.txt    from LA-keys-full.tar.gz
├── ASVspoof2021_DF_eval/
│   ├── flac/                            one or more of the four parts
│   └── keys/DF/CM/trial_metadata.txt    from DF-keys-full.tar.gz
├── in_the_wild/release_in_the_wild/     *.wav and meta.csv
├── LibriTTS/test-clean/                 source for your own test set
└── own_tts/                             built by tts_generation/
```

## Downloads

| Dataset | Size | Where | Then run |
|---|---|---|---|
| ASVspoof 2019 LA (`LA.zip` only, not PA) | 7.6 GB | https://datashare.ed.ac.uk/handle/10283/3336 ([direct file](https://datashare.ed.ac.uk/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download), MD5 `30c98f11d8b2bc21f2c257bfd78bb5c5`) | `python scripts/prepare_protocols.py asvspoof2019_la` |
| In-the-Wild | 8.2 GB | https://huggingface.co/datasets/mueller91/In-The-Wild (`release_in_the_wild.zip`) | `python scripts/prepare_protocols.py in_the_wild` |
| ASVspoof 2021 LA eval | 7.8 GB | https://zenodo.org/records/4837263 | `python scripts/prepare_protocols.py asvspoof2021_la` |
| ASVspoof 2021 DF eval | 4 parts of 8.6 GB | https://zenodo.org/records/4835108 | `python scripts/prepare_protocols.py asvspoof2021_df --only-existing` |
| ASVspoof 2021 keys | small | https://www.asvspoof.org/index2021.html | unpack into the `keys/` folders above |
| LibriTTS test-clean | 1.2 GB | https://www.openslr.org/60/ | see `tts_generation/README.md` |

Check each link's page for the current file names and licence before downloading. Delete each
zip after unpacking: `LA.zip` plus its unpacked copy is about 15 GB.

After each download run `python scripts/check_data.py`. For ASVspoof 2019 LA it confirms the
class counts from the evaluation plan:

| Split | Bona fide | Spoofed |
|---|---|---|
| Train | 2,580 | 22,800 |
| Dev | 2,548 | 22,296 |
| Eval | 7,355 | 63,882 |
