"""Check that the environment is ready: Python, GPU, libraries, ffmpeg codecs, AASIST weights.

    python scripts/check_env.py
"""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
import sys


def main() -> None:
    ok = True
    print(f"Python {sys.version.split()[0]}")
    import torch

    if torch.cuda.is_available():
        gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"PyTorch {torch.__version__}: GPU {torch.cuda.get_device_name(0)} ({gb:.1f} GB)")
    else:
        print(f"PyTorch {torch.__version__}: no GPU found, everything will run on the CPU")
    for mod in ["numpy", "scipy", "pandas", "sklearn", "soundfile", "yaml", "transformers",
                "matplotlib", "joblib", "gradio", "dfd"]:
        try:
            m = importlib.import_module(mod)
            print(f"  {mod} {getattr(m, '__version__', '')}")
        except ImportError as e:
            ok = False
            print(f"  MISSING {mod}: {e}" + ("  -> run `pip install -e .`" if mod == "dfd" else ""))
    for optional in ["wandb", "captum"]:
        found = importlib.util.find_spec(optional) is not None
        print(f"  {optional}: {'installed' if found else 'not installed (optional)'}")

    from dfd.utils import ffmpeg_exe

    exe = ffmpeg_exe()
    encoders = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    missing = [c for c in ["libmp3lame", "libopus", "aac", "pcm_mulaw", "pcm_alaw", "g722"]
               if c not in encoders]
    print(f"ffmpeg: {exe}" + (f"  MISSING encoders: {missing}" if missing else "  (all codecs present)"))
    ok &= not missing

    from dfd.models.aasist import count_parameters, load_aasist

    for variant in ("AASIST", "AASIST-L"):
        model = load_aasist(variant)
        print(f"{variant}: released checkpoint loads ({count_parameters(model):,} parameters)")
    free = shutil.disk_usage(".").free / 2**30
    print(f"Free disk: {free:.0f} GB" + ("  (low: ASVspoof 2019 LA needs about 15 GB unpacked)" if free < 20 else ""))
    print("\nEnvironment ready." if ok else "\nFix the problems above first.")


if __name__ == "__main__":
    main()
