"""Gradio demo: upload or record a clip, get a bona fide / spoof decision. Runs on CPU.

    python demo/app.py

The released AASIST checkpoints work straight away. Models trained with dfd.train_backend or
dfd.train_aasist show up in the list too. The first XLS-R run downloads 1.2 GB.
"""

from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import torch

from dfd import N_SAMPLES, SAMPLE_RATE
from dfd.audio import fix_length, load_audio
from dfd.metrics import compute_eer
from dfd.models.aasist import load_aasist
from dfd.models.ssl_frontend import SSLExtractor
from dfd.scoring import DEV_SET, load_scores, scores_path, split_scores
from dfd.utils import RESULTS_DIR

# Trained classifiers on speech features: name -> run folder (the seed with the best dev EER)
SSL_MODELS = {
    "XLS-R + augmentation (E4)": "e4_combined__seed0",
    "WavLM, layer 3 (E2)": "e2_wavlm_L3__seed0",
}
# AASIST models: name -> (variant, checkpoint, score folder with its dev-set scores)
AASIST_MODELS = {
    "AASIST (released checkpoint)": ("AASIST", "pretrained", "aasist_pretrained"),
    "AASIST-L (released checkpoint)": ("AASIST-L", "pretrained", "aasist_l_pretrained"),
}
for _ckpt in sorted(RESULTS_DIR.glob("runs/*/final.pt")):
    _variant = torch.load(_ckpt, map_location="cpu", weights_only=False).get("variant", "AASIST-L")
    AASIST_MODELS[f"{_ckpt.parent.name} (trained here)"] = (_variant, str(_ckpt), _ckpt.parent.name)
SSL_MODELS = {k: v for k, v in SSL_MODELS.items() if (RESULTS_DIR / "runs" / v / "backend.joblib").exists()}
MODELS = {**SSL_MODELS, **{k: v[2] for k, v in AASIST_MODELS.items()}}  # name -> score folder


@lru_cache(maxsize=1)
def _extractor(name: str) -> SSLExtractor:
    return SSLExtractor(name)


@lru_cache(maxsize=4)
def _scorer(name: str):
    """A function from a batch of 4 s windows to one score per window (higher = more likely real)."""
    if name in SSL_MODELS:
        backend = joblib.load(RESULTS_DIR / "runs" / SSL_MODELS[name] / "backend.joblib")
        extract = _extractor(backend.cfg["ssl_model"])
        return lambda x: backend.score(extract(x).numpy())
    variant, checkpoint, _ = AASIST_MODELS[name]
    model = load_aasist(variant, checkpoint, "cpu")
    return lambda x: model(x)[1][:, 1].numpy()


@lru_cache(maxsize=8)
def _threshold(name: str) -> float | None:
    """EER threshold on ASVspoof 2019 LA dev, if that set has been scored for this model."""
    path = scores_path(MODELS[name], DEV_SET)
    return compute_eer(*split_scores(load_scores(path)))[1] if path.exists() else None


@torch.inference_mode()
def window_scores(scorer, x: np.ndarray, hop_s: float = 2.0) -> np.ndarray:
    """One score per 4 s window (2 s hop), so long clips are judged whole."""
    hop = int(hop_s * SAMPLE_RATE)
    starts = list(range(0, max(len(x) - N_SAMPLES, 0) + 1, hop)) or [0]
    windows = [fix_length(x[s:s + N_SAMPLES]) for s in starts]
    return np.concatenate([scorer(torch.from_numpy(np.stack(windows[i:i + 4])))
                           for i in range(0, len(windows), 4)])


def predict(audio_path: str | None, model_name: str):
    if not audio_path:
        return {}, "Upload or record a clip first."
    x = load_audio(audio_path)
    if len(x) < SAMPLE_RATE // 2:
        return {}, "The clip is too short: please use at least half a second of speech."
    scores = window_scores(_scorer(model_name), x)
    score, thr = float(scores.mean()), _threshold(model_name)
    margin = score - (thr if thr is not None else 0.0)
    is_real = margin >= 0
    p_real = 1 / (1 + float(np.exp(-margin)))  # 50% sits exactly on the threshold
    rule = (f"score {score:.2f}, threshold {thr:.2f} (set on ASVspoof 2019 LA dev)" if thr is not None
            else f"score {score:.2f}, no dev-set threshold available, so 0 is used")
    note = (f"**Decision: {'bona fide (real speech)' if is_real else 'spoof (synthetic speech)'}**\n\n"
            f"{len(x) / SAMPLE_RATE:.1f} s of audio, {len(scores)} window(s); {rule}.\n\n"
            "This detector was trained on ASVspoof 2019 LA. On audio from newer voice-cloning "
            "systems, phone calls or compressed files it is often wrong, which is exactly what "
            "this project measures. Do not use it to make real decisions.")
    return {"bona fide": p_real, "spoof": 1 - p_real}, note


def build():
    import gradio as gr

    with gr.Blocks(title="Voice Deepfake Detection") as app:
        gr.Markdown("# Voice Deepfake Detection\nUpload a speech clip to check whether it is real or synthetic.")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Speech clip")
                model = gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="Model")
                button = gr.Button("Analyse", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=2, label="Result")
                note = gr.Markdown()
        button.click(predict, [audio, model], [label, note])
    return app


if __name__ == "__main__":
    build().launch()
