"""Frozen self-supervised front-end (XLS-R 300M, WavLM Base+) used as a feature extractor.

For each clip it returns the time-average of the chosen transformer layers: [n_layers, dim].
The model is never trained, so this runs once per clip and the result is cached to disk
(see extract_embeddings.py).
"""

from __future__ import annotations

import torch

MODELS = {
    "xlsr300m": {"hf_id": "facebook/wav2vec2-xls-r-300m", "layers": [4, 8, 12, 16, 24],
                 "normalize": True},
    "wavlm_base_plus": {"hf_id": "microsoft/wavlm-base-plus", "layers": [3, 6, 8, 10, 12],
                        "normalize": False},
}


class SSLExtractor:
    """Wraps a Hugging Face speech model. Layer 0 is the CNN output; 1..N are transformer layers."""

    def __init__(self, name: str = "xlsr300m", layers: list[int] | None = None,
                 device: str | torch.device = "cpu", fp16: bool = True, model=None,
                 normalize: bool | None = None):
        spec = MODELS.get(name, {})
        if model is None:
            from transformers import AutoModel

            model = AutoModel.from_pretrained(spec.get("hf_id", name))
        self.name = name
        self.layers = list(layers or spec.get("layers") or [model.config.num_hidden_layers])
        if max(self.layers) > model.config.num_hidden_layers:
            raise ValueError(f"{name} has only {model.config.num_hidden_layers} layers")
        # Whether the model was pretrained on zero-mean, unit-variance waveforms.
        self.normalize = spec.get("normalize", True) if normalize is None else normalize
        self.device = torch.device(device)
        self.fp16 = fp16 and self.device.type == "cuda"
        self.model = model.to(self.device).eval()
        if self.fp16:
            self.model = self.model.half()
        self.dim = model.config.hidden_size

    @torch.inference_mode()
    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [batch, samples] at 16 kHz, all the same length. Returns [batch, n_layers, dim]."""
        wav = wav.to(self.device, dtype=torch.float32)
        if self.normalize:
            wav = (wav - wav.mean(dim=1, keepdim=True)) / (wav.std(dim=1, keepdim=True) + 1e-7)
        if self.fp16:
            wav = wav.half()
        hidden = self.model(wav, output_hidden_states=True).hidden_states
        pooled = torch.stack([hidden[i].float().mean(dim=1) for i in self.layers], dim=1)
        return pooled.cpu()
