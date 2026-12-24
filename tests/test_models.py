"""Model code: AASIST loads the released weights, the SSL extractor and classifiers have the right shapes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dfd import N_SAMPLES
from dfd.models.aasist import build_aasist, count_parameters, load_aasist
from dfd.models.backends import build_head
from dfd.models.ssl_frontend import SSLExtractor


@pytest.mark.parametrize("variant,n_params", [("AASIST", 297_866), ("AASIST-L", 85_306)])
def test_aasist_released_checkpoint(variant, n_params):
    model = load_aasist(variant)  # raises if the weights do not fit the architecture
    assert count_parameters(model) == n_params
    with torch.inference_mode():
        emb, out = model(torch.randn(2, N_SAMPLES) * 0.1)
    assert out.shape == (2, 2) and torch.isfinite(out).all()


def test_aasist_training_step_changes_weights():
    torch.manual_seed(0)
    model = build_aasist("AASIST-L").train()
    before = [p.detach().clone() for p in model.parameters()]
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    _, out = model(torch.randn(4, N_SAMPLES) * 0.1)
    loss = torch.nn.functional.cross_entropy(out, torch.tensor([0, 1, 0, 1]))
    loss.backward()
    optim.step()
    assert torch.isfinite(loss)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def tiny_ssl_model():
    """A randomly initialised wav2vec 2.0 with 4 small layers: same interface as XLS-R, no download."""
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    torch.manual_seed(0)
    return Wav2Vec2Model(Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
        conv_dim=(16, 16, 16), conv_stride=(5, 4, 4), conv_kernel=(10, 8, 8),
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2))


def test_ssl_extractor_shapes():
    ex = SSLExtractor("tiny", layers=[1, 2, 4], model=tiny_ssl_model(), normalize=True)
    out = ex(torch.randn(3, 16000))
    assert out.shape == (3, 3, 32) and out.dtype == torch.float32 and torch.isfinite(out).all()
    wav = torch.randn(2, 16000)
    assert torch.equal(ex(wav), ex(wav))  # frozen and deterministic
    with pytest.raises(ValueError):
        SSLExtractor("tiny", layers=[9], model=tiny_ssl_model())


@pytest.mark.parametrize("kind", ["mlp", "layer_attn"])
def test_heads(kind):
    head = build_head(kind, n_layers=5, dim=32, hidden=16)
    x = torch.randn(8, 5, 32) if kind == "layer_attn" else torch.randn(8, 32)
    assert head(x).shape == (8,)
    if kind == "layer_attn":
        assert head.layer_weights().sum().item() == pytest.approx(1.0)
        assert np.allclose(head.layer_weights().detach().numpy(), 0.2)  # starts uniform
