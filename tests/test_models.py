"""Smoke tests: forward shapes for generator + discriminator."""
import torch
import pytest

from models import build_generator, build_discriminator
from utils.config import Config


def _gen_cfg(backbone="resnet34", attn=True):
    return Config({
        "encoder_backbone": backbone,
        "pretrained": False,        # avoid network downloads in CI
        "base_channels": 32,        # smaller for speed
        "use_attention": attn,
        "out_activation": "tanh",
    })


def _disc_cfg():
    return Config({
        "base_channels": 32,
        "n_layers": 3,
        "use_spectral_norm": True,
        "use_residual": True,
    })


@pytest.mark.parametrize("backbone", ["resnet18", "resnet34"])
def test_generator_forward(backbone):
    G = build_generator(_gen_cfg(backbone=backbone))
    x = torch.randn(2, 3, 256, 256)
    y = G(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_discriminator_forward():
    D = build_discriminator(_disc_cfg(), in_channels=6)
    x = torch.randn(2, 6, 256, 256)
    out = D(x)
    assert out.dim() == 4
    out2, feats = D(x, return_features=True)
    assert out.shape == out2.shape
    assert len(feats) > 0
