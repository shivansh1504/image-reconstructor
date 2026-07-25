"""Test dataset + degradation pipeline on a tiny synthetic dataset."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data import ArtworkDataset, DegradationPipeline
from data.degradation import DegradationConfig


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    for i in range(4):
        arr = (rng.random((128, 128, 3)) * 255).astype(np.uint8)
        Image.fromarray(arr).save(tmp_path / f"img_{i}.png")
    return tmp_path


def test_degradation_shape():
    cfg = DegradationConfig()
    pipe = DegradationPipeline(cfg)
    img = np.random.rand(64, 64, 3).astype(np.float32)
    out = pipe(img)
    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert (out >= 0).all() and (out <= 1).all()


def test_dataset_yields_pair(tiny_dataset: Path):
    ds = ArtworkDataset(root=tiny_dataset, image_size=64, train=True)
    degraded, clean = ds[0]
    assert degraded.shape == (3, 64, 64)
    assert clean.shape == (3, 64, 64)
