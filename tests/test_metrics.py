"""Sanity checks for image-quality metrics."""
import torch

from metrics import psnr, ssim, mse, batch_metrics


def test_perfect_reconstruction():
    x = torch.randn(2, 3, 64, 64).clamp(-1, 1)
    assert mse(x, x).item() < 1e-6
    assert psnr(x, x).item() > 60.0
    assert abs(ssim(x, x).item() - 1.0) < 1e-4


def test_batch_metrics_keys():
    x = torch.randn(2, 3, 64, 64).clamp(-1, 1)
    y = torch.randn(2, 3, 64, 64).clamp(-1, 1)
    m = batch_metrics(x, y)
    assert set(m.keys()) == {"mse", "psnr", "ssim"}
