"""Pixel-domain image quality metrics: MSE, PSNR, SSIM.

All functions accept tensors in [-1, 1] (the network output range) or in
[0, 1]; pass `data_range` accordingly. Defaults assume [-1, 1] tanh outputs.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def _to_unit_range(x: torch.Tensor, in_range: tuple = (-1.0, 1.0)) -> torch.Tensor:
    lo, hi = in_range
    return ((x - lo) / (hi - lo)).clamp(0.0, 1.0)


def mse(pred: torch.Tensor, target: torch.Tensor,
        in_range: tuple = (-1.0, 1.0)) -> torch.Tensor:
    p = _to_unit_range(pred, in_range)
    t = _to_unit_range(target, in_range)
    return F.mse_loss(p, t)


def psnr(pred: torch.Tensor, target: torch.Tensor,
         in_range: tuple = (-1.0, 1.0), eps: float = 1e-10) -> torch.Tensor:
    p = _to_unit_range(pred, in_range)
    t = _to_unit_range(target, in_range)
    err = F.mse_loss(p, t)
    return 10.0 * torch.log10(1.0 / (err + eps))


def _gaussian_window(window_size: int, sigma: float, channels: int,
                     device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = g[:, None] @ g[None, :]
    return w.expand(channels, 1, window_size, window_size).contiguous()


def ssim(pred: torch.Tensor, target: torch.Tensor,
         in_range: tuple = (-1.0, 1.0), window_size: int = 11,
         sigma: float = 1.5) -> torch.Tensor:
    p = _to_unit_range(pred, in_range)
    t = _to_unit_range(target, in_range)
    c = p.size(1)
    w = _gaussian_window(window_size, sigma, c, p.device, p.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(p, w, padding=pad, groups=c)
    mu2 = F.conv2d(t, w, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(p * p, w, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(t * t, w, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(p * t, w, padding=pad, groups=c) - mu1_mu2

    C1 = (0.01) ** 2
    C2 = (0.03) ** 2
    s = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
        ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return s.mean()


@torch.no_grad()
def batch_metrics(pred: torch.Tensor, target: torch.Tensor,
                  in_range: tuple = (-1.0, 1.0)) -> Dict[str, float]:
    return {
        "mse": float(mse(pred, target, in_range).item()),
        "psnr": float(psnr(pred, target, in_range).item()),
        "ssim": float(ssim(pred, target, in_range).item()),
    }
