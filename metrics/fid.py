"""Frechet Inception Distance using torchvision Inception V3.

Computes activation statistics (mu, sigma) for two image sets and returns
FID = ||mu_r - mu_g||^2 + Tr(C_r + C_g - 2 (C_r C_g)^{1/2}).
"""
from __future__ import annotations

from typing import Iterable, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
from torchvision import models


class _InceptionFeatures(nn.Module):
    """Wraps inception_v3 to output the 2048-d pool3 feature."""

    def __init__(self) -> None:
        super().__init__()
        try:
            net = models.inception_v3(weights="DEFAULT", aux_logits=True)
        except TypeError:
            net = models.inception_v3(pretrained=True, aux_logits=True)
        net.fc = nn.Identity()
        net.AuxLogits = None
        self.net = net.eval()
        for p in self.net.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expect x in [-1, 1]; remap to [0, 1] then ImageNet-normalize.
        x = (x + 1.0) * 0.5
        x = (x - self.mean) / self.std
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        return self.net(x)


def _calc_stats(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = feats.mean(axis=0)
    sigma = np.cov(feats, rowvar=False)
    return mu, sigma


def _frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)


class FIDCalculator:
    """Streaming FID. Accepts batches of tensors in [-1, 1]."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.model = _InceptionFeatures().to(self.device).eval()
        self.real_feats: List[np.ndarray] = []
        self.fake_feats: List[np.ndarray] = []

    def reset(self) -> None:
        self.real_feats.clear()
        self.fake_feats.clear()

    @torch.no_grad()
    def update(self, fake: torch.Tensor, real: torch.Tensor) -> None:
        fake = fake.to(self.device, non_blocking=True)
        real = real.to(self.device, non_blocking=True)
        self.fake_feats.append(self.model(fake).cpu().numpy())
        self.real_feats.append(self.model(real).cpu().numpy())

    def compute(self) -> float:
        if not self.real_feats or not self.fake_feats:
            return float("nan")
        rf = np.concatenate(self.real_feats, axis=0)
        ff = np.concatenate(self.fake_feats, axis=0)
        mu_r, s_r = _calc_stats(rf)
        mu_f, s_f = _calc_stats(ff)
        return _frechet_distance(mu_r, s_r, mu_f, s_f)


@torch.no_grad()
def compute_fid(real_loader: Iterable, fake_provider, device: str = "cpu",
                max_batches: int | None = None) -> float:
    """Convenience helper.

    Args:
        real_loader: iterable yielding (degraded, clean) batches.
        fake_provider: callable taking degraded -> generated tensor.
    """
    calc = FIDCalculator(device)
    for i, (degraded, clean) in enumerate(real_loader):
        if max_batches is not None and i >= max_batches:
            break
        fake = fake_provider(degraded.to(device))
        calc.update(fake, clean.to(device))
    return calc.compute()
