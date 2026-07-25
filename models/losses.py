"""Loss functions for adversarial restoration training."""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ---------------------------------------------------------------------------
# Adversarial loss
# ---------------------------------------------------------------------------
class GANLoss(nn.Module):
    """LSGAN / vanilla / hinge GAN losses with a single API."""

    def __init__(self, mode: str = "lsgan") -> None:
        super().__init__()
        self.mode = mode
        if mode == "lsgan":
            self.loss = nn.MSELoss()
        elif mode == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        elif mode == "hinge":
            self.loss = None
        else:
            raise ValueError(f"Unknown GAN mode: {mode}")

    def __call__(self, pred: torch.Tensor, target_is_real: bool,
                 for_discriminator: bool = False) -> torch.Tensor:
        if self.mode == "hinge":
            if for_discriminator:
                if target_is_real:
                    return F.relu(1.0 - pred).mean()
                return F.relu(1.0 + pred).mean()
            # generator: maximize pred
            return -pred.mean()
        target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
        return self.loss(pred, target)


# ---------------------------------------------------------------------------
# Perceptual (VGG19) loss
# ---------------------------------------------------------------------------
class _VGGFeatures(nn.Module):
    """Extract activations from VGG19 at named ReLU layers."""

    NAME_TO_INDEX = {
        "relu1_2": 3,
        "relu2_2": 8,
        "relu3_3": 15,
        "relu4_3": 22,
        "relu5_3": 29,
    }

    def __init__(self, layers: Sequence[str]) -> None:
        super().__init__()
        try:
            vgg = models.vgg19(weights="DEFAULT").features
        except TypeError:
            vgg = models.vgg19(pretrained=True).features
        max_idx = max(self.NAME_TO_INDEX[l] for l in layers)
        self.layers = layers
        self.indices = {self.NAME_TO_INDEX[l]: l for l in layers}
        self.slice = nn.Sequential(*[vgg[i] for i in range(max_idx + 1)])
        for p in self.parameters():
            p.requires_grad = False

        # ImageNet normalization (input is in [-1, 1] tanh space)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _to_imagenet(self, x: torch.Tensor) -> torch.Tensor:
        # x in [-1, 1] -> [0, 1] -> ImageNet normalized
        x = (x + 1.0) * 0.5
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self._to_imagenet(x)
        out: Dict[str, torch.Tensor] = {}
        for i, layer in enumerate(self.slice):
            x = layer(x)
            if i in self.indices:
                out[self.indices[i]] = x
        return out


class PerceptualLoss(nn.Module):
    """L1 distance between VGG19 feature activations of pred & target."""

    def __init__(self, layers: Sequence[str] = ("relu1_2", "relu2_2",
                                                 "relu3_3", "relu4_3"),
                 weights: Sequence[float] | None = None) -> None:
        super().__init__()
        self.vgg = _VGGFeatures(layers)
        self.vgg.eval()
        if weights is None:
            weights = [1.0] * len(layers)
        assert len(weights) == len(layers)
        self.weights = list(weights)
        self.layers = list(layers)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tgt_feats = self.vgg(target)
        pred_feats = self.vgg(pred)
        loss = pred.new_tensor(0.0)
        for w, layer in zip(self.weights, self.layers):
            loss = loss + w * F.l1_loss(pred_feats[layer], tgt_feats[layer])
        return loss


# ---------------------------------------------------------------------------
# Differentiable SSIM loss (1 - SSIM)
# ---------------------------------------------------------------------------
def _gaussian_window(window_size: int, sigma: float, channels: int,
                     device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = g[:, None] @ g[None, :]
    return w.expand(channels, 1, window_size, window_size).contiguous()


class SSIMLoss(nn.Module):
    """SSIM loss expecting inputs in [-1, 1]; internally remaps to [0, 1]."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5,
                 channels: int = 3, data_range: float = 1.0) -> None:
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.channels = channels
        self.data_range = data_range
        self._window = None

    def _get_window(self, x: torch.Tensor) -> torch.Tensor:
        if self._window is None or self._window.device != x.device or self._window.dtype != x.dtype:
            self._window = _gaussian_window(self.window_size, self.sigma,
                                            self.channels, x.device, x.dtype)
        return self._window

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = (pred + 1.0) * 0.5
        target = (target + 1.0) * 0.5
        w = self._get_window(pred)
        c = self.channels
        pad = self.window_size // 2

        mu1 = F.conv2d(pred, w, padding=pad, groups=c)
        mu2 = F.conv2d(target, w, padding=pad, groups=c)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        sigma1_sq = F.conv2d(pred * pred, w, padding=pad, groups=c) - mu1_sq
        sigma2_sq = F.conv2d(target * target, w, padding=pad, groups=c) - mu2_sq
        sigma12 = F.conv2d(pred * target, w, padding=pad, groups=c) - mu1_mu2

        C1 = (0.01 * self.data_range) ** 2
        C2 = (0.03 * self.data_range) ** 2
        ssim = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return 1.0 - ssim.mean()


# ---------------------------------------------------------------------------
# Composite restoration loss (combines all of the above)
# ---------------------------------------------------------------------------
class CompositeRestorationLoss(nn.Module):
    """L1 + Perceptual + SSIM. Adversarial / FM are computed in the trainer."""

    def __init__(
        self,
        lambda_l1: float = 100.0,
        lambda_perceptual: float = 10.0,
        lambda_ssim: float = 5.0,
        vgg_layers: Sequence[str] = ("relu1_2", "relu2_2", "relu3_3", "relu4_3"),
    ) -> None:
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_perceptual = lambda_perceptual
        self.lambda_ssim = lambda_ssim
        self.l1 = nn.L1Loss()
        self.perceptual = PerceptualLoss(layers=vgg_layers) if lambda_perceptual > 0 else None
        self.ssim = SSIMLoss() if lambda_ssim > 0 else None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        l1 = self.l1(pred, target)
        out["l1"] = l1
        total = self.lambda_l1 * l1
        if self.perceptual is not None:
            p = self.perceptual(pred, target)
            out["perceptual"] = p
            total = total + self.lambda_perceptual * p
        if self.ssim is not None:
            s = self.ssim(pred, target)
            out["ssim"] = s
            total = total + self.lambda_ssim * s
        out["recon_total"] = total
        return out


def feature_matching_loss(real_feats: List[torch.Tensor],
                          fake_feats: List[torch.Tensor]) -> torch.Tensor:
    """L1 distance between intermediate discriminator features."""
    loss = real_feats[0].new_tensor(0.0)
    n = min(len(real_feats), len(fake_feats))
    for i in range(n):
        loss = loss + F.l1_loss(fake_feats[i], real_feats[i].detach())
    return loss / max(n, 1)
