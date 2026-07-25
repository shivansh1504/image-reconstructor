"""PatchGAN discriminator with optional residual blocks and spectral norm."""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(in_ch: int, out_ch: int, k: int = 4, s: int = 2, p: int = 1,
          spectral: bool = True) -> nn.Module:
    layer = nn.Conv2d(in_ch, out_ch, k, s, p)
    return nn.utils.spectral_norm(layer) if spectral else layer


class DiscBlock(nn.Module):
    """Conv -> InstanceNorm -> LeakyReLU (+ optional residual refinement)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int,
                 spectral: bool = True, residual: bool = True,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.conv = _conv(in_ch, out_ch, 4, stride, 1, spectral)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.use_residual = residual
        if residual:
            self.res = nn.Sequential(
                _conv(out_ch, out_ch, 3, 1, 1, spectral),
                nn.LeakyReLU(0.2, inplace=True),
                _conv(out_ch, out_ch, 3, 1, 1, spectral),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.norm(self.conv(x)))
        x = self.dropout(x)
        if self.use_residual:
            x = x + self.res(x)
        return x


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN-style discriminator. Returns the patch logits map.

    Also exposes intermediate feature lists for feature-matching loss.
    """

    def __init__(
        self,
        in_channels: int = 6,           # concat(degraded, target_or_fake)
        base_channels: int = 64,
        n_layers: int = 3,
        use_spectral_norm: bool = True,
        use_residual: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels

        layers: List[nn.Module] = []
        layers.append(nn.Sequential(
            _conv(in_channels, base_channels, 4, 2, 1, use_spectral_norm),
            nn.LeakyReLU(0.2, inplace=True),
        ))
        ch = base_channels
        for i in range(1, n_layers):
            nxt = min(ch * 2, base_channels * 8)
            layers.append(DiscBlock(ch, nxt, stride=2,
                                    spectral=use_spectral_norm,
                                    residual=use_residual, dropout=dropout))
            ch = nxt

        nxt = min(ch * 2, base_channels * 8)
        layers.append(DiscBlock(ch, nxt, stride=1,
                                spectral=use_spectral_norm,
                                residual=use_residual, dropout=dropout))
        ch = nxt

        layers.append(_conv(ch, 1, 4, 1, 1, use_spectral_norm))
        self.blocks = nn.ModuleList(layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.InstanceNorm2d):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        feats: List[torch.Tensor] = []
        for blk in self.blocks:
            x = blk(x)
            feats.append(x)
        if return_features:
            return x, feats[:-1]
        return x


def build_discriminator(cfg, in_channels: int = 6) -> PatchDiscriminator:
    return PatchDiscriminator(
        in_channels=in_channels,
        base_channels=cfg.base_channels,
        n_layers=cfg.n_layers,
        use_spectral_norm=cfg.use_spectral_norm,
        use_residual=cfg.use_residual,
    )
