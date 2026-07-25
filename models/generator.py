"""Modified U-Net generator with a pretrained ResNet encoder.

Architecture (256x256 input):

    Input (B, 3, 256, 256)
      └─ ResNet stem      → e0 (B,  64, 128, 128)
      └─ layer1           → e1 (B,  64,  64,  64)
      └─ layer2           → e2 (B, 128,  32,  32)
      └─ layer3           → e3 (B, 256,  16,  16)
      └─ layer4           → e4 (B, 512,   8,   8)   (bottleneck)

Decoder uses transposed-conv up-blocks with skip connections,
residual refinement and CBAM attention. ResNet50 is supported via
channel adapters that convert (256, 512, 1024, 2048) features to
the (64, 128, 256, 512) skip widths.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .attention import CBAM, SelfAttention2d


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, channels: int, norm: str = "bn") -> None:
        super().__init__()
        Norm = nn.BatchNorm2d if norm == "bn" else nn.InstanceNorm2d
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            Norm(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            Norm(channels),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.body(x))


class UpBlock(nn.Module):
    """Transposed-conv upsampling + skip concat + residual + (optional) CBAM."""

    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False)
        self.norm_up = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)

        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.refine = ResidualBlock(out_ch)
        self.attn = CBAM(out_ch) if use_attention else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.act(self.norm_up(self.up(x)))
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                              align_corners=False)
        x = self.fuse(torch.cat([x, skip], dim=1))
        x = self.refine(x)
        x = self.attn(x)
        return x


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------
class ResNetEncoder(nn.Module):
    """Wraps torchvision ResNet, exposing intermediate feature maps."""

    SUPPORTED = {"resnet18", "resnet34", "resnet50"}

    def __init__(self, backbone: str = "resnet34", pretrained: bool = True) -> None:
        super().__init__()
        if backbone not in self.SUPPORTED:
            raise ValueError(f"Unsupported backbone: {backbone}")

        weights = "DEFAULT" if pretrained else None
        try:
            net = getattr(models, backbone)(weights=weights)
        except TypeError:
            # Older torchvision API
            net = getattr(models, backbone)(pretrained=pretrained)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)  # /2
        self.pool = net.maxpool                                  # /2
        self.layer1 = net.layer1                                 # /4
        self.layer2 = net.layer2                                 # /8
        self.layer3 = net.layer3                                 # /16
        self.layer4 = net.layer4                                 # /32

        if backbone == "resnet50":
            self.feat_channels = (64, 256, 512, 1024, 2048)
        else:  # resnet18 / resnet34
            self.feat_channels = (64, 64, 128, 256, 512)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        e0 = self.stem(x)        # (B, 64,  H/2, W/2)
        x1 = self.pool(e0)       # (B, 64,  H/4, W/4)
        e1 = self.layer1(x1)     # (B, c1, H/4,  W/4)
        e2 = self.layer2(e1)     # (B, c2, H/8,  W/8)
        e3 = self.layer3(e2)     # (B, c3, H/16, W/16)
        e4 = self.layer4(e3)     # (B, c4, H/32, W/32)
        return [e0, e1, e2, e3, e4]


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------
class ResNetUNetGenerator(nn.Module):
    """Modified U-Net generator with ResNet encoder + attention decoder."""

    def __init__(
        self,
        encoder_backbone: str = "resnet34",
        pretrained: bool = True,
        base_channels: int = 64,
        use_attention: bool = True,
        out_activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.encoder = ResNetEncoder(encoder_backbone, pretrained)
        e_ch = self.encoder.feat_channels  # (c0, c1, c2, c3, c4)
        bc = base_channels

        # Adapters normalize encoder feature widths to (bc, bc, 2bc, 4bc, 8bc)
        target = (bc, bc, 2 * bc, 4 * bc, 8 * bc)
        self.adapters = nn.ModuleList([
            nn.Conv2d(e_ch[i], target[i], 1, bias=False) for i in range(5)
        ])

        # Bottleneck refinement + self-attention
        self.bottleneck = nn.Sequential(
            ResidualBlock(target[4]),
            ResidualBlock(target[4]),
        )
        self.bottleneck_attn = SelfAttention2d(target[4]) if use_attention else nn.Identity()

        # Decoder: progressively upsample, concatenating skips
        self.up4 = UpBlock(target[4], target[3], target[3], use_attention)  # /16
        self.up3 = UpBlock(target[3], target[2], target[2], use_attention)  # /8
        self.up2 = UpBlock(target[2], target[1], target[1], use_attention)  # /4
        self.up1 = UpBlock(target[1], target[0], target[0], use_attention)  # /2

        # Final upsampling back to input resolution
        self.up0 = nn.Sequential(
            nn.ConvTranspose2d(target[0], bc, 4, 2, 1, bias=False),
            nn.BatchNorm2d(bc),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(bc),
        )

        out_layers = [nn.Conv2d(bc, 3, 7, 1, 3)]
        if out_activation == "tanh":
            out_layers.append(nn.Tanh())
        elif out_activation == "sigmoid":
            out_layers.append(nn.Sigmoid())
        self.head = nn.Sequential(*out_layers)

        # Init only decoder/adapter/head; encoder stays pretrained.
        self._init_weights()

    def _init_weights(self) -> None:
        for m in [self.adapters, self.bottleneck, self.up4, self.up3,
                  self.up2, self.up1, self.up0, self.head]:
            for sub in m.modules():
                if isinstance(sub, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.kaiming_normal_(sub.weight, a=0.2,
                                            nonlinearity="leaky_relu")
                    if sub.bias is not None:
                        nn.init.zeros_(sub.bias)
                elif isinstance(sub, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                    if sub.weight is not None:
                        nn.init.ones_(sub.weight)
                    if sub.bias is not None:
                        nn.init.zeros_(sub.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        s0, s1, s2, s3, s4 = [self.adapters[i](feats[i]) for i in range(5)]

        b = self.bottleneck(s4)
        b = self.bottleneck_attn(b)

        d3 = self.up4(b, s3)
        d2 = self.up3(d3, s2)
        d1 = self.up2(d2, s1)
        d0 = self.up1(d1, s0)
        out = self.up0(d0)
        if out.shape[-2:] != x.shape[-2:]:
            out = F.interpolate(out, size=x.shape[-2:], mode="bilinear",
                                align_corners=False)
        return self.head(out)


def build_generator(cfg) -> ResNetUNetGenerator:
    """Construct generator from config dict / Config object."""
    return ResNetUNetGenerator(
        encoder_backbone=cfg.encoder_backbone,
        pretrained=cfg.pretrained,
        base_channels=cfg.base_channels,
        use_attention=cfg.use_attention,
        out_activation=cfg.out_activation,
    )
