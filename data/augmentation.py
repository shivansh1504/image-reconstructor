"""Albumentations-free torchvision augmentation pipelines."""
from __future__ import annotations

from typing import Sequence

from torchvision import transforms as T


def build_train_transform(
    image_size: int = 256,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> T.Compose:
    return T.Compose([
        T.Resize(int(image_size * 1.15)),
        T.RandomCrop(image_size, pad_if_needed=True),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def build_eval_transform(
    image_size: int = 256,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> T.Compose:
    return T.Compose([
        T.Resize(image_size),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
