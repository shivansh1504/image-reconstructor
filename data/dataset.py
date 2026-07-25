"""Artwork restoration dataset.

Each sample yields (degraded, clean) tensor pair, both normalized.
The degradation is applied on-the-fly in numpy (post-augmentation,
pre-normalization) so the *clean* tensor is the target.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms as T

from .augmentation import build_eval_transform, build_train_transform
from .degradation import DegradationConfig, DegradationPipeline


def _list_images(root: Path, exts: Sequence[str]) -> List[Path]:
    files: List[Path] = []
    exts_lc = {e.lower() for e in exts}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts_lc:
            files.append(p)
    return sorted(files)


class ArtworkDataset(Dataset):
    """Loads clean artwork images and applies synthetic degradation."""

    def __init__(
        self,
        root: str | Path,
        image_size: int = 256,
        train: bool = True,
        extensions: Sequence[str] = (".jpg", ".jpeg", ".png", ".bmp",
                                     ".tif", ".tiff", ".webp"),
        mean: Sequence[float] = (0.5, 0.5, 0.5),
        std: Sequence[float] = (0.5, 0.5, 0.5),
        degradation: Optional[DegradationPipeline] = None,
        transform: Optional[Callable] = None,
        cache: bool = False,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")
        self.files = _list_images(self.root, extensions)
        if len(self.files) == 0:
            raise RuntimeError(f"No images found under {self.root}")
        self.image_size = image_size
        self.train = train
        self.mean = mean
        self.std = std
        self.degradation = degradation or DegradationPipeline()
        self.transform = transform or (
            build_train_transform(image_size, mean, std) if train
            else build_eval_transform(image_size, mean, std)
        )
        self._normalize = T.Normalize(mean=mean, std=std)
        self._to_tensor = T.ToTensor()
        self.cache = cache
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.files)

    def _load_pil(self, idx: int) -> Image.Image:
        if self.cache and idx in self._cache:
            return self._cache[idx]
        img = Image.open(self.files[idx]).convert("RGB")
        if self.cache:
            self._cache[idx] = img
        return img

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self._load_pil(idx)

        # Spatial / color augmentation, but stop before normalization so we
        # can apply pixel-domain degradation in numpy.
        clean_t = self.transform(img)  # (3, H, W) normalized

        # Reverse normalization to get [0, 1] for degradation.
        mean = torch.tensor(self.mean).view(3, 1, 1)
        std = torch.tensor(self.std).view(3, 1, 1)
        clean01 = (clean_t * std + mean).clamp(0, 1)
        clean_np = clean01.permute(1, 2, 0).numpy().astype(np.float32)

        degraded_np = self.degradation(clean_np)
        degraded_t = torch.from_numpy(degraded_np).permute(2, 0, 1).contiguous()
        degraded_t = self._normalize(degraded_t)

        return degraded_t, clean_t


def build_dataloaders(
    cfg,
    train_root: Optional[str | Path] = None,
    val_root: Optional[str | Path] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Build train and val loaders.

    If `val_root` is None, the dataset under `train_root` (or
    cfg.paths.dataset_root) is split with `cfg.data.val_split`.
    """
    train_root = Path(train_root) if train_root else Path(cfg.paths.dataset_root)
    deg_pipeline = DegradationPipeline(DegradationConfig(**dict(cfg.degradation)))

    full_train_ds = ArtworkDataset(
        root=train_root,
        image_size=cfg.data.image_size,
        train=True,
        extensions=cfg.data.extensions,
        mean=cfg.data.normalize_mean,
        std=cfg.data.normalize_std,
        degradation=deg_pipeline,
        cache=cfg.data.cache,
    )

    if val_root is None:
        val_size = max(1, int(len(full_train_ds) * cfg.data.val_split))
        train_size = len(full_train_ds) - val_size
        gen = torch.Generator().manual_seed(cfg.project.seed)
        train_ds, val_subset = random_split(full_train_ds, [train_size, val_size],
                                            generator=gen)
        # Wrap val with eval transform for stable evaluation
        val_ds = _ValSubset(full_train_ds, val_subset.indices, cfg)
    else:
        train_ds = full_train_ds
        val_ds = ArtworkDataset(
            root=val_root,
            image_size=cfg.data.image_size,
            train=False,
            extensions=cfg.data.extensions,
            mean=cfg.data.normalize_mean,
            std=cfg.data.normalize_std,
            degradation=deg_pipeline,
            cache=cfg.data.cache,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=True,
        persistent_workers=cfg.data.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, cfg.data.batch_size // 2),
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        drop_last=False,
        persistent_workers=cfg.data.num_workers > 0,
    )
    return train_loader, val_loader


class _ValSubset(Dataset):
    """Wraps random_split indices but uses deterministic eval transform."""

    def __init__(self, base: ArtworkDataset, indices: Sequence[int], cfg):
        self.base_files = [base.files[i] for i in indices]
        self.image_size = base.image_size
        self.mean = base.mean
        self.std = base.std
        self.transform = build_eval_transform(base.image_size, base.mean, base.std)
        self._normalize = T.Normalize(mean=base.mean, std=base.std)
        self.degradation = base.degradation

    def __len__(self) -> int:
        return len(self.base_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.base_files[idx]).convert("RGB")
        clean_t = self.transform(img)
        mean = torch.tensor(self.mean).view(3, 1, 1)
        std = torch.tensor(self.std).view(3, 1, 1)
        clean01 = (clean_t * std + mean).clamp(0, 1)
        degraded_np = self.degradation(clean01.permute(1, 2, 0).numpy().astype(np.float32))
        degraded_t = torch.from_numpy(degraded_np).permute(2, 0, 1).contiguous()
        degraded_t = self._normalize(degraded_t)
        return degraded_t, clean_t
