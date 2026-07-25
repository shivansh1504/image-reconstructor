"""Visualization helpers: tensor->image, comparison grids, training curves."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid


def denormalize(
    x: torch.Tensor,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> torch.Tensor:
    """Reverse channel-wise normalization. Accepts (C,H,W) or (N,C,H,W)."""
    mean_t = torch.tensor(mean, device=x.device).view(1, -1, 1, 1)
    std_t = torch.tensor(std, device=x.device).view(1, -1, 1, 1)
    if x.dim() == 3:
        x = x.unsqueeze(0)
        out = (x * std_t + mean_t).clamp(0, 1).squeeze(0)
    else:
        out = (x * std_t + mean_t).clamp(0, 1)
    return out


def tensor_to_pil(
    x: torch.Tensor,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> Image.Image:
    x = denormalize(x.detach().cpu(), mean, std)
    if x.dim() == 4:
        x = x[0]
    arr = (x.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def save_grid(
    tensors: torch.Tensor,
    path: str | Path,
    nrow: int = 4,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imgs = denormalize(tensors.detach().cpu(), mean, std)
    grid = make_grid(imgs, nrow=nrow, padding=2)
    arr = (grid.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)


def save_comparison(
    degraded: torch.Tensor,
    restored: torch.Tensor,
    target: Optional[torch.Tensor],
    path: str | Path,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
    max_samples: int = 8,
) -> None:
    """Side-by-side: [degraded | restored | target]."""
    n = min(max_samples, degraded.size(0))
    rows = []
    for i in range(n):
        d = denormalize(degraded[i:i + 1], mean, std)
        r = denormalize(restored[i:i + 1], mean, std)
        if target is not None:
            t = denormalize(target[i:i + 1], mean, std)
            row = torch.cat([d, r, t], dim=-1)
        else:
            row = torch.cat([d, r], dim=-1)
        rows.append(row)
    out = torch.cat(rows, dim=-2)
    save_grid(out, path, nrow=1, mean=(0.0,) * 3, std=(1.0,) * 3)  # already denorm


def plot_training_curves(
    history: dict,
    path: str | Path,
    title: str = "Training Curves",
) -> None:
    """`history` is a dict of metric_name -> list[float]."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k, v in history.items() if isinstance(v, (list, tuple)) and len(v)]
    if not keys:
        return
    n = len(keys)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows), squeeze=False)
    for idx, k in enumerate(keys):
        ax = axes[idx // cols][idx % cols]
        ax.plot(history[k], linewidth=1.5)
        ax.set_title(k)
        ax.set_xlabel("step / epoch")
        ax.grid(True, alpha=0.3)
    for idx in range(len(keys), rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_metric_bar(
    metrics: dict,
    path: str | Path,
    title: str = "Restoration Metrics",
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = list(metrics.keys())
    vals = [float(metrics[k]) for k in keys]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(keys, vals, color="#4C9AFF")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
