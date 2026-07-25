"""Validation loop: PSNR / SSIM / MSE over the val loader."""
from __future__ import annotations

from typing import Dict

import torch
from torch.utils.data import DataLoader

from metrics import batch_metrics


@torch.no_grad()
def validate(
    generator: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> Dict[str, float]:
    generator.eval()
    sums = {"mse": 0.0, "psnr": 0.0, "ssim": 0.0}
    count = 0
    for i, (degraded, clean) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        degraded = degraded.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        pred = generator(degraded)
        m = batch_metrics(pred, clean, in_range=(-1.0, 1.0))
        for k, v in m.items():
            sums[k] += v
        count += 1
    if count == 0:
        return {k: float("nan") for k in sums}
    return {k: v / count for k, v in sums.items()}
