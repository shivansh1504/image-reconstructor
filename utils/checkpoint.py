"""Checkpoint save/load utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    path: str | Path,
    generator: torch.nn.Module,
    discriminator: Optional[torch.nn.Module] = None,
    opt_g: Optional[torch.optim.Optimizer] = None,
    opt_d: Optional[torch.optim.Optimizer] = None,
    scheduler_g: Optional[Any] = None,
    scheduler_d: Optional[Any] = None,
    scaler: Optional[Any] = None,
    epoch: int = 0,
    best_metric: float = -float("inf"),
    config: Optional[Dict[str, Any]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "best_metric": best_metric,
        "generator": generator.state_dict(),
        "config": config or {},
    }
    if discriminator is not None:
        state["discriminator"] = discriminator.state_dict()
    if opt_g is not None:
        state["opt_g"] = opt_g.state_dict()
    if opt_d is not None:
        state["opt_d"] = opt_d.state_dict()
    if scheduler_g is not None:
        state["scheduler_g"] = scheduler_g.state_dict()
    if scheduler_d is not None:
        state["scheduler_d"] = scheduler_d.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    torch.save(state, path)


def load_checkpoint(
    path: str | Path,
    generator: Optional[torch.nn.Module] = None,
    discriminator: Optional[torch.nn.Module] = None,
    opt_g: Optional[torch.optim.Optimizer] = None,
    opt_d: Optional[torch.optim.Optimizer] = None,
    scheduler_g: Optional[Any] = None,
    scheduler_d: Optional[Any] = None,
    scaler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    """Load checkpoint into provided modules. Returns the raw state dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location=map_location, weights_only=False)

    if generator is not None and "generator" in state:
        generator.load_state_dict(state["generator"], strict=strict)
    if discriminator is not None and "discriminator" in state:
        discriminator.load_state_dict(state["discriminator"], strict=strict)
    if opt_g is not None and "opt_g" in state:
        opt_g.load_state_dict(state["opt_g"])
    if opt_d is not None and "opt_d" in state:
        opt_d.load_state_dict(state["opt_d"])
    if scheduler_g is not None and "scheduler_g" in state:
        scheduler_g.load_state_dict(state["scheduler_g"])
    if scheduler_d is not None and "scheduler_d" in state:
        scheduler_d.load_state_dict(state["scheduler_d"])
    if scaler is not None and "scaler" in state:
        scaler.load_state_dict(state["scaler"])

    return state
