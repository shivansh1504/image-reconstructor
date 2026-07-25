"""Train the ResNet-GAN artwork restoration model.

Usage:
    python -m scripts.train --config configs/config.yaml
    python -m scripts.train --config configs/config.yaml --epochs 50 --batch-size 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH when run as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import build_dataloaders  # noqa: E402
from training import Trainer  # noqa: E402
from utils import set_seed, setup_logging  # noqa: E402
from utils.config import load_config, merge_overrides  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train artwork restoration GAN.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr-g", type=float, default=None)
    p.add_argument("--lr-d", type=float, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--data", type=str, default=None,
                   help="Override dataset root")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    overrides = {}
    if args.epochs is not None:        overrides["train.epochs"] = args.epochs
    if args.batch_size is not None:    overrides["data.batch_size"] = args.batch_size
    if args.lr_g is not None:          overrides["train.lr_g"] = args.lr_g
    if args.lr_d is not None:          overrides["train.lr_d"] = args.lr_d
    if args.resume is not None:        overrides["train.resume"] = args.resume
    if args.data is not None:          overrides["paths.dataset_root"] = args.data
    if args.seed is not None:          overrides["project.seed"] = args.seed
    if args.no_amp:                    overrides["train.amp"] = False
    if overrides:
        cfg = merge_overrides(cfg, overrides)

    log_dir = Path(cfg.paths.log_dir)
    setup_logging(log_dir=log_dir)
    set_seed(cfg.project.seed)

    train_loader, val_loader = build_dataloaders(cfg)
    trainer = Trainer(cfg, train_loader, val_loader)
    trainer.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
