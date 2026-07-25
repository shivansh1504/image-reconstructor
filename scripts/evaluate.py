"""Evaluate a trained generator on a validation set.

Reports PSNR / SSIM / MSE / FID and writes a metrics bar chart.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from data import build_dataloaders  # noqa: E402
from metrics import FIDCalculator  # noqa: E402
from models import build_generator  # noqa: E402
from training import validate  # noqa: E402
from utils import load_checkpoint, set_seed, setup_logging  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.visualization import plot_metric_bar  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate restoration model.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--checkpoint", default="./checkpoints/generator_best.pt")
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--skip-fid", action="store_true")
    p.add_argument("--out", default="./outputs/eval")
    args = p.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir)
    set_seed(cfg.project.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, val_loader = build_dataloaders(cfg)

    G = build_generator(cfg.model.generator).to(device).eval()
    load_checkpoint(args.checkpoint, generator=G, map_location=device, strict=False)

    metrics = validate(G, val_loader, device, max_batches=args.max_batches)
    print("Pixel-domain metrics:")
    for k, v in metrics.items():
        print(f"  {k.upper():>5}: {v:.5f}")

    if not args.skip_fid:
        fid_calc = FIDCalculator(device=device)
        with torch.no_grad():
            for i, (degraded, clean) in enumerate(val_loader):
                if args.max_batches is not None and i >= args.max_batches:
                    break
                degraded = degraded.to(device)
                clean = clean.to(device)
                fake = G(degraded)
                fid_calc.update(fake, clean)
        fid = fid_calc.compute()
        metrics["fid"] = fid
        print(f"  FID  : {fid:.3f}")

    with (out_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    plot_metric_bar(
        {k.upper(): v for k, v in metrics.items()},
        out_dir / "metrics.png",
        title="Restoration Quality",
    )
    print(f"Saved metrics to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
