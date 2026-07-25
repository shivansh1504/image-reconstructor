"""CLI wrapper for inference.

Examples:
    python -m scripts.infer --input damaged.jpg --output restored.png
    python -m scripts.infer --input ./damaged_folder --output ./restored_folder
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference import restore_folder, restore_image  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Restore artwork images.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--checkpoint", default="./checkpoints/generator_best.pt")
    p.add_argument("--config", default="./configs/config.yaml")
    p.add_argument("--device", default=None)
    p.add_argument("--tile", action="store_true")
    args = p.parse_args()

    inp = Path(args.input)
    if inp.is_dir():
        files = restore_folder(args.input, args.output, args.checkpoint,
                               args.config, args.device)
        print(f"Wrote {len(files)} files to {args.output}")
    else:
        restore_image(args.input, args.output, args.checkpoint, args.config,
                      args.device, tile=args.tile)
        print(f"Saved restored image to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
