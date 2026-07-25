"""CLI alias for inference."""
from __future__ import annotations

import argparse
from pathlib import Path

from .inference import restore_folder, restore_image


def main() -> int:
    p = argparse.ArgumentParser(description="Restore artwork images.")
    p.add_argument("--input", required=True, help="Input image OR directory")
    p.add_argument("--output", required=True, help="Output image OR directory")
    p.add_argument("--checkpoint", default="./checkpoints/generator_best.pt")
    p.add_argument("--config", default="./configs/config.yaml")
    p.add_argument("--device", default=None)
    p.add_argument("--tile", action="store_true",
                   help="Use tiled inference for high-res inputs")
    args = p.parse_args()

    inp = Path(args.input)
    if inp.is_dir():
        written = restore_folder(args.input, args.output, args.checkpoint,
                                 args.config, args.device)
        print(f"Wrote {len(written)} files to {args.output}")
    else:
        restore_image(args.input, args.output, args.checkpoint, args.config,
                      args.device, tile=args.tile)
        print(f"Saved restored image to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
