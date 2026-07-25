"""Helper for assembling a small artwork dataset for quick experiments.

We do NOT bundle copyrighted art. This script:
  1) Looks for any user-provided images in ``--source``.
  2) Optionally downloads a tiny demo set of public-domain artwork URLs
     (Wikimedia Commons) when ``--demo`` is passed.

For real research use:
  * WikiArt:    https://www.wikiart.org/
  * Places2:    http://places2.csail.mit.edu/
  * Met OA API: https://metmuseum.github.io/
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List

import requests

# Public-domain demo images (Wikimedia Commons "Featured pictures" of paintings).
DEMO_URLS: List[str] = [
    "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Mona_Lisa%2C_by_Leonardo_da_Vinci%2C_from_C2RMF_retouched.jpg/512px-Mona_Lisa%2C_by_Leonardo_da_Vinci%2C_from_C2RMF_retouched.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/512px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/9/94/Vermeer_-_The_Milkmaid.jpg/512px-Vermeer_-_The_Milkmaid.jpg",
]


def copy_local(source: Path, dest: Path) -> int:
    if not source.exists():
        return 0
    n = 0
    dest.mkdir(parents=True, exist_ok=True)
    for p in source.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp",
                                                 ".tif", ".tiff", ".webp"}:
            shutil.copy2(p, dest / p.name)
            n += 1
    return n


def download_demo(dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, url in enumerate(DEMO_URLS):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            out = dest / f"demo_{i:03d}.jpg"
            out.write_bytes(r.content)
            n += 1
            print(f"  ✓ {out.name}")
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ {url}: {e}", file=sys.stderr)
    return n


def main() -> int:
    p = argparse.ArgumentParser(description="Assemble an artwork dataset.")
    p.add_argument("--source", type=str, default=None,
                   help="Local folder with images to copy into datasets/raw")
    p.add_argument("--dest", type=str, default="./datasets/raw",
                   help="Destination dataset folder")
    p.add_argument("--demo", action="store_true",
                   help="Download a tiny public-domain demo set")
    args = p.parse_args()

    dest = Path(args.dest)
    total = 0
    if args.source:
        n = copy_local(Path(args.source), dest)
        print(f"Copied {n} files from {args.source}")
        total += n
    if args.demo:
        print("Downloading public-domain demo artwork...")
        total += download_demo(dest)
    if total == 0:
        print("No images were added. Use --source <folder> or --demo.")
        return 1
    print(f"Done. {total} images in {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
