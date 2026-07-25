"""Inference utilities — load a trained generator and restore artwork."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from models import build_generator
from utils import denormalize, get_logger, load_checkpoint
from utils.config import Config, load_config


_DEFAULT_MEAN = (0.5, 0.5, 0.5)
_DEFAULT_STD = (0.5, 0.5, 0.5)


class RestorationModel:
    """Convenience wrapper around the trained generator."""

    def __init__(
        self,
        checkpoint: str | Path,
        config: str | Path | Config = "configs/config.yaml",
        device: str | torch.device | None = None,
    ) -> None:
        self.logger = get_logger()
        self.cfg = config if isinstance(config, Config) else load_config(config)
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.image_size = self.cfg.data.image_size
        self.mean = tuple(self.cfg.data.normalize_mean)
        self.std = tuple(self.cfg.data.normalize_std)

        self.model = build_generator(self.cfg.model.generator).to(self.device).eval()
        load_checkpoint(checkpoint, generator=self.model,
                        map_location=self.device, strict=False)
        self.logger.info(f"Loaded restoration model from {checkpoint}")

        self._to_tensor = T.ToTensor()
        self._normalize = T.Normalize(mean=self.mean, std=self.std)

    # ------------------------------------------------------------------
    def _preprocess(self, image: Image.Image) -> Tuple[torch.Tensor, Tuple[int, int]]:
        original_size = image.size  # (W, H)
        image = image.convert("RGB")
        # Resize so shorter side ≥ image_size, then center-crop to square
        resize = T.Compose([
            T.Resize(self.image_size),
            T.CenterCrop(self.image_size),
        ])
        x = self._normalize(self._to_tensor(resize(image))).unsqueeze(0)
        return x.to(self.device), original_size

    def _postprocess(self, x: torch.Tensor, original_size: Tuple[int, int],
                     keep_size: bool = True) -> Image.Image:
        x = denormalize(x.detach().cpu(), self.mean, self.std)
        if x.dim() == 4:
            x = x[0]
        arr = (x.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        out = Image.fromarray(arr)
        if keep_size:
            out = out.resize(original_size, Image.BICUBIC)
        return out

    # ------------------------------------------------------------------
    @torch.no_grad()
    def restore(self, image: Image.Image, keep_size: bool = True) -> Image.Image:
        x, original_size = self._preprocess(image)
        y = self.model(x)
        return self._postprocess(y, original_size, keep_size=keep_size)

    @torch.no_grad()
    def restore_tiled(self, image: Image.Image, tile: int = 256,
                      overlap: int = 32) -> Image.Image:
        """Tile-based restoration for high-resolution inputs."""
        image = image.convert("RGB")
        w, h = image.size
        arr = np.array(image).astype(np.float32) / 255.0  # H, W, 3
        out = np.zeros_like(arr)
        weight = np.zeros((h, w, 1), dtype=np.float32)

        step = tile - overlap
        for top in range(0, h, step):
            for left in range(0, w, step):
                t, l = top, left
                b, r = min(top + tile, h), min(left + tile, w)
                # Pad to tile if at boundary
                patch = arr[t:b, l:r, :]
                ph, pw, _ = patch.shape
                if ph != tile or pw != tile:
                    pad = np.zeros((tile, tile, 3), dtype=np.float32)
                    pad[:ph, :pw, :] = patch
                    patch = pad

                px = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0)
                px = self._normalize(px[0]).unsqueeze(0).to(self.device)
                py = self.model(px)
                py = denormalize(py[0].cpu(), self.mean, self.std).permute(1, 2, 0).numpy()
                out[t:b, l:r, :] += py[:b - t, :r - l, :]
                weight[t:b, l:r, :] += 1.0
        out = out / np.clip(weight, 1e-6, None)
        out = (np.clip(out, 0, 1) * 255.0).astype(np.uint8)
        return Image.fromarray(out)

    @torch.no_grad()
    def restore_batch(self, images: Sequence[Image.Image],
                      keep_size: bool = True) -> List[Image.Image]:
        results: List[Image.Image] = []
        # Process in mini-batches for GPU efficiency
        batch_size = 4
        for i in range(0, len(images), batch_size):
            chunk = images[i:i + batch_size]
            xs, sizes = [], []
            for im in chunk:
                x, sz = self._preprocess(im)
                xs.append(x)
                sizes.append(sz)
            x = torch.cat(xs, dim=0)
            y = self.model(x)
            for j in range(y.size(0)):
                results.append(self._postprocess(y[j:j + 1], sizes[j], keep_size))
        return results


def restore_image(
    input_path: str | Path,
    output_path: str | Path,
    checkpoint: str | Path,
    config: str | Path = "configs/config.yaml",
    device: str | None = None,
    tile: bool = False,
) -> Image.Image:
    """High-level helper: restore a single image file."""
    model = RestorationModel(checkpoint=checkpoint, config=config, device=device)
    img = Image.open(input_path)
    if tile:
        out = model.restore_tiled(img,
                                  tile=model.cfg.inference.tile_size,
                                  overlap=model.cfg.inference.tile_overlap)
    else:
        out = model.restore(img)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.save(output_path)
    return out


def restore_folder(
    input_dir: str | Path,
    output_dir: str | Path,
    checkpoint: str | Path,
    config: str | Path = "configs/config.yaml",
    device: str | None = None,
    extensions: Iterable[str] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
) -> List[Path]:
    model = RestorationModel(checkpoint=checkpoint, config=config, device=device)
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    exts = {e.lower() for e in extensions}
    written: List[Path] = []
    for p in sorted(input_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            try:
                out = model.restore(Image.open(p))
                rel = p.relative_to(input_dir)
                target = output_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                out.save(target)
                written.append(target)
            except Exception as e:  # noqa: BLE001
                model.logger.error(f"Failed on {p}: {e}")
    return written
