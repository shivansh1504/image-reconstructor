"""Synthetic degradation pipeline for cultural-heritage artwork.

Operates on numpy arrays in [0, 1], shape (H, W, 3), float32.
Effects: cracks, scratches, gaussian noise, motion/gauss blur, missing
regions (irregular masks), color fading, JPEG artifacts, dust spots,
text overlays. Each effect is applied stochastically per sample.
"""
from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class DegradationConfig:
    prob_crack: float = 0.6
    prob_scratch: float = 0.6
    prob_noise: float = 0.7
    prob_blur: float = 0.4
    prob_missing: float = 0.5
    prob_fade: float = 0.5
    prob_jpeg: float = 0.4
    prob_dust: float = 0.5
    prob_text: float = 0.2
    max_cracks: int = 12
    max_scratches: int = 18
    max_dust: int = 50
    noise_sigma_range: Tuple[float, float] = (0.01, 0.08)
    blur_kernel_range: Tuple[int, int] = (3, 9)
    jpeg_quality_range: Tuple[int, int] = (25, 70)
    fade_strength_range: Tuple[float, float] = (0.05, 0.30)
    missing_max_holes: int = 4
    missing_max_size: int = 64


class DegradationPipeline:
    """Composable, stochastic degradation that mimics aged artwork."""

    def __init__(self, cfg: DegradationConfig | None = None) -> None:
        self.cfg = cfg or DegradationConfig()

    # -------- public ----------------------------------------------------
    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Apply pipeline. Input/output: float32 (H, W, 3) in [0, 1]."""
        out = img.copy()
        out = np.clip(out, 0.0, 1.0).astype(np.float32)

        if random.random() < self.cfg.prob_fade:
            out = self._color_fade(out)
        if random.random() < self.cfg.prob_crack:
            out = self._add_cracks(out)
        if random.random() < self.cfg.prob_scratch:
            out = self._add_scratches(out)
        if random.random() < self.cfg.prob_dust:
            out = self._add_dust(out)
        if random.random() < self.cfg.prob_text:
            out = self._add_text_overlay(out)
        if random.random() < self.cfg.prob_blur:
            out = self._add_blur(out)
        if random.random() < self.cfg.prob_noise:
            out = self._add_noise(out)
        if random.random() < self.cfg.prob_missing:
            out = self._add_missing_regions(out)
        if random.random() < self.cfg.prob_jpeg:
            out = self._jpeg_artifacts(out)

        return np.clip(out, 0.0, 1.0).astype(np.float32)

    # -------- effects ---------------------------------------------------
    def _color_fade(self, img: np.ndarray) -> np.ndarray:
        s = random.uniform(*self.cfg.fade_strength_range)
        # Pull saturation toward gray + slight sepia drift
        gray = img.mean(axis=-1, keepdims=True)
        faded = img * (1.0 - s) + gray * s
        sepia = np.array([1.0 + s * 0.15, 1.0 + s * 0.05, 1.0 - s * 0.10])
        faded = faded * sepia[None, None, :]
        return np.clip(faded, 0.0, 1.0)

    def _add_cracks(self, img: np.ndarray) -> np.ndarray:
        h, w, _ = img.shape
        n = random.randint(1, self.cfg.max_cracks)
        canvas = (img * 255.0).astype(np.uint8).copy()
        for _ in range(n):
            x, y = random.randint(0, w - 1), random.randint(0, h - 1)
            length = random.randint(40, max(80, max(h, w) // 3))
            angle = random.uniform(0, 2 * math.pi)
            thickness = random.choice([1, 1, 1, 2])
            color = random.choice([(20, 20, 20), (40, 30, 25), (60, 50, 40)])
            pts = [(x, y)]
            for _i in range(length // 6):
                angle += random.uniform(-0.4, 0.4)
                x += int(6 * math.cos(angle))
                y += int(6 * math.sin(angle))
                pts.append((x, y))
            for i in range(len(pts) - 1):
                cv2.line(canvas, pts[i], pts[i + 1], color, thickness, cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0

    def _add_scratches(self, img: np.ndarray) -> np.ndarray:
        h, w, _ = img.shape
        n = random.randint(1, self.cfg.max_scratches)
        canvas = (img * 255.0).astype(np.uint8).copy()
        for _ in range(n):
            x1, y1 = random.randint(0, w), random.randint(0, h)
            length = random.randint(20, max(40, max(h, w) // 2))
            angle = random.uniform(0, 2 * math.pi)
            x2 = int(x1 + length * math.cos(angle))
            y2 = int(y1 + length * math.sin(angle))
            color_v = random.randint(180, 255)
            color = (color_v, color_v, color_v)
            cv2.line(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0

    def _add_dust(self, img: np.ndarray) -> np.ndarray:
        h, w, _ = img.shape
        n = random.randint(self.cfg.max_dust // 4, self.cfg.max_dust)
        canvas = (img * 255.0).astype(np.uint8).copy()
        for _ in range(n):
            x, y = random.randint(0, w - 1), random.randint(0, h - 1)
            r = random.choice([1, 1, 1, 2, 2, 3])
            v = random.randint(0, 255)
            cv2.circle(canvas, (x, y), r, (v, v, v), -1, cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0

    def _add_text_overlay(self, img: np.ndarray) -> np.ndarray:
        h, w, _ = img.shape
        pil = Image.fromarray((img * 255.0).astype(np.uint8))
        draw = ImageDraw.Draw(pil)
        text = random.choice(["Lot 42", "1923", "Museum", "ID-7841", "© Archive"])
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
        x = random.randint(0, max(1, w - 80))
        y = random.randint(0, max(1, h - 20))
        gray = random.randint(40, 220)
        draw.text((x, y), text, fill=(gray, gray, gray), font=font)
        return np.asarray(pil).astype(np.float32) / 255.0

    def _add_blur(self, img: np.ndarray) -> np.ndarray:
        k = random.randint(*self.cfg.blur_kernel_range)
        if k % 2 == 0:
            k += 1
        if random.random() < 0.5:
            return cv2.GaussianBlur(img, (k, k), 0)
        # Motion blur
        kernel = np.zeros((k, k), dtype=np.float32)
        if random.random() < 0.5:
            kernel[k // 2, :] = 1.0
        else:
            kernel[:, k // 2] = 1.0
        kernel /= kernel.sum()
        return cv2.filter2D(img, -1, kernel)

    def _add_noise(self, img: np.ndarray) -> np.ndarray:
        sigma = random.uniform(*self.cfg.noise_sigma_range)
        noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
        return np.clip(img + noise, 0.0, 1.0)

    def _add_missing_regions(self, img: np.ndarray) -> np.ndarray:
        h, w, _ = img.shape
        n = random.randint(1, self.cfg.missing_max_holes)
        canvas = img.copy()
        for _ in range(n):
            shape = random.choice(["rect", "ellipse", "irregular"])
            cx, cy = random.randint(0, w - 1), random.randint(0, h - 1)
            sz = random.randint(16, self.cfg.missing_max_size)
            fill = random.choice([0.0, 1.0, random.random()])
            color = (fill, fill, fill)
            if shape == "rect":
                x1, y1 = max(0, cx - sz), max(0, cy - sz)
                x2, y2 = min(w, cx + sz), min(h, cy + sz)
                canvas[y1:y2, x1:x2] = color
            elif shape == "ellipse":
                mask = np.zeros((h, w), np.uint8)
                cv2.ellipse(mask, (cx, cy), (sz, sz // 2),
                            random.randint(0, 180), 0, 360, 255, -1)
                canvas[mask > 0] = color
            else:
                mask = np.zeros((h, w), np.uint8)
                pts = []
                ang = 0.0
                r = sz
                while ang < 2 * math.pi:
                    rr = r * random.uniform(0.6, 1.0)
                    pts.append([
                        int(cx + rr * math.cos(ang)),
                        int(cy + rr * math.sin(ang)),
                    ])
                    ang += random.uniform(0.3, 0.8)
                cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
                canvas[mask > 0] = color
        return canvas.astype(np.float32)

    def _jpeg_artifacts(self, img: np.ndarray) -> np.ndarray:
        q = random.randint(*self.cfg.jpeg_quality_range)
        pil = Image.fromarray((img * 255.0).astype(np.uint8))
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out = np.asarray(Image.open(buf).convert("RGB"))
        return out.astype(np.float32) / 255.0


def from_config(cfg_dict: dict) -> DegradationPipeline:
    """Build pipeline from a (yaml) dict."""
    return DegradationPipeline(DegradationConfig(**cfg_dict))
