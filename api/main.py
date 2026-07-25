"""FastAPI backend for the artwork restoration model.

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image

from inference import RestorationModel
from utils import get_logger
from utils.config import load_config


CONFIG_PATH = os.environ.get("ARTWORK_CONFIG", "configs/config.yaml")
CHECKPOINT_PATH = os.environ.get("ARTWORK_CKPT", "./checkpoints/generator_best.pt")


app = FastAPI(
    title="ResNet-GAN Artwork Restoration API",
    description="Deep-learning based digital artwork restoration for "
                "cultural-heritage preservation.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model: Optional[RestorationModel] = None
_logger = get_logger("api")


def _get_model() -> RestorationModel:
    global _model
    if _model is None:
        if not Path(CHECKPOINT_PATH).exists():
            raise HTTPException(
                status_code=503,
                detail=f"Checkpoint not found at {CHECKPOINT_PATH}. "
                       "Train the model first or set ARTWORK_CKPT.",
            )
        _model = RestorationModel(checkpoint=CHECKPOINT_PATH, config=CONFIG_PATH)
    return _model


@app.get("/")
def root():
    return {
        "name": "ResNet-GAN Artwork Restoration API",
        "version": "1.0.0",
        "endpoints": ["/health", "/restore", "/info"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "checkpoint": CHECKPOINT_PATH,
            "checkpoint_present": Path(CHECKPOINT_PATH).exists()}


@app.get("/info")
def info():
    cfg = load_config(CONFIG_PATH)
    return {
        "image_size": cfg.data.image_size,
        "encoder": cfg.model.generator.encoder_backbone,
        "use_attention": cfg.model.generator.use_attention,
    }


@app.post("/restore")
async def restore(file: UploadFile = File(...), tile: bool = False):
    if not file.content_type or not file.content_type.startswith("image"):
        raise HTTPException(status_code=400, detail="Upload must be an image.")

    cfg = load_config(CONFIG_PATH)
    max_bytes = int(cfg.api.max_image_mb) * 1024 * 1024
    raw = await file.read()
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413,
                            detail=f"Image exceeds {cfg.api.max_image_mb}MB limit.")

    try:
        img = Image.open(io.BytesIO(raw))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {e}")

    model = _get_model()
    try:
        if tile:
            out = model.restore_tiled(
                img,
                tile=cfg.inference.tile_size,
                overlap=cfg.inference.tile_overlap,
            )
        else:
            out = model.restore(img)
    except Exception as e:  # noqa: BLE001
        _logger.exception("Restoration failed")
        raise HTTPException(status_code=500, detail=f"Restoration failed: {e}")

    buf = io.BytesIO()
    out.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")
