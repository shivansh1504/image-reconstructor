
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
import numpy as np
from PIL import Image

from data.degradation import DegradationConfig, DegradationPipeline
from inference import RestorationModel
from metrics import psnr as metric_psnr
from metrics import ssim as metric_ssim
from utils.config import load_config


CONFIG_PATH = os.environ.get("ARTWORK_CONFIG", "configs/config.yaml")
CHECKPOINT_PATH = os.environ.get("ARTWORK_CKPT", "./checkpoints/generator_best.pt")

_cfg = load_config(CONFIG_PATH)
_model: Optional[RestorationModel] = None


def _load_model() -> Optional[RestorationModel]:
    global _model
    if _model is not None:
        return _model
    if not Path(CHECKPOINT_PATH).exists():
        return None
    _model = RestorationModel(checkpoint=CHECKPOINT_PATH, config=_cfg)
    return _model


def _to_tensor_norm(img: Image.Image, size: int) -> "torch.Tensor":
    import torch
    from torchvision import transforms as T
    pipe = T.Compose([
        T.Resize(size),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean=_cfg.data.normalize_mean, std=_cfg.data.normalize_std),
    ])
    return pipe(img.convert("RGB")).unsqueeze(0)


def restore_action(
    image: Image.Image,
    apply_synth_damage: bool,
    use_tiling: bool,
) -> Tuple[Image.Image, Image.Image, Image.Image, str]:
    if image is None:
        raise gr.Error("Please upload an artwork image first.")

    model = _load_model()
    if model is None:
        raise gr.Error(
            f"No checkpoint at {CHECKPOINT_PATH}. Train the model first "
            "(see README) or set ARTWORK_CKPT."
        )

    original = image.convert("RGB")

    if apply_synth_damage:
        cfg = DegradationConfig(**dict(_cfg.degradation))
        pipe = DegradationPipeline(cfg)
        arr = np.asarray(original).astype(np.float32) / 255.0
        damaged = (np.clip(pipe(arr), 0, 1) * 255.0).astype(np.uint8)
        damaged_img = Image.fromarray(damaged)
    else:
        damaged_img = original

    if use_tiling:
        restored = model.restore_tiled(
            damaged_img,
            tile=_cfg.inference.tile_size,
            overlap=_cfg.inference.tile_overlap,
        )
    else:
        restored = model.restore(damaged_img)

    metrics_text = ""
    if apply_synth_damage:
        try:
            import torch
            ref = _to_tensor_norm(original, _cfg.data.image_size).to(model.device)
            rec = _to_tensor_norm(restored, _cfg.data.image_size).to(model.device)
            with torch.no_grad():
                p = float(metric_psnr(rec, ref).item())
                s = float(metric_ssim(rec, ref).item())
            metrics_text = f"**PSNR:** {p:.2f} dB   |   **SSIM:** {s:.4f}"
        except Exception as e:  # noqa: BLE001
            metrics_text = f"(metrics unavailable: {e})"
    else:
        metrics_text = "_Upload a clean image and enable 'Apply synthetic damage' to see metrics._"

    return original, damaged_img, restored, metrics_text


THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")
CSS = """
.gradio-container { background: #0f1117; color: #e6e6e6; }
#title { text-align: center; }
.metrics { font-size: 1.05em; }
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(theme=THEME, css=CSS, title="Artwork Restoration") as demo:
        gr.Markdown(
            """
            # ResNet-GAN Artwork Restoration
            **Deep-Learning Based Digital Artwork Restoration for Cultural Heritage Preservation.**
            Upload a damaged artwork (or a clean image plus synthetic damage) and the
            ResNet-GAN model will produce a restored version.
            """,
            elem_id="title",
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Input artwork")
                synth = gr.Checkbox(label="Apply synthetic damage (for demo / metrics)",
                                    value=False)
                tile = gr.Checkbox(label="Use tiled inference (high-resolution)",
                                   value=False)
                btn = gr.Button("Restore Image", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    orig_out = gr.Image(type="pil", label="Original")
                    dmg_out = gr.Image(type="pil", label="Damaged input")
                    rec_out = gr.Image(type="pil", label="Restored")
                metrics_md = gr.Markdown("", elem_classes=["metrics"])

        btn.click(
            restore_action,
            inputs=[inp, synth, tile],
            outputs=[orig_out, dmg_out, rec_out, metrics_md],
        )

        gr.Markdown(
            "_Model: Modified U-Net generator with pretrained ResNet encoder + "
            "PatchGAN discriminator. Trained with adversarial + L1 + perceptual + SSIM losses._"
        )
    return demo


def main() -> None:
    demo = build_ui()
    demo.launch(
        server_name=_cfg.frontend.host,
        server_port=int(_cfg.frontend.port),
        show_error=True,
    )


if __name__ == "__main__":
    main()
