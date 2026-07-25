# ResNet-GAN: Deep Learning Based Digital Artwork Restoration

> *Deep Learning Based Digital Artwork Restoration Using ResNet-GAN for Cultural Heritage Preservation* — reference implementation for ICAMC-2026.

A modified **U-Net generator with a pretrained ResNet encoder** trained adversarially against a **PatchGAN discriminator** for end-to-end restoration of damaged paintings, murals, sculptures, and historical artwork. Restoration is fully automatic — no manual mask is required at inference time. The training set is created on-the-fly from clean artwork via a stochastic synthetic-degradation pipeline (cracks, scratches, dust, noise, blur, missing regions, fading, JPEG, text overlays).

---

## Highlights

* **Generator:** Modified U-Net with **pretrained ResNet18/34/50 encoder**, residual decoder blocks, **CBAM** attention at every decoder stage and **SAGAN-style self-attention** at the bottleneck.
* **Discriminator:** PatchGAN with residual blocks and **spectral normalization**.
* **Losses:** Adversarial (LSGAN) + L1 + **VGG-19 perceptual** + **differentiable SSIM** + **discriminator feature matching**.
* **Training:** Mixed-precision (AMP), gradient clipping, cosine LR schedule, automatic checkpointing (`best` / `latest`), early stopping, TensorBoard logging, on-the-fly degradation.
* **Metrics:** PSNR, SSIM, MSE, **FID** (Inception V3).
* **Deployment:** **FastAPI** REST backend + **Gradio** demo UI.
* **Reproducibility:** Seeded everywhere, YAML-driven configuration, modular code.

---

## Architecture

```
Input (B, 3, 256, 256)
   │
   ├─ ResNet stem  ─────────►  e0  (B,  64, 128, 128)   ──┐
   ├─ layer1       ─────────►  e1  (B,  64,  64,  64)   ──┤
   ├─ layer2       ─────────►  e2  (B, 128,  32,  32)   ──┤   skip
   ├─ layer3       ─────────►  e3  (B, 256,  16,  16)   ──┤  connections
   └─ layer4       ─────────►  e4  (B, 512,   8,   8)   ──┘
                                  │ self-attention + residual blocks
                                  ▼
              ┌───────── Decoder (UpBlock × 4 + final up) ─────────┐
              │  ConvTranspose → BN → LeakyReLU → cat(skip)        │
              │  → fuse → Residual → CBAM attention                │
              └────────────────────────────────────────────────────┘
                                  ▼
                         Conv 7×7 → tanh
                         Output (B, 3, 256, 256)
```

Discriminator: PatchGAN(input = concat[degraded, real_or_fake], 6 channels) → 1×N×N patch logits.

---

## Folder Structure

```
image-reconstructor/
├── api/                   # FastAPI backend
├── checkpoints/           # Saved generator / discriminator weights
├── configs/
│   └── config.yaml        # Master config (paths, model, loss, train, …)
├── data/                  # Dataset, augmentation, synthetic degradation
├── datasets/
│   ├── raw/               # Clean training images go here
│   └── processed/
├── frontend/              # Gradio UI
├── inference/             # Inference / tiled inference helpers
├── metrics/               # PSNR, SSIM, MSE, FID
├── models/                # Generator, Discriminator, Attention, Losses
├── notebooks/
├── outputs/
│   ├── samples/           # Side-by-side comparisons saved during training
│   └── logs/              # train.log + TensorBoard
├── scripts/
│   ├── train.py
│   ├── infer.py
│   ├── evaluate.py
│   └── serve_api.py
├── tests/                 # pytest smoke tests
├── training/              # Trainer + validation loop
├── utils/                 # Config, logger, checkpoint, viz, seeding
├── app.py                 # `python app.py` → Gradio
├── requirements.txt
└── README.md
```

---

## Installation

### Windows / Linux / macOS

1. **Python 3.10+** is required.
2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux / macOS
   source .venv/bin/activate

   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **PyTorch with CUDA** (recommended):

   ```bash
   # CUDA 12.1
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   # CUDA 11.8
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   # CPU only
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ```

4. **Verify**:

   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   pytest -q
   ```

---

## Dataset Setup

The training pipeline expects **clean artwork images** under `datasets/raw/` (any sub-folder structure works — it is searched recursively). Suggested public datasets:

| Source | Description |
|--------|-------------|
| **WikiArt** | <https://www.wikiart.org/> — paintings across styles/movements |
| **Met Open Access** | <https://metmuseum.github.io/> — public-domain museum images |
| **Kaggle Best Artworks of All Time** | <https://www.kaggle.com/datasets/ikarus777/best-artworks-of-all-time> |
| **Places2** | <http://places2.csail.mit.edu/> — large-scale natural-scene set |

After downloading, simply put images under `datasets/raw/`.

The bundled helper can copy a local folder or fetch a tiny demo set:

```bash
# Copy any local image folder into the dataset root
python -m data.dataset_download --source D:\my_paintings --dest ./datasets/raw

# Or grab a 3-image public-domain demo set (sanity-check only, NOT for real training)
python -m data.dataset_download --demo --dest ./datasets/raw
```

The damaged input is **not** required — degradation is generated synthetically per sample by `data/degradation.py` (cracks, scratches, dust, noise, blur, missing regions, fading, JPEG, text overlays).

---

## Training

```bash
# Default training (uses configs/config.yaml)
python -m scripts.train --config configs/config.yaml

# Common overrides
python -m scripts.train --epochs 50 --batch-size 8 --lr-g 1e-4 --no-amp
python -m scripts.train --resume ./checkpoints/generator_latest.pt
```

The trainer:

* auto-detects GPU (`cuda`) and falls back to CPU,
* uses **AMP** mixed precision when CUDA is available (toggle with `--no-amp` or `train.amp` in YAML),
* saves `generator_best.pt` (highest validation PSNR) and `generator_latest.pt`,
* writes per-epoch sample grids to `outputs/samples/epoch_XXXX.png`,
* writes TensorBoard logs to `outputs/logs/tb/` — open with:

  ```bash
  tensorboard --logdir outputs/logs/tb
  ```

* writes a continuously-updated `outputs/logs/training_curves.png`.

### Suggested hyperparameters

| Setting              | Low-VRAM (≤6 GB) | Recommended (12 GB+) |
|----------------------|------------------|----------------------|
| `data.batch_size`    | 4–6              | 16                   |
| `model.encoder_backbone` | `resnet18`   | `resnet34` / `resnet50` |
| `data.image_size`    | 192              | 256                  |
| `train.amp`          | true             | true                 |
| `train.grad_accum_steps` | 2–4          | 1                    |

Targets reported in the paper: **PSNR ≈ 30+ dB**, **SSIM ≈ 0.57+**, FID improving over baseline (vanilla autoencoder).

---

## Evaluation

```bash
python -m scripts.evaluate \
    --config configs/config.yaml \
    --checkpoint ./checkpoints/generator_best.pt \
    --out ./outputs/eval
```

Produces:

* `outputs/eval/metrics.json` (PSNR, SSIM, MSE, FID),
* `outputs/eval/metrics.png` (bar chart for the paper / viva).

---

## Inference

### Single image

```bash
python -m scripts.infer --input damaged.jpg --output restored.png
# High-resolution input? Use tiled inference:
python -m scripts.infer --input large.jpg --output restored.png --tile
```

### Folder

```bash
python -m scripts.infer --input ./damaged_folder --output ./restored_folder
```

---

## Demo UI (Gradio)

```bash
python app.py
# → opens http://localhost:7860
```

Features:
* Upload a damaged artwork (or a clean image and tick **Apply synthetic damage**).
* Side-by-side **Original / Damaged / Restored**.
* PSNR & SSIM displayed when a clean reference is provided.
* Optional **tiled inference** for high-resolution images.
* Dark, modern theme.

---

## REST API (FastAPI)

```bash
# Either:
uvicorn api.main:app --host 0.0.0.0 --port 8000
# Or via the helper:
python -m scripts.serve_api --port 8000 --reload
```

Open Swagger docs at `http://localhost:8000/docs`.

| Endpoint    | Method | Description                              |
|-------------|--------|------------------------------------------|
| `/`         | GET    | Service identity                         |
| `/health`   | GET    | Liveness + checkpoint presence           |
| `/info`     | GET    | Model config summary                     |
| `/restore`  | POST   | Multipart file upload, returns PNG image |

Example with `curl`:

```bash
curl -F "file=@damaged.jpg" -o restored.png http://localhost:8000/restore
```

---

## Testing

```bash
pytest -q
# With coverage:
pytest --cov=models --cov=data --cov=metrics --cov=utils -q
```

The test suite runs on CPU and skips weight downloads (uses `pretrained=false`) so it is suitable for CI.

---

## System Requirements

| Component | Minimum                     | Recommended            |
|-----------|-----------------------------|------------------------|
| OS        | Windows 10/11, Ubuntu 20.04+ | Same                  |
| Python    | 3.10                        | 3.11                   |
| CPU       | 4 cores                     | 8+ cores               |
| RAM       | 8 GB                        | 16 GB+                 |
| GPU       | (optional) GTX 1060 / 6 GB  | RTX 3060+ / 12 GB+     |
| Disk      | 5 GB free                   | 50 GB+ for full datasets |

Expected training time with batch 16, ResNet-34, 256×256, 100 epochs:

| Hardware            | ≈ Time / epoch |
|---------------------|----------------|
| RTX 4090 (24 GB)    | 2–3 min        |
| RTX 3060 (12 GB)    | 6–8 min        |
| GTX 1060 (6 GB, AMP, batch 4) | 25–35 min |
| CPU only (batch 2)  | ~30× slower; demo / debug only |

---

## Improving Results

* **Train longer.** Restoration GANs benefit substantially after ~50 epochs.
* **Use a larger encoder** (`resnet50`) when VRAM allows.
* **Tune `lambda_perceptual` / `lambda_ssim`** — higher perceptual weight produces sharper texture but can over-hallucinate.
* **Stronger augmentation:** lower `prob_*` thresholds for a harder degradation curriculum.
* **Larger training set:** WikiArt + Met OA + Places2 mixture works well for general artwork restoration.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `RuntimeError: CUDA out of memory` | Lower `data.batch_size`, set `data.image_size: 192`, switch to `resnet18`, or enable gradient accumulation. |
| Pretrained weights download fails | Set `model.generator.pretrained: false`. Tests already do this. |
| `No images found under …` | Place images under `datasets/raw/` (recursive globbing) and check extensions in `data.extensions`. |
| Gradio fails on Windows with `OSError: [Errno 10013]` | Pick a free port: `frontend.port: 7861`. |
| FastAPI `503` on `/restore` | Train first, or set `ARTWORK_CKPT=/path/to/generator_best.pt`. |
| Inception/VGG download blocked | Train with `lambda_perceptual: 0` and skip FID until you can fetch weights. |

---

## GitHub Upload

```bash
git init
git add .
git commit -m "ResNet-GAN artwork restoration: initial implementation"
git branch -M main
git remote add origin https://github.com/<you>/image-reconstructor.git
git push -u origin main
```

`.gitignore` already excludes `checkpoints/`, `outputs/`, `datasets/raw|processed/`, and Python build artefacts.

---

## Citation

```
@inproceedings{resnetgan_artwork_2026,
  title     = {Deep Learning Based Digital Artwork Restoration Using
               ResNet-GAN for Cultural Heritage Preservation},
  booktitle = {ICAMC-2026},
  year      = {2026}
}
```

---

## License

Released for research and academic use. Pretrained backbones inherit their original licenses (torchvision ImageNet weights). Cultural-heritage imagery used at training / evaluation time is the user's responsibility — please respect each source's license.
