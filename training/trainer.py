"""Adversarial training loop for ResNet-GAN artwork restoration."""
from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models import (
    CompositeRestorationLoss,
    GANLoss,
    build_discriminator,
    build_generator,
)
from models.losses import feature_matching_loss
from utils import (
    get_logger,
    load_checkpoint,
    save_checkpoint,
    save_comparison,
)
from utils.visualization import plot_training_curves

from .validate import validate


class Trainer:
    """Encapsulates the GAN training loop with AMP, checkpointing, logging."""

    def __init__(
        self,
        cfg,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: Optional[torch.device] = None,
    ) -> None:
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.logger = get_logger()

        # Models
        self.G = build_generator(cfg.model.generator).to(self.device)
        self.D = build_discriminator(cfg.model.discriminator, in_channels=6).to(self.device)

        # Losses
        self.gan_loss = GANLoss("lsgan").to(self.device)
        self.recon_loss = CompositeRestorationLoss(
            lambda_l1=cfg.loss.lambda_l1,
            lambda_perceptual=cfg.loss.lambda_perceptual,
            lambda_ssim=cfg.loss.lambda_ssim,
            vgg_layers=cfg.loss.vgg_layers,
        ).to(self.device)
        self.lambda_adv = cfg.loss.lambda_adv
        self.lambda_fm = cfg.loss.lambda_fm

        # Optimizers
        self.opt_g = torch.optim.Adam(
            self.G.parameters(),
            lr=cfg.train.lr_g,
            betas=(cfg.train.beta1, cfg.train.beta2),
            weight_decay=cfg.train.weight_decay,
        )
        self.opt_d = torch.optim.Adam(
            self.D.parameters(),
            lr=cfg.train.lr_d,
            betas=(cfg.train.beta1, cfg.train.beta2),
            weight_decay=cfg.train.weight_decay,
        )

        # Schedulers
        self.scheduler_g = self._build_scheduler(self.opt_g)
        self.scheduler_d = self._build_scheduler(self.opt_d)

        # AMP
        self.amp = bool(cfg.train.amp) and self.device.type == "cuda"
        self.scaler_g = GradScaler(enabled=self.amp)
        self.scaler_d = GradScaler(enabled=self.amp)

        # Bookkeeping
        self.checkpoint_dir = Path(cfg.paths.checkpoint_dir)
        self.sample_dir = Path(cfg.paths.sample_dir)
        self.log_dir = Path(cfg.paths.log_dir)
        for p in (self.checkpoint_dir, self.sample_dir, self.log_dir):
            p.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(log_dir=str(self.log_dir / "tb"))
        self.history: Dict[str, list] = defaultdict(list)
        self.best_metric = -float("inf")
        self.start_epoch = 1
        self.bad_epochs = 0

        if cfg.train.resume:
            self._resume(cfg.train.resume)

    # ------------------------------------------------------------------
    def _build_scheduler(self, optimizer):
        cfg = self.cfg.train
        if cfg.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, cfg.epochs - cfg.warmup_epochs), eta_min=1e-6
            )
        if cfg.scheduler == "step":
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
        return None

    def _resume(self, path: str) -> None:
        self.logger.info(f"Resuming from {path}")
        state = load_checkpoint(
            path,
            generator=self.G,
            discriminator=self.D,
            opt_g=self.opt_g,
            opt_d=self.opt_d,
            scheduler_g=self.scheduler_g,
            scheduler_d=self.scheduler_d,
            scaler=self.scaler_g if self.amp else None,
            map_location=self.device,
            strict=False,
        )
        self.start_epoch = int(state.get("epoch", 0)) + 1
        self.best_metric = float(state.get("best_metric", -float("inf")))
        self.logger.info(
            f"Resumed at epoch {self.start_epoch} (best PSNR={self.best_metric:.3f})"
        )

    # ------------------------------------------------------------------
    def _step_d(self, degraded: torch.Tensor, clean: torch.Tensor,
                fake: torch.Tensor) -> torch.Tensor:
        self.opt_d.zero_grad(set_to_none=True)
        with autocast(enabled=self.amp):
            real_pair = torch.cat([degraded, clean], dim=1)
            fake_pair = torch.cat([degraded, fake.detach()], dim=1)
            d_real = self.D(real_pair)
            d_fake = self.D(fake_pair)
            loss_d = 0.5 * (
                self.gan_loss(d_real, True, for_discriminator=True)
                + self.gan_loss(d_fake, False, for_discriminator=True)
            )
        self.scaler_d.scale(loss_d).backward()
        if self.cfg.train.grad_clip and self.cfg.train.grad_clip > 0:
            self.scaler_d.unscale_(self.opt_d)
            torch.nn.utils.clip_grad_norm_(self.D.parameters(), self.cfg.train.grad_clip)
        self.scaler_d.step(self.opt_d)
        self.scaler_d.update()
        return loss_d.detach()

    def _step_g(self, degraded: torch.Tensor, clean: torch.Tensor,
                fake: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.opt_g.zero_grad(set_to_none=True)
        with autocast(enabled=self.amp):
            fake_pair = torch.cat([degraded, fake], dim=1)
            real_pair = torch.cat([degraded, clean], dim=1)
            d_fake, fake_feats = self.D(fake_pair, return_features=True)
            with torch.no_grad():
                _, real_feats = self.D(real_pair, return_features=True)

            adv = self.gan_loss(d_fake, True, for_discriminator=False)
            recon = self.recon_loss(fake, clean)
            fm = feature_matching_loss(real_feats, fake_feats) if self.lambda_fm > 0 else fake.new_tensor(0.0)
            loss_g = self.lambda_adv * adv + recon["recon_total"] + self.lambda_fm * fm

        self.scaler_g.scale(loss_g).backward()
        if self.cfg.train.grad_clip and self.cfg.train.grad_clip > 0:
            self.scaler_g.unscale_(self.opt_g)
            torch.nn.utils.clip_grad_norm_(self.G.parameters(), self.cfg.train.grad_clip)
        self.scaler_g.step(self.opt_g)
        self.scaler_g.update()

        return {
            "loss_g": loss_g.detach(),
            "adv": adv.detach(),
            "fm": fm.detach() if isinstance(fm, torch.Tensor) else torch.tensor(0.0),
            **{k: v.detach() for k, v in recon.items()},
        }

    # ------------------------------------------------------------------
    def train(self) -> None:
        cfg = self.cfg
        self.logger.info(f"Device: {self.device} | AMP: {self.amp}")
        self.logger.info(
            f"Train batches: {len(self.train_loader)} | Val batches: {len(self.val_loader)}"
        )

        global_step = 0
        for epoch in range(self.start_epoch, cfg.train.epochs + 1):
            self.G.train()
            self.D.train()
            t0 = time.time()
            running: Dict[str, float] = defaultdict(float)
            n_batches = 0
            pbar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch}/{cfg.train.epochs}",
                ncols=120,
            )

            for degraded, clean in pbar:
                degraded = degraded.to(self.device, non_blocking=True)
                clean = clean.to(self.device, non_blocking=True)

                with autocast(enabled=self.amp):
                    fake = self.G(degraded)

                d_loss = self._step_d(degraded, clean, fake)
                g_logs = self._step_g(degraded, clean, fake)

                running["d_loss"] += float(d_loss)
                for k, v in g_logs.items():
                    running[k] += float(v)
                n_batches += 1
                global_step += 1

                if global_step % max(1, cfg.train.log_every) == 0:
                    avg = {k: v / n_batches for k, v in running.items()}
                    pbar.set_postfix({
                        "G": f"{avg.get('loss_g', 0):.3f}",
                        "D": f"{avg.get('d_loss', 0):.3f}",
                        "L1": f"{avg.get('l1', 0):.3f}",
                    })
                    for k, v in avg.items():
                        self.writer.add_scalar(f"train/{k}", v, global_step)

            # End of epoch
            avg = {k: v / max(n_batches, 1) for k, v in running.items()}
            for k, v in avg.items():
                self.history[f"train_{k}"].append(v)
            elapsed = time.time() - t0

            # Validation
            if epoch % cfg.train.val_every == 0:
                val_metrics = validate(self.G, self.val_loader, self.device)
                for k, v in val_metrics.items():
                    self.history[f"val_{k}"].append(v)
                    self.writer.add_scalar(f"val/{k}", v, epoch)
                self.logger.info(
                    f"[E{epoch:03d}] {elapsed:.1f}s | "
                    f"G={avg.get('loss_g', 0):.3f} D={avg.get('d_loss', 0):.3f} "
                    f"L1={avg.get('l1', 0):.3f} | "
                    f"PSNR={val_metrics['psnr']:.3f} SSIM={val_metrics['ssim']:.3f} "
                    f"MSE={val_metrics['mse']:.5f}"
                )
                # Track best by PSNR
                cur = val_metrics["psnr"]
                improved = cur > self.best_metric
                if improved:
                    self.best_metric = cur
                    self.bad_epochs = 0
                    save_checkpoint(
                        self.checkpoint_dir / "generator_best.pt",
                        generator=self.G,
                        discriminator=self.D,
                        opt_g=self.opt_g, opt_d=self.opt_d,
                        scheduler_g=self.scheduler_g, scheduler_d=self.scheduler_d,
                        scaler=self.scaler_g if self.amp else None,
                        epoch=epoch,
                        best_metric=self.best_metric,
                        config=dict(self.cfg),
                    )
                    self.logger.info(f"  ↳ new best PSNR={cur:.3f}, checkpoint saved")
                else:
                    self.bad_epochs += 1
            else:
                self.logger.info(
                    f"[E{epoch:03d}] {elapsed:.1f}s | G={avg.get('loss_g', 0):.3f} "
                    f"D={avg.get('d_loss', 0):.3f}"
                )

            # Periodic latest + sample
            if epoch % cfg.train.save_every == 0 or epoch == cfg.train.epochs:
                save_checkpoint(
                    self.checkpoint_dir / "generator_latest.pt",
                    generator=self.G,
                    discriminator=self.D,
                    opt_g=self.opt_g, opt_d=self.opt_d,
                    scheduler_g=self.scheduler_g, scheduler_d=self.scheduler_d,
                    scaler=self.scaler_g if self.amp else None,
                    epoch=epoch,
                    best_metric=self.best_metric,
                    config=dict(self.cfg),
                )

            if epoch % cfg.train.sample_every == 0:
                self._save_samples(epoch)

            # Schedulers
            if self.scheduler_g is not None and epoch > cfg.train.warmup_epochs:
                self.scheduler_g.step()
                self.scheduler_d.step()

            # Plot curves
            plot_training_curves(
                dict(self.history),
                self.log_dir / "training_curves.png",
                title=f"Training Curves (epoch {epoch})",
            )

            # Early stopping
            if (cfg.train.early_stop_patience and
                    self.bad_epochs >= cfg.train.early_stop_patience):
                self.logger.info(
                    f"Early stopping at epoch {epoch}. No improvement for "
                    f"{self.bad_epochs} validations."
                )
                break

        self.writer.close()
        self.logger.info(f"Training complete. Best PSNR: {self.best_metric:.3f}")

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _save_samples(self, epoch: int) -> None:
        self.G.eval()
        try:
            degraded, clean = next(iter(self.val_loader))
        except StopIteration:
            return
        degraded = degraded[:8].to(self.device)
        clean = clean[:8].to(self.device)
        fake = self.G(degraded).detach()
        save_comparison(
            degraded.cpu(),
            fake.cpu(),
            clean.cpu(),
            self.sample_dir / f"epoch_{epoch:04d}.png",
        )

    
