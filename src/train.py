# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
Exact Paper Implementation Training Script
Multi-Focus Image Fusion using GAN with Multi-Scale Attention and Siamese Architecture

This script implements the EXACT training procedure as described in the paper with:
- Exact hyperparameters from paper
- Complete GAN training with all loss components
- Paper-specific evaluation metrics
- Exact learning rate scheduling
"""

import os
import time
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models import SiameseMFIFGAN, VGGPerceptualLoss
from data_loader import create_data_loaders
from metrics import (
    SSIMLoss,
    calculate_l1_loss,
    evaluate_model_comprehensive,
    calculate_ssim,
    calculate_psnr,
)
from plot_utils import TrainingPlotter


def get_optimal_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


class PaperExactTrainer:
    """Exact paper implementation trainer."""

    def __init__(self, config):
        self.config = config
        self.device = get_optimal_device()

        # Initialize plotting system
        self.plotter = TrainingPlotter(results_dir=config.get("results_dir", "results"))

        # Initialize model
        self.model = SiameseMFIFGAN(in_channels=3, out_channels=3).to(self.device)

        # Loss functions (paper-style weights)
        self.l1_loss = nn.L1Loss()
        self.ssim_loss = SSIMLoss()
        self.perceptual_loss = VGGPerceptualLoss().to(self.device)
        self.adversarial_loss = nn.BCEWithLogitsLoss()

        # Loss weights from paper
        self.lambda_l1 = 1.0
        self.lambda_ssim = 0.5
        self.lambda_perceptual = 0.1
        self.lambda_adversarial = 0.01

        # Optimizers (exact paper settings)
        self.optimizer_G = optim.Adam(
            self.model.generator.parameters(),
            lr=config["learning_rate"],
            betas=(0.5, 0.999),
        )

        self.optimizer_D = optim.Adam(
            self.model.discriminator.parameters(),
            lr=config["learning_rate"],
            betas=(0.5, 0.999),
        )

        # Learning rate schedulers (paper: decay=0.88 per 2 epochs)
        self.scheduler_G = optim.lr_scheduler.StepLR(
            self.optimizer_G, step_size=2, gamma=0.88
        )
        self.scheduler_D = optim.lr_scheduler.StepLR(
            self.optimizer_D, step_size=2, gamma=0.88
        )

        # Training state
        self.epoch = 0
        self.best_metrics = {"qnmi": 0.0, "qg": 0.0, "qcb": 0.0, "qpiella": 0.0, "ssim": 0.0, "psnr": 0.0}
        self.best_epoch = 0

    def train_epoch(self, train_loader, epoch):
        """Train one epoch with exact paper procedure."""
        self.model.train()

        epoch_metrics = {
            "g_loss": 0.0,
            "d_loss": 0.0,
            "l1_loss": 0.0,
            "ssim_loss": 0.0,
            "perceptual_loss": 0.0,
            "adversarial_loss": 0.0,
        }

        desc_text = "Epoch {}/{}".format(epoch + 1, self.config["num_epochs"])
        pbar = tqdm(train_loader, desc=desc_text)

        for batch_idx, batch in enumerate(pbar):
            source_a = batch["source_a"].to(self.device)
            source_b = batch["source_b"].to(self.device)
            ground_truth = batch["ground_truth"].to(self.device)

            batch_size = source_a.size(0)

            # Real and fake labels (PatchGAN output size assumed 15x15)
            real_labels = torch.ones(batch_size, 1, 15, 15, device=self.device)
            fake_labels = torch.zeros(batch_size, 1, 15, 15, device=self.device)

            # ==========================================
            # Train Discriminator (paper procedure)
            # ==========================================
            self.optimizer_D.zero_grad()

            # Generate fused image
            with torch.no_grad():
                fused_image = self.model.generator(source_a, source_b)

            # Real loss (ground truth)
            real_pred = self.model.discriminator(ground_truth)
            d_real_loss = self.adversarial_loss(real_pred, real_labels)

            # Fake loss (generated)
            fake_pred = self.model.discriminator(fused_image.detach())
            d_fake_loss = self.adversarial_loss(fake_pred, fake_labels)

            # Total discriminator loss
            d_loss = (d_real_loss + d_fake_loss) / 2.0
            d_loss.backward()
            self.optimizer_D.step()

            # ==========================================
            # Train Generator (paper procedure)
            # ==========================================
            self.optimizer_G.zero_grad()

            # Generate fused image
            fused_image = self.model.generator(source_a, source_b)

            # 1. L1 Loss (lambda_1 = 1.0)
            l1_loss = self.l1_loss(fused_image, ground_truth)

            # 2. SSIM Loss (lambda_2 = 0.5)
            ssim_loss = self.ssim_loss(fused_image, ground_truth)

            # 3. Perceptual Loss (lambda_3 = 0.1)
            perceptual_loss = self.perceptual_loss(fused_image, ground_truth)

            # 4. Adversarial Loss (lambda_4 = 0.01)
            fake_pred = self.model.discriminator(fused_image)
            adversarial_loss = self.adversarial_loss(fake_pred, real_labels)

            # Total generator loss (paper formulation)
            g_loss = (
                self.lambda_l1 * l1_loss
                + self.lambda_ssim * ssim_loss
                + self.lambda_perceptual * perceptual_loss
                + self.lambda_adversarial * adversarial_loss
            )

            g_loss.backward()
            self.optimizer_G.step()

            # Update metrics
            epoch_metrics["g_loss"] += g_loss.item()
            epoch_metrics["d_loss"] += d_loss.item()
            epoch_metrics["l1_loss"] += l1_loss.item()
            epoch_metrics["ssim_loss"] += ssim_loss.item()
            epoch_metrics["perceptual_loss"] += perceptual_loss.item()
            epoch_metrics["adversarial_loss"] += adversarial_loss.item()

            # Update progress bar (no f-strings)
            pbar.set_postfix(
                {
                    "G_Loss": "{:.4f}".format(g_loss.item()),
                    "D_Loss": "{:.4f}".format(d_loss.item()),
                    "L1": "{:.4f}".format(l1_loss.item()),
                    "SSIM": "{:.4f}".format(ssim_loss.item()),
                    "Perc": "{:.4f}".format(perceptual_loss.item()),
                    "Adv": "{:.4f}".format(adversarial_loss.item()),
                }
            )

        # Average epoch metrics
        num_batches = max(len(train_loader), 1)
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches

        return epoch_metrics

    def validate_epoch(self, val_loader, epoch):
        """Validate with comprehensive paper metrics."""
        metrics = evaluate_model_comprehensive(
            self.model,
            val_loader,
            self.device,
            num_samples=500,  # Limit for speed
        )

        # Ensure all keys exist to avoid KeyError later
        defaults = {"qnmi": 0.0, "qg": 0.0, "qcb": 0.0, "qpiella": 0.0, "ssim": 0.0, "psnr": 0.0}
        for k, v in defaults.items():
            if k not in metrics:
                metrics[k] = v

        return metrics

    def save_checkpoint(self, epoch, metrics, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "generator_state_dict": self.model.generator.state_dict(),
            "discriminator_state_dict": self.model.discriminator.state_dict(),
            "optimizer_G_state_dict": self.optimizer_G.state_dict(),
            "optimizer_D_state_dict": self.optimizer_D.state_dict(),
            "scheduler_G_state_dict": self.scheduler_G.state_dict(),
            "scheduler_D_state_dict": self.scheduler_D.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }

        # Save regular checkpoint
        checkpoint_path = os.path.join(
            self.config["checkpoint_dir"], "checkpoint_epoch_{}.pth".format(epoch + 1)
        )
        torch.save(checkpoint, checkpoint_path)

        # Save best model
        if is_best:
            best_path = os.path.join(self.config["checkpoint_dir"], "best_model.pth")
            torch.save(checkpoint, best_path)

    def train(self, train_loader, val_loader):
        """Main training loop with exact paper procedure."""
        for epoch in range(self.config["num_epochs"]):
            start_time = time.time()

            # Training phase
            train_metrics = self.train_epoch(train_loader, epoch)

            # Validation phase (every 5 epochs for speed)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                val_metrics = self.validate_epoch(val_loader, epoch)
            else:
                val_metrics = {
                    "qnmi": 0.0,
                    "qg": 0.0,
                    "qcb": 0.0,
                    "qpiella": 0.0,
                    "ssim": 0.0,
                    "psnr": 0.0,
                }

            # Learning rate scheduling
            self.scheduler_G.step()
            self.scheduler_D.step()

            # Check if best model (based on combined paper metrics)
            current_score = (
                val_metrics["qnmi"]
                + val_metrics["qg"]
                + val_metrics["qcb"]
                + val_metrics["qpiella"]
                + val_metrics["ssim"]
            ) / 5.0
            best_score = (
                self.best_metrics["qnmi"]
                + self.best_metrics["qg"]
                + self.best_metrics["qcb"]
                + self.best_metrics["qpiella"]
                + self.best_metrics["ssim"]
            ) / 5.0

            is_best = current_score > best_score
            if is_best:
                self.best_metrics = val_metrics.copy()
                self.best_epoch = epoch + 1

            # Update plotting data
            self.plotter.update_metrics(
                epoch=epoch,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                lr_g=self.optimizer_G.param_groups[0]["lr"],
                lr_d=self.optimizer_D.param_groups[0]["lr"],
                epoch_time=time.time() - start_time,
            )


            # Generate plots periodically and at the end
            if (
                (epoch + 1) % 20 == 0
                or epoch == self.config["num_epochs"] - 1
                or is_best
            ):
                self.plotter.generate_all_plots()

        # Final plots and summary
        # Save checkpoint
        self.save_checkpoint(epoch, val_metrics, is_best)

        self.plotter.generate_all_plots()
        self.plotter.plot_final_summary(self.best_metrics)


def main():
    parser = argparse.ArgumentParser(
        description="EXACT Paper Implementation Training"
    )

    # Dataset paths
    parser.add_argument(
        "--source_a_dir",
        type=str,
        default="dataset/sourceA",
        help="Path to source A images",
    )
    parser.add_argument(
        "--source_b_dir",
        type=str,
        default="dataset/sourceB",
        help="Path to source B images",
    )
    parser.add_argument(
        "--ground_truth_dir",
        type=str,
        default="dataset/groundtruth",
        help="Path to ground truth images",
    )

    # EXACT Paper Hyperparameters
    parser.add_argument(
        "--batch_size", type=int, default=8, help="Batch size (EXACT paper value)"
    )
    parser.add_argument(
        "--image_size", type=int, default=256, help="Image size (EXACT paper value)"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=200,
        help="Number of epochs (EXACT paper value)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.0005,
        help="Learning rate (EXACT paper value)",
    )

    # Training settings
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Limit dataset size for testing",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Checkpoint directory",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Results directory for plots and metrics",
    )

    args = parser.parse_args()

    # Create directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # Configuration
    config = {
        "source_a_dir": args.source_a_dir,
        "source_b_dir": args.source_b_dir,
        "ground_truth_dir": args.ground_truth_dir,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "max_samples": args.max_samples,
        "checkpoint_dir": args.checkpoint_dir,
        "results_dir": args.results_dir,
    }

    train_loader, val_loader = create_data_loaders(
        source_a_dir=config["source_a_dir"],
        source_b_dir=config["source_b_dir"],
        ground_truth_dir=config["ground_truth_dir"],
        batch_size=config["batch_size"],
        image_size=config["image_size"],
        max_samples=config.get("max_samples", None),
    )

    trainer = PaperExactTrainer(config)
    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()
