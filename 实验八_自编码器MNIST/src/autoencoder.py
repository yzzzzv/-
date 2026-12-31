# -*- coding: utf-8 -*-
"""Experiment 8: a fully connected autoencoder on MNIST.

The model, loss, optimiser, batch size and training schedule follow the
reference code exactly:

    784 -> 128 (ReLU) -> 64 (ReLU) -> 128 (ReLU) -> 784 (Sigmoid)
    MSE loss, Adam(lr=1e-3), batch size 64, 20 epochs

The reference uses ``download=True``.  To honour the no-download requirement,
this implementation uses ``download=False`` and reads an existing local MNIST
copy only.  Use ``src/prepare_local_mnist.py`` to decompress official MNIST
gzip files that are already on disk.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]


class Autoencoder(nn.Module):
    """The exact MLP autoencoder defined in the experiment 8 reference code."""

    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--image-dir", default=str(ROOT / "images"))
    parser.add_argument("--result-dir", default=str(ROOT / "results"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


@torch.no_grad()
def reconstruction_metrics(model, loader, device):
    """Return pixel MSE, per-class test MSE and all bottleneck features."""
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    class_sum = torch.zeros(10, dtype=torch.float64)
    class_count = torch.zeros(10, dtype=torch.int64)
    latents = []
    labels_all = []
    for images, labels in loader:
        inputs = images.to(device, non_blocking=True).view(images.size(0), -1)
        reconstructions = model(inputs)
        per_sample = ((reconstructions - inputs) ** 2).mean(dim=1)
        loss_sum += per_sample.sum().item()
        sample_count += images.size(0)
        cpu_labels = labels.cpu()
        values = per_sample.cpu().double()
        for digit in range(10):
            mask = cpu_labels == digit
            if mask.any():
                class_sum[digit] += values[mask].sum()
                class_count[digit] += int(mask.sum())
        latents.append(model.encoder(inputs).cpu())
        labels_all.append(cpu_labels)

    class_mse = {
        str(digit): float(class_sum[digit] / class_count[digit])
        for digit in range(10)
    }
    return {
        "mse": loss_sum / sample_count,
        "sample_count": sample_count,
        "class_mse": class_mse,
        "latents": torch.cat(latents, dim=0).numpy(),
        "labels": torch.cat(labels_all, dim=0).numpy(),
    }


def visualize_reconstruction(model, images, labels, device, output, rows=5):
    """Reference-style comparison: original on top, reconstruction below."""
    model.eval()
    inputs = images.to(device).view(images.size(0), -1)
    with torch.no_grad():
        reconstructions = model(inputs).cpu()

    fig, axes = plt.subplots(2, rows, figsize=(15, 5.4))
    for i in range(rows):
        original = images[i].view(28, 28).cpu().numpy()
        rebuilt = reconstructions[i].view(28, 28).numpy()
        mse = float(np.mean((original - rebuilt) ** 2))
        axes[0, i].imshow(original, cmap="gray")
        axes[0, i].set_title(f"Label: {int(labels[i])}", fontsize=11)
        axes[0, i].axis("off")
        axes[1, i].imshow(rebuilt, cmap="gray")
        axes[1, i].set_title(f"MSE: {mse:.4f}", fontsize=10)
        axes[1, i].axis("off")
    fig.suptitle("Original images (top) and autoencoder reconstructions (bottom)", fontsize=14)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training_loss(history, output):
    epochs = [row["epoch"] for row in history]
    means = [row["epoch_mean_mse"] for row in history]
    last = [row["last_batch_mse"] for row in history]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(epochs, means, "-o", linewidth=2, label="Epoch mean MSE")
    ax.plot(
        epochs,
        last,
        "--x",
        alpha=0.55,
        label="Last mini-batch MSE (the value printed by the reference code)",
    )
    ax.set_title("Autoencoder training loss on MNIST")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_mse(class_mse, output):
    digits = list(range(10))
    values = [class_mse[str(d)] for d in digits]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    fig, ax = plt.subplots(figsize=(9, 5.0))
    bars = ax.bar(digits, values, color=colors, edgecolor="black", linewidth=0.5)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.012,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Test reconstruction MSE by digit")
    ax.set_xlabel("Digit")
    ax.set_ylabel("MSE")
    ax.set_xticks(digits)
    ax.set_ylim(0, max(values) * 1.15)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_latent_pca(latents, labels, output):
    """Supplementary view of the 64-dimensional bottleneck on the test set."""
    pca = PCA(n_components=2, random_state=42)
    projected = pca.fit_transform(latents)
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    scatter = ax.scatter(
        projected[:, 0],
        projected[:, 1],
        c=labels,
        cmap="tab10",
        s=7,
        alpha=0.55,
        linewidths=0,
    )
    cbar = fig.colorbar(scatter, ax=ax, ticks=range(10))
    cbar.set_label("Digit")
    ax.set_title(
        "PCA of the 64-dimensional test-set bottleneck\n"
        f"explained variance: PC1={pca.explained_variance_ratio_[0]:.1%}, "
        f"PC2={pca.explained_variance_ratio_[1]:.1%}"
    )
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return pca.explained_variance_ratio_.tolist()


def plot_dataset_samples(dataset, output):
    """Show one real MNIST image for each digit."""
    rng = np.random.default_rng(42)
    digits = np.asarray(dataset.targets)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.6))
    for ax, digit in zip(axes.flat, range(10)):
        candidates = np.flatnonzero(digits == digit)
        index = int(rng.choice(candidates))
        image, label = dataset[index]
        ax.imshow(image.squeeze(0).numpy(), cmap="gray")
        ax.set_title(f"Label: {label}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Local MNIST samples (training set, 28x28)", fontsize=14)
    fig.tight_layout(pad=1.2)
    fig.subplots_adjust(hspace=0.38)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    image_dir = Path(args.image_dir)
    result_dir = Path(args.result_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    log_path = result_dir / "train.log"

    with open(log_path, "w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        sys.stdout = Tee(original_stdout, log_file)
        try:
            seed_everything(args.seed)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print("=" * 72)
            print("Experiment 8 - MLP autoencoder on MNIST (local data only)")
            print("=" * 72)
            print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
            print(f"Python: {platform.python_version()} | OS: {platform.platform()}")
            print(f"PyTorch: {torch.__version__} | device: {device}")
            if device.type == "cuda":
                print(f"GPU: {torch.cuda.get_device_name(0)}")

            transform = transforms.Compose([transforms.ToTensor()])
            # download=False is deliberate: never access the network.
            train_dataset = datasets.MNIST(
                root=args.data_dir,
                train=True,
                download=False,
                transform=transform,
            )
            test_dataset = datasets.MNIST(
                root=args.data_dir,
                train=False,
                download=False,
                transform=transform,
            )
            print("Dataset: MNIST loaded from existing local files (download=False)")
            print(f"  train samples: {len(train_dataset):,}")
            print(f"  test samples: {len(test_dataset):,}")

            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
            )
            eval_train_loader = DataLoader(
                train_dataset,
                batch_size=512,
                shuffle=False,
                num_workers=args.num_workers,
            )
            eval_test_loader = DataLoader(
                test_dataset,
                batch_size=512,
                shuffle=False,
                num_workers=args.num_workers,
            )

            model = Autoencoder().to(device)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=args.lr)
            parameter_count = sum(p.numel() for p in model.parameters())
            print(
                f"Model: 784-128-64-128-784 | parameters: {parameter_count:,} | "
                f"bottleneck: 64"
            )
            print(
                f"Training: epochs={args.epochs}, batch_size={args.batch_size}, "
                f"MSE, Adam(lr={args.lr}), seed={args.seed}\n"
            )

            history = []
            start = time.perf_counter()
            for epoch in range(1, args.epochs + 1):
                epoch_start = time.perf_counter()
                model.train()
                loss_sum = 0.0
                last_batch_loss = 0.0
                for images, _ in train_loader:
                    inputs = images.to(device, non_blocking=True).view(images.size(0), -1)
                    outputs = model(inputs)
                    loss = criterion(outputs, inputs)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    last_batch_loss = loss.item()
                    loss_sum += last_batch_loss * images.size(0)
                epoch_mean_mse = loss_sum / len(train_dataset)
                elapsed = time.perf_counter() - epoch_start
                history.append(
                    {
                        "epoch": epoch,
                        "epoch_mean_mse": epoch_mean_mse,
                        "last_batch_mse": last_batch_loss,
                        "seconds": elapsed,
                    }
                )
                # The "Loss" field mirrors the reference code (last mini-batch).
                print(
                    f"Epoch [{epoch:2d}/{args.epochs}], Loss: {last_batch_loss:.4f}  "
                    f"(epoch_mean_mse={epoch_mean_mse:.4f}, {elapsed:.2f}s)"
                )

            total_seconds = time.perf_counter() - start
            print(f"\nFinished {args.epochs} epochs in {total_seconds:.2f}s")

            train_metrics = reconstruction_metrics(model, eval_train_loader, device)
            test_metrics = reconstruction_metrics(model, eval_test_loader, device)
            print(
                f"Final train pixel MSE: {train_metrics['mse']:.6f} | "
                f"Final test pixel MSE: {test_metrics['mse']:.6f}"
            )

            # Reconstruct the first five images of a freshly shuffled training batch,
            # matching the reference's next(iter(train_loader)) visualisation.
            seed_everything(args.seed)
            plot_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=0,
            )
            plot_images, plot_labels = next(iter(plot_loader))
            visualize_reconstruction(
                model,
                plot_images[:5],
                plot_labels[:5],
                device,
                image_dir / "02_reconstruction.png",
                rows=5,
            )
            plot_training_loss(history, image_dir / "01_training_loss.png")
            plot_per_class_mse(test_metrics["class_mse"], image_dir / "03_test_mse_by_digit.png")
            explained = plot_latent_pca(
                test_metrics["latents"],
                test_metrics["labels"],
                image_dir / "04_latent_pca.png",
            )
            plot_dataset_samples(train_dataset, image_dir / "00_mnist_samples.png")

            with open(result_dir / "epoch_metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)

            metrics = {
                "protocol": {
                    "dataset": "MNIST",
                    "train_samples": len(train_dataset),
                    "test_samples": len(test_dataset),
                    "architecture": [784, 128, 64, 128, 784],
                    "activation": "ReLU in encoder/decoder, Sigmoid at output",
                    "bottleneck_dim": 64,
                    "loss": "Mean Squared Error",
                    "optimizer": "Adam",
                    "learning_rate": args.lr,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "seed": args.seed,
                    "parameter_count": parameter_count,
                },
                "environment": {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "cuda_available": torch.cuda.is_available(),
                    "device": str(device),
                    "device_name": (
                        torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
                    ),
                },
                "data_source": "existing local MNIST files; download=False (no network)",
                "history": history,
                "final_epoch_mean_train_mse": history[-1]["epoch_mean_mse"],
                "final_train_mse": train_metrics["mse"],
                "final_test_mse": test_metrics["mse"],
                "per_class_test_mse": test_metrics["class_mse"],
                "pca_explained_variance_ratio": explained,
                "total_seconds": total_seconds,
            }
            with open(result_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)

            print(f"Saved: {image_dir / '02_reconstruction.png'}")
            print(f"Saved: {image_dir / '01_training_loss.png'}")
            print(f"Saved: {image_dir / '03_test_mse_by_digit.png'}")
            print(f"Saved: {image_dir / '04_latent_pca.png'}")
            print(f"Saved: {result_dir / 'epoch_metrics.csv'}")
            print(f"Saved: {result_dir / 'metrics.json'}")
        finally:
            sys.stdout = original_stdout
            log_file.flush()


if __name__ == "__main__":
    main()
