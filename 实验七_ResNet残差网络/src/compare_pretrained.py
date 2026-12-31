# -*- coding: utf-8 -*-
"""Lab 7 transfer-learning comparison on the 1/10 FashionMNIST subset.

Pretrained ResNet-18: Adam(lr=1e-4). Randomly initialised ResNet-18:
Adam(lr=1e-3). Both are trained for 10 epochs with identical data splits.

    python src/compare_pretrained.py --data-dir data
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    build_loaders,
    device_description,
    evaluate,
    save_history_csv,
    save_json,
    seed_everything,
    train_one_epoch,
)
from train_resnet18 import ROOT, Tee  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--image-dir", default=str(ROOT / "images"))
    parser.add_argument("--result-dir", default=str(ROOT / "results"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n", type=int, default=10, help="1/n of the dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def train_model(
    use_pretrained,
    train_loader,
    test_loader,
    device,
    epochs,
    learning_rate,
    seed,
):
    """Train one ResNet-18 model and return its per-epoch curves and predictions."""
    seed_everything(seed)
    if use_pretrained:
        print("\n=== With pretrained ImageNet weights (Adam lr=1e-4) ===")
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    else:
        print("\n=== Without pretrained weights / random init (Adam lr=1e-3) ===")
        model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = []
    labels = []
    preds = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        test_loss, accuracy, labels, preds = evaluate(model, test_loader, device)
        elapsed = time.perf_counter() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "test_loss": test_loss,
                "test_accuracy": accuracy,
                "seconds": elapsed,
            }
        )
        print(
            f"Epoch [{epoch:2d}/{epochs}]  Loss: {test_loss:.4f}  "
            f"Acc: {accuracy:.4f}  ({elapsed:.1f}s)"
        )
    return {
        "history": history,
        "labels": labels,
        "preds": preds,
        "seconds": time.perf_counter() - start,
    }


def main():
    args = parse_args()
    image_dir = Path(args.image_dir)
    result_dir = Path(args.result_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    with open(result_dir / "transfer_compare.log", "w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        sys.stdout = Tee(original_stdout, log_file)
        try:
            seed_everything(args.seed)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print("=" * 72)
            print("Lab 7 - With vs. without ImageNet pretrained weights")
            print("=" * 72)
            print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
            print(f"Device: {device} ({device_description(device)})")
            print(f"PyTorch: {torch.__version__}")
            print(
                f"Protocol: n={args.n}, epochs={args.epochs}, "
                f"batch_size={args.batch_size}, seed={args.seed}"
            )

            train_loader, test_loader = build_loaders(
                args.data_dir,
                n=args.n,
                batch_size=args.batch_size,
                seed=args.seed,
                num_workers=args.num_workers,
            )
            print(
                f"Train samples: {len(train_loader.dataset):,} | "
                f"Test samples: {len(test_loader.dataset):,}"
            )

            no_pretrain = train_model(
                False,
                train_loader,
                test_loader,
                device,
                args.epochs,
                1e-3,
                args.seed,
            )
            pretrain = train_model(
                True,
                train_loader,
                test_loader,
                device,
                args.epochs,
                1e-4,
                args.seed,
            )

            # ---- Reference comparison figure ----
            plt.figure(figsize=(14, 5))
            plt.subplot(1, 2, 1)
            plt.plot(
                [h["test_loss"] for h in pretrain["history"]],
                "-o",
                label="With Pretrained Weights",
                color="red",
            )
            plt.plot(
                [h["test_loss"] for h in no_pretrain["history"]],
                "-s",
                label="Without Pretrained Weights",
                color="green",
            )
            plt.title("Test Loss Curve Comparison", fontsize=14, fontweight="bold")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.subplot(1, 2, 2)
            plt.plot(
                [h["test_accuracy"] for h in pretrain["history"]],
                "-o",
                label="With Pretrained Weights",
                color="red",
            )
            plt.plot(
                [h["test_accuracy"] for h in no_pretrain["history"]],
                "-s",
                label="Without Pretrained Weights",
                color="green",
            )
            plt.title("Test Accuracy Curve Comparison", fontsize=14, fontweight="bold")
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            comparison_path = image_dir / "03_transfer_comparison.png"
            plt.savefig(comparison_path, dpi=200, bbox_inches="tight")
            plt.close()

            save_history_csv(
                result_dir / "transfer_pretrained_history.csv", pretrain["history"]
            )
            save_history_csv(
                result_dir / "transfer_no_pretrain_history.csv",
                no_pretrain["history"],
            )
            save_json(
                result_dir / "transfer_comparison_metrics.json",
                {
                    "protocol": {
                        "dataset": "FashionMNIST",
                        "n": args.n,
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "seed": args.seed,
                        "pretrained": {"weights": "ResNet18_Weights.DEFAULT", "lr": 1e-4},
                        "no_pretrain": {"weights": None, "lr": 1e-3},
                    },
                    "environment": {
                        "torch": torch.__version__,
                        "cuda_available": torch.cuda.is_available(),
                        "device": str(device),
                        "device_name": device_description(device),
                    },
                    "train_samples": len(train_loader.dataset),
                    "test_samples": len(test_loader.dataset),
                    "with_pretrained": {
                        "history": pretrain["history"],
                        "final_accuracy": pretrain["history"][-1]["test_accuracy"],
                        "final_test_loss": pretrain["history"][-1]["test_loss"],
                        "seconds": pretrain["seconds"],
                    },
                    "without_pretrained": {
                        "history": no_pretrain["history"],
                        "final_accuracy": no_pretrain["history"][-1]["test_accuracy"],
                        "final_test_loss": no_pretrain["history"][-1]["test_loss"],
                        "seconds": no_pretrain["seconds"],
                    },
                    "final_accuracy_gap": (
                        pretrain["history"][-1]["test_accuracy"]
                        - no_pretrain["history"][-1]["test_accuracy"]
                    ),
                },
            )

            p_acc = pretrain["history"][-1]["test_accuracy"]
            n_acc = no_pretrain["history"][-1]["test_accuracy"]
            print("\n" + "=" * 72)
            print(
                f"Final accuracy: pretrained={p_acc:.4f} | "
                f"no_pretrain={n_acc:.4f} | gap={p_acc - n_acc:+.4f}"
            )
            print(
                f"Final test loss: pretrained={pretrain['history'][-1]['test_loss']:.4f} | "
                f"no_pretrain={no_pretrain['history'][-1]['test_loss']:.4f}"
            )
            print(f"Saved: {comparison_path}")
            print(f"Saved: {result_dir / 'transfer_comparison_metrics.json'}")
        finally:
            sys.stdout = original_stdout
            log_file.flush()


if __name__ == "__main__":
    main()
