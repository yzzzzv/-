# -*- coding: utf-8 -*-
"""Lab 7 main experiment: fine-tune ImageNet-pretrained ResNet-18 on FashionMNIST.

Reference protocol: 1/5 of the data, batch size 16, 10 epochs, Adam(lr=1e-5).
Run from the repository root, for example:

    python src/train_resnet18.py --data-dir data
"""
from __future__ import annotations

import argparse
import contextlib
import io
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from sklearn.metrics import confusion_matrix
from torchvision import models
from torchsummary import summary

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CLASS_NAMES,
    build_loaders,
    device_description,
    evaluate,
    save_history_csv,
    save_json,
    seed_everything,
    train_one_epoch,
)

ROOT = Path(__file__).resolve().parents[1]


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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--image-dir", default=str(ROOT / "images"))
    parser.add_argument("--result-dir", default=str(ROOT / "results"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n", type=int, default=5, help="1/n of the dataset")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-summary", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    image_dir = Path(args.image_dir)
    result_dir = Path(args.result_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    log_path = result_dir / "train_n5.log"

    with open(log_path, "w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        sys.stdout = Tee(original_stdout, log_file)
        try:
            seed_everything(args.seed)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print("=" * 72)
            print("Lab 7 - ResNet-18 fine-tuning on FashionMNIST")
            print("=" * 72)
            print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
            print(f"Python: {platform.python_version()} | OS: {platform.platform()}")
            print(f"PyTorch: {torch.__version__} | torchvision: {torchvision.__version__}")
            print(f"Device: {device} ({device_description(device)})")
            print(
                f"Protocol: n={args.n}, epochs={args.epochs}, "
                f"batch_size={args.batch_size}, Adam lr={args.lr}"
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
            print(
                f"Train batches: {len(train_loader):,} | "
                f"Test batches: {len(test_loader):,}"
            )

            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            model.fc = nn.Linear(model.fc.in_features, 10)
            model = model.to(device)
            optimizer = optim.Adam(model.parameters(), lr=args.lr)

            if not args.no_summary:
                print("\nModel summary (torchsummary, input 3x224x224):")
                buffer = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buffer):
                        summary(model, input_size=(3, 224, 224), device=str(device))
                    print(buffer.getvalue().rstrip())
                except Exception as exc:  # keep training possible if display fails
                    print(f"torchsummary unavailable: {type(exc).__name__}: {exc}")
            print()

            history = []
            all_labels = []
            all_preds = []
            start = time.perf_counter()
            for epoch in range(1, args.epochs + 1):
                epoch_start = time.perf_counter()
                train_loss = train_one_epoch(model, train_loader, optimizer, device)
                test_loss, accuracy, labels, preds = evaluate(model, test_loader, device)
                all_labels, all_preds = labels, preds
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
                    f"Epoch [{epoch}/{args.epochs}]  Loss: {test_loss:.4f}  "
                    f"Acc: {accuracy:.4f}  "
                    f"(train_loss={train_loss:.4f}, {elapsed:.1f}s)"
                )

            total_seconds = time.perf_counter() - start
            print(f"\nFinished in {total_seconds:.1f}s ({total_seconds / 60:.2f} min)")
            print(
                f"Final test accuracy: {history[-1]['test_accuracy']:.4f} | "
                f"Final test loss: {history[-1]['test_loss']:.4f}"
            )

            # ---- Loss / accuracy curves (reference: resnet18_loss_acc.png) ----
            plt.figure(figsize=(10, 4))
            plt.subplot(1, 2, 1)
            plt.plot([h["test_loss"] for h in history], marker="o")
            plt.title("Test Loss Curve")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.subplot(1, 2, 2)
            plt.plot([h["test_accuracy"] for h in history], marker="o")
            plt.title("Test Accuracy Curve")
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy")
            plt.tight_layout()
            curves_path = image_dir / "01_training_curves.png"
            plt.savefig(curves_path, dpi=200, bbox_inches="tight")
            plt.close()

            # ---- Confusion matrix (reference: resnet18_confusion_matrix.png) ----
            class_names = [str(i) for i in range(10)]
            cm = confusion_matrix(all_labels, all_preds)
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names,
            )
            plt.xlabel("Predicted Label")
            plt.ylabel("True Label")
            plt.title("Confusion Matrix")
            plt.tight_layout()
            cm_path = image_dir / "02_confusion_matrix.png"
            plt.savefig(cm_path, dpi=200, bbox_inches="tight")
            plt.close()

            save_history_csv(result_dir / "train_n5_history.csv", history)
            save_json(
                result_dir / "train_n5_metrics.json",
                {
                    "protocol": {
                        "dataset": "FashionMNIST",
                        "n": args.n,
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "optimizer": "Adam",
                        "lr": args.lr,
                        "seed": args.seed,
                        "selection": "numpy.random.default_rng(42).choice",
                        "input": "Resize(224) -> Grayscale(3) -> ToTensor",
                    },
                    "environment": {
                        "python": platform.python_version(),
                        "torch": torch.__version__,
                        "cuda_available": torch.cuda.is_available(),
                        "device": str(device),
                        "device_name": device_description(device),
                    },
                    "train_samples": len(train_loader.dataset),
                    "test_samples": len(test_loader.dataset),
                    "history": history,
                    "final_accuracy": history[-1]["test_accuracy"],
                    "final_test_loss": history[-1]["test_loss"],
                    "total_seconds": total_seconds,
                    "class_names": CLASS_NAMES,
                    "confusion_matrix": cm.tolist(),
                },
            )
            print(f"Saved: {curves_path}")
            print(f"Saved: {cm_path}")
            print(f"Saved: {result_dir / 'train_n5_history.csv'}")
            print(f"Saved: {result_dir / 'train_n5_metrics.json'}")
        finally:
            sys.stdout = original_stdout
            log_file.flush()


if __name__ == "__main__":
    main()
