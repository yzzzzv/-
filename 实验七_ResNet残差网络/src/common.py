# -*- coding: utf-8 -*-
"""Shared data, training and evaluation utilities for Lab 7 (ResNet-18)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def seed_everything(seed: int = 42) -> None:
    """Make model initialisation and the shuffled batch order reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loaders(
    data_dir: str,
    n: int,
    batch_size: int = 16,
    seed: int = 42,
    num_workers: int = 4,
):
    """Reproduce the reference subset sampling (``n=5`` -> 1/5, ``n=10`` -> 1/10).

    FashionMNIST is converted from 1x28x28 to 3x224x224, as in the reference
    document, so the official ImageNet-pretrained ResNet-18 input layer can be
    reused unchanged.
    """
    transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
        ]
    )
    train_full = datasets.FashionMNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_full = datasets.FashionMNIST(
        root=data_dir, train=False, download=True, transform=transform
    )

    rng = np.random.default_rng(seed)
    train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
    test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)
    train_dataset = Subset(train_full, train_idx)
    test_dataset = Subset(test_full, test_idx)

    pin_memory = torch.cuda.is_available()
    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(
        train_dataset, shuffle=True, **loader_kwargs
    )
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, device):
    """One standard supervised epoch; the average training loss is tracked."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)
    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, loader, device):
    """Return the reference-style epoch test loss and accuracy plus predictions."""
    model.eval()
    total_loss = 0.0
    correct = 0
    y_true = []
    y_pred = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        # The reference code averages one loss value per batch.
        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        y_pred.extend(preds.cpu().numpy().tolist())
        y_true.extend(labels.cpu().numpy().tolist())

    accuracy = correct / len(loader.dataset)
    average_loss = total_loss / len(loader)
    return average_loss, accuracy, y_true, y_pred


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_history_csv(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def device_description(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return "CPU"
