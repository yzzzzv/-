# -*- coding: utf-8 -*-
"""Draw a small, deterministic preview of the FashionMNIST test images."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets

from common import CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--out", default=str(ROOT / "images" / "00_dataset_samples.png"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = datasets.FashionMNIST(args.data_dir, train=False, download=True)
    rng = np.random.default_rng(args.seed)
    fig, axes = plt.subplots(3, 5, figsize=(10, 6.2))
    for ax, class_id in zip(axes.flat, range(10)):
        indices = np.flatnonzero(np.asarray(dataset.targets) == class_id)
        index = int(rng.choice(indices))
        image, label = dataset[index]
        ax.imshow(np.asarray(image), cmap="gray")
        ax.set_title(f"{label}: {CLASS_NAMES[label]}", fontsize=9)
        ax.axis("off")
    # Also show a second example for each of the first five classes.
    for ax, class_id in zip(axes.flat[10:], range(5)):
        indices = np.flatnonzero(np.asarray(dataset.targets) == class_id)
        index = int(rng.choice(indices))
        image, label = dataset[index]
        ax.imshow(np.asarray(image), cmap="gray")
        ax.set_title(f"{label}: {CLASS_NAMES[label]}", fontsize=9)
        ax.axis("off")
    fig.suptitle("FashionMNIST samples (28x28 grayscale)", fontsize=14)
    fig.tight_layout()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")
    print("Dataset class names:", ", ".join(CLASS_NAMES))


if __name__ == "__main__":
    main()
