# -*- coding: utf-8 -*-
"""Prepare torchvision MNIST raw files from MNIST .gz files already on disk.

This helper deliberately has no download code.  It verifies the standard MNIST
MD5 checksums, then decompresses the four official archives into
``<target>/MNIST/raw``.  The resulting files let ``datasets.MNIST`` use
``download=False``.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="folder containing the 4 MNIST .gz files")
    parser.add_argument("--target", default=str(ROOT / "data"), help="torchvision data root")
    return parser.parse_args()


def main():
    args = parse_args()
    source = Path(args.source)
    raw = Path(args.target) / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, expected in EXPECTED_MD5.items():
        gz_path = source / name
        if not gz_path.exists():
            raise FileNotFoundError(f"Missing local MNIST archive: {gz_path}")
        actual = md5sum(gz_path)
        if actual != expected:
            raise ValueError(f"MD5 mismatch for {gz_path}: {actual} != {expected}")
        output = raw / name[:-3]
        with gzip.open(gz_path, "rb") as src, open(output, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"OK {name}: MD5 verified, decompressed -> {output}")


if __name__ == "__main__":
    main()
