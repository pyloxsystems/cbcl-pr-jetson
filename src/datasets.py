"""Dataset loaders for CBCL-PR-Jetson.

Returns (PIL image, int label) iterables consistent across CIFAR-100, F-SIOL-310,
and Caltech-101.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
from PIL import Image
import torchvision


def cifar100(root: str | Path, train: bool, download: bool = True):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    return torchvision.datasets.CIFAR100(
        root=str(root), train=train, download=download, transform=None
    )


def iter_pil(dataset) -> Iterator[Tuple[Image.Image, int]]:
    """Yield (PIL.Image RGB, int label) for an arbitrary torchvision dataset."""
    for img, label in dataset:
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        yield img, int(label)
