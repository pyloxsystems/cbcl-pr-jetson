"""ResNet feature extraction, faithful to upstream img_to_vec.py.

We strip the final fully-connected layer of a torchvision ResNet, take the
post-avgpool 512-d vector, and apply ImageNet normalization. This matches the
upstream Img2Vec class but is batched, vectorized, and free of the upstream
hook bug (img_to_vec.py:69, len(img)==3 path).
"""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import torch
from torch import nn
import torchvision.models as models
import torchvision.transforms as T

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_backbone(arch: str) -> Tuple[nn.Module, int]:
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        dim = 512
    elif arch == "resnet34":
        m = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        dim = 512
    else:
        raise ValueError(f"unsupported arch: {arch}")
    m.fc = nn.Identity()
    m.eval()
    return m, dim


def _build_transform() -> T.Compose:
    return T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ]
    )


class FeatureExtractor:
    def __init__(self, arch: str = "resnet34", device: str | torch.device = "cuda", batch_size: int = 256):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model, self.feature_dim = _build_backbone(arch)
        self.model = self.model.to(self.device)
        self.transform = _build_transform()

    @torch.inference_mode()
    def extract(self, images_labels: Iterable[Tuple]) -> Tuple[np.ndarray, np.ndarray]:
        feats: list[np.ndarray] = []
        labels: list[int] = []
        batch_imgs: list[torch.Tensor] = []
        batch_lbls: list[int] = []

        def flush():
            if not batch_imgs:
                return
            x = torch.stack(batch_imgs).to(self.device, non_blocking=True)
            y = self.model(x).detach().cpu().numpy()
            feats.append(y)
            labels.extend(batch_lbls)
            batch_imgs.clear()
            batch_lbls.clear()

        for img, lbl in images_labels:
            batch_imgs.append(self.transform(img))
            batch_lbls.append(lbl)
            if len(batch_imgs) >= self.batch_size:
                flush()
        flush()

        return np.concatenate(feats, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int64)
