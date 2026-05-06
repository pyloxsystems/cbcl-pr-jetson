"""Linear classifier head + 25-epoch SGD trainer.

The CBCL-PR classifier is one nn.Linear(D, num_classes) per increment. We
re-instantiate fresh weights every increment, exactly as upstream does in
main_file.py:219.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np
import torch
from torch import nn


class LinearHead(nn.Module):
    def __init__(self, dim: int, num_classes: int, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def train_head(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    seed: int,
    num_epochs: int = 25,
    batch_size: int = 64,
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    device: str = "cpu",
) -> tuple[float, dict]:
    """Train one LinearHead for `num_epochs` SGD epochs. Return best test acc."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    dev = torch.device(device)
    dim = x_train.shape[1]
    model = LinearHead(dim=dim, num_classes=num_classes, seed=seed).to(dev)
    optim = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    x_tr = torch.from_numpy(x_train.astype(np.float32)).to(dev)
    y_tr = torch.from_numpy(y_train.astype(np.int64)).to(dev)
    x_te = torch.from_numpy(x_test.astype(np.float32)).to(dev)
    y_te = torch.from_numpy(y_test.astype(np.int64)).to(dev)

    n = x_tr.shape[0]
    best_acc = 0.0
    best_state = None

    for _epoch in range(num_epochs):
        model.train()
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + _epoch))
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            optim.zero_grad()
            loss = criterion(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            optim.step()

        model.eval()
        with torch.inference_mode():
            preds = model(x_te).argmax(dim=1)
            acc = (preds == y_te).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_state = deepcopy(model.state_dict())

    return best_acc, best_state or {}
