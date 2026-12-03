"""Solutions for Day 8: nn.Module, Dataset/DataLoader, and a full training loop."""
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def make_circles(n=1000, noise=0.1, seed=0):
    """PROVIDED. Two concentric rings: X (n, 2) float32, y (n,) int64 in {0, 1}."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    r = np.where(y == 1, 1.0, 0.4) + rng.normal(0, noise, n)
    theta = rng.uniform(0, 2 * np.pi, n)
    X = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    return X.astype(np.float32), y.astype(np.int64)


def set_seed(seed):
    """Seed python's random, numpy's global RNG and torch, for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ArrayDataset(Dataset):
    """Wrap X (n, d) and y (n,) numpy arrays. dataset[i] -> (x_i float32 tensor, y_i long tensor)."""

    def __init__(self, X, y):
        """Convert once: self.X float32 tensor, self.y long tensor."""
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        """Number of examples."""
        return len(self.y)

    def __getitem__(self, i):
        """Return (X[i], y[i])."""
        return self.X[i], self.y[i]


class MLP(nn.Module):
    """in_dim -> hidden -> ReLU -> hidden -> ReLU -> out_dim (logits, no softmax)."""

    def __init__(self, in_dim, hidden, out_dim):
        # Hint: call super().__init__() FIRST, then assign layers as attributes (or nn.Sequential)
        """Build the layers (nn.Sequential is fine)."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        """x: (batch, in_dim) -> logits (batch, out_dim)."""
        return self.net(x)


def train_one_epoch(model, loader, optimizer, loss_fn, max_grad_norm=1.0):
    """One pass over loader. Clip gradients to max_grad_norm. Return the mean loss (a float).

    Remember model.train().
    """
    # Hint: torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm) goes between
    # Hint: backward() and step().
    model.train()
    total, count = 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total += loss.item() * len(yb)
        count += len(yb)
    return total / count


@torch.no_grad()
def accuracy(model, loader):
    """Fraction of correct argmax predictions over loader. Use model.eval()."""
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        correct += (model(xb).argmax(-1) == yb).sum().item()
        total += len(yb)
    return correct / total


def fit(seed=0, epochs=30, hidden=32, lr=1e-2, batch_size=64):
    """Train an MLP on make_circles: 800 train / 200 test split, AdamW, CrossEntropyLoss.

    Return (model, history) where history is a list of dicts
    {"epoch", "train_loss", "test_acc"}, one per epoch.
    """
    set_seed(seed)
    X, y = make_circles(1000, seed=seed)
    train_ds, test_ds = ArrayDataset(X[:800], y[:800]), ArrayDataset(X[800:], y[800:])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=256)
    model = MLP(2, hidden, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        loss = train_one_epoch(model, train_dl, opt, loss_fn)
        history.append({"epoch": epoch, "train_loss": loss, "test_acc": accuracy(model, test_dl)})
    return model, history


def save_and_load(model, path, **mlp_kwargs):
    """Save model.state_dict() to path, build a fresh MLP(**mlp_kwargs), load the weights, return it."""
    torch.save(model.state_dict(), path)
    fresh = MLP(**mlp_kwargs)
    fresh.load_state_dict(torch.load(path))
    return fresh
