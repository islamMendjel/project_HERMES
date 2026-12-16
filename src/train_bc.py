"""Ultra-fast CPU PyTorch 2-layer MLP Behavioral Cloning trainer (8 buttons)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import BUTTON_NAMES
from features import FEATURE_DIM


class SpeedrunMLP(nn.Module):
    """Lightweight 20 -> 128 -> 128 -> 64 -> 8 MLP with LayerNorm for <1ms CPU inference."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dims: Optional[Sequence[int]] = (128, 128, 64),
        hidden_dim: int = 64,
        num_buttons: int = len(BUTTON_NAMES),
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        dims = list(hidden_dims) if hidden_dims is not None else [hidden_dim, hidden_dim]
        layers: List[nn.Module] = []
        in_d = input_dim
        use_ln = len(dims) >= 3 or (len(dims) > 0 and dims[0] >= 128)
        for d in dims:
            layers.append(nn.Linear(in_d, d))
            if use_ln:
                layers.append(nn.LayerNorm(d))
            layers.append(nn.ReLU())
            if use_ln and dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_d = d
        layers.append(nn.Linear(in_d, num_buttons))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def episode_train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    episode_ids: np.ndarray,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split dataset by episode ID so no frames leak between train and validation."""
    unique_eps = np.unique(episode_ids)
    if len(unique_eps) < 2:
        split = max(1, int(round(len(X) * (1.0 - val_ratio))))
        return X[:split], y[:split], X[split:], y[split:]

    rng = np.random.default_rng(seed)
    rng.shuffle(unique_eps)

    n_val = max(1, int(round(len(unique_eps) * val_ratio)))
    val_eps = set(unique_eps[:n_val].tolist())
    val_mask = np.isin(episode_ids, list(val_eps))
    train_mask = ~val_mask

    return X[train_mask], y[train_mask], X[val_mask], y[val_mask]


def tune_button_thresholds(
    probs: np.ndarray, targets: np.ndarray
) -> Tuple[np.ndarray, Dict[str, Tuple[float, float, float]]]:
    """Tune per-button decision thresholds on validation probs to maximize F1."""
    candidates = np.linspace(0.25, 0.85, 13)
    num_buttons = targets.shape[1]
    thresholds = np.full(num_buttons, 0.5, dtype=np.float32)
    metrics: Dict[str, Tuple[float, float, float]] = {}

    for idx in range(num_buttons):
        name = BUTTON_NAMES[idx] if idx < len(BUTTON_NAMES) else f"BTN_{idx}"
        t = targets[:, idx]
        if t.sum() == 0:
            acc = float(((probs[:, idx] >= 0.5).astype(np.float32) == t).mean())
            metrics[name] = (0.5, acc, 1.0)
            continue

        best_th, best_f1, best_acc = 0.5, -1.0, 0.0
        for th in candidates:
            p = (probs[:, idx] >= th).astype(np.float32)
            acc = float((p == t).mean())
            tp = float(((p == 1) & (t == 1)).sum())
            fp = float(((p == 1) & (t == 0)).sum())
            fn = float(((p == 0) & (t == 1)).sum())
            denom = 2.0 * tp + fp + fn
            f1 = (2.0 * tp / denom) if denom > 0 else 1.0
            if f1 > best_f1 or (abs(f1 - best_f1) < 1e-6 and abs(th - 0.5) < abs(best_th - 0.5)):
                best_f1 = f1
                best_acc = acc
                best_th = float(th)

        thresholds[idx] = best_th
        metrics[name] = (best_th, best_acc, best_f1)

    return thresholds, metrics


def train_bc_model(
    data_path: str = "data/datasets/e1m1.npz",
    out_path: str = "data/models/e1m1.pt",
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    npz = np.load(data_path)
    X = npz["X"].astype(np.float32)
    y = npz["y"].astype(np.float32)
    episode_ids = npz["episode_ids"].astype(np.int32)

    X_train, y_train, X_val, y_val = episode_train_val_split(X, y, episode_ids, val_ratio=0.2, seed=seed)

    mean = X_train.mean(axis=0)
    std = np.clip(X_train.std(axis=0), 1e-6, None)

    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std

    train_ds = TensorDataset(torch.from_numpy(X_train_norm), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.from_numpy(X_val_norm)
    y_val_t = torch.from_numpy(y_val)

    hidden_dims = (128, 128, 64)
    model = SpeedrunMLP(input_dim=X.shape[1], hidden_dims=hidden_dims, num_buttons=y.shape[1], dropout=0.05)
    pos_counts = np.clip(y_train.sum(axis=0), 1.0, None)
    neg_counts = len(y_train) - pos_counts
    pos_weight = torch.from_numpy(np.clip(neg_counts / pos_counts, 1.0, 8.0).astype(np.float32))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        n_batches = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.inference_mode():
                val_logits = model(X_val_t)
                val_loss = float(criterion(val_logits, y_val_t).item())
            print(
                f"Epoch {epoch:2d}/{epochs} | train_loss={train_loss / max(n_batches, 1):.4f} | "
                f"val_loss={val_loss:.4f}"
            )

    model.eval()
    with torch.inference_mode():
        val_probs = torch.sigmoid(model(X_val_t)).numpy()

    thresholds, btn_metrics = tune_button_thresholds(val_probs, y_val)
    print("\nValidation Per-Button Metrics (F1-Tuned Thresholds):")
    print(f"{'Button':<14} {'Thresh':>7} {'Acc':>8} {'F1':>8}")
    for name, (th, acc, f1) in btn_metrics.items():
        print(f"{name:<14} {th:7.2f} {acc * 100:7.2f}% {f1:8.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ckpt = {
        "state_dict": model.state_dict(),
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "thresholds": thresholds,
        "button_names": BUTTON_NAMES[: y.shape[1]],
        "input_dim": int(X.shape[1]),
        "hidden_dim": int(hidden_dims[0]),
        "hidden_dims": list(hidden_dims),
        "num_buttons": int(y.shape[1]),
    }
    torch.save(ckpt, out_path)

    elapsed = time.perf_counter() - t0
    print(f"\n[train_bc] Saved model to {out_path} in {elapsed:.2f}s (train={len(X_train)}, val={len(X_val)})")
    return ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BC MLP on Ultimate Doom dataset.")
    parser.add_argument("--map", type=str, default="E1M1")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    slug = args.map.strip().lower()
    data_path = args.data or f"data/datasets/{slug}.npz"
    out_path = args.out or f"data/models/{slug}.pt"

    train_bc_model(
        data_path=data_path,
        out_path=out_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
