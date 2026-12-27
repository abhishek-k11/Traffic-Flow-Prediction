"""Training loop with validation-based early stopping."""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import TrafficData, WindowLoader, split_origins
from .models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, loader, device="cpu") -> np.ndarray:
    model.eval()
    out = [model(x.to(device), t.to(device), d.to(device)).cpu() for x, t, d, _ in loader]
    return torch.cat(out).clamp(min=0).numpy()  # a vehicle count cannot be negative


@torch.no_grad()
def validation_mae(model, loader, device="cpu") -> float:
    model.eval()
    total = count = 0
    for x, t, d, y in loader:
        error = (model(x.to(device), t.to(device), d.to(device)).cpu().clamp(min=0) - y).abs()
        total += error.sum().item()
        count += error.numel()
    return total / count


def fit(
    name: str,
    data: TrafficData,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    seed: int = 0,
    checkpoint: str | Path | None = None,
    device: str = "cpu",
    log=print,
):
    """Train ``name`` and return (best model, per-epoch history).

    The best epoch is chosen on the validation split. The test split is not touched here.
    """
    set_seed(seed)
    origins = split_origins(len(data.flow))
    train_flow = data.flow[: origins["train"][-1] + 1]
    model = build_model(name, train_flow.mean(), train_flow.std(), data.adjacency).to(device)
    train_loader = WindowLoader(data, origins["train"], batch_size, shuffle=True)
    val_loader = WindowLoader(data, origins["val"], 256)

    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs, eta_min=lr / 50)
    best_mae, best_state, best_epoch, history = float("inf"), None, 0, []

    for epoch in range(1, epochs + 1):
        start, running = time.time(), 0.0
        model.train()
        for x, t, d, y in train_loader:
            loss = (model(x.to(device), t.to(device), d.to(device)) - y.to(device)).abs().mean()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 500.0)
            optimiser.step()
            running += loss.item()
        schedule.step()
        val = validation_mae(model, val_loader, device)
        row = {"epoch": epoch, "train_mae": running / len(train_loader), "val_mae": val}
        history.append(row)
        log(
            f"[{name} seed {seed}] epoch {epoch:3d}  train {row['train_mae']:.2f}  "
            f"val {val:.2f}  ({time.time() - start:.0f}s)"
        )
        if val < best_mae:
            best_mae, best_epoch = val, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            log(f"stopping early, best epoch was {best_epoch}")
            break

    model.load_state_dict(best_state)
    if checkpoint:
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
        state = {k: v.cpu() for k, v in best_state.items()}
        torch.save({"name": name, "sensors": data.num_sensors, "state": state}, checkpoint)
    return model.eval(), history
