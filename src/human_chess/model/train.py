"""Mixed-precision AMP training loop and checkpoint management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from human_chess.data.dataset import ShardedChessDataset
from human_chess.model.net import HumanChessNet


def save_checkpoint(
    model: HumanChessNet,
    path: Path,
    epoch: int,
    val_acc: float = 0.0,
    val_loss: float = float("inf"),
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Save model weights, architecture config, and training metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state": model.state_dict(),
        "config": model.config,
        "epoch": epoch,
        "val_acc": val_acc,
        "val_loss": val_loss,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[HumanChessNet, dict[str, Any]]:
    """Load HumanChessNet and metadata from a checkpoint file."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = HumanChessNet(**cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    meta = {
        "epoch": ckpt.get("epoch", 0),
        "val_acc": ckpt.get("val_acc", 0.0),
        "val_loss": ckpt.get("val_loss", float("inf")),
    }
    return model, meta


def evaluate(model: HumanChessNet, loader: DataLoader, device: str) -> tuple[float, float]:
    """Return (avg_loss, top1_accuracy) on a validation DataLoader."""
    model.eval()
    ce = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y_move, y_wdl in loader:
            x = x.to(device, non_blocking=True)
            y_move = y_move.to(device, non_blocking=True)
            y_wdl = y_wdl.to(device, non_blocking=True)
            p_logits, v_logits = model(x)
            loss = ce(p_logits, y_move) + 0.5 * ce(v_logits, y_wdl)
            total_loss += float(loss.item()) * x.size(0)
            correct += int((p_logits.argmax(dim=1) == y_move).sum().item())
            total += x.size(0)

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


def train_pipeline(
    shard_dir: Path,
    out_dir: Path,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    resume_from: Path | None = None,
    device: str | None = None,
) -> Path:
    """Train HumanChessNet on sharded datasets using fp16 AMP on CUDA when available."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.startswith("cuda")

    start_epoch = 0
    best_acc = -1.0
    best_loss = float("inf")
    if resume_from is not None:
        model, meta = load_checkpoint(resume_from, device=dev)
        start_epoch = int(meta["epoch"])
        best_acc = float(meta.get("val_acc", -1.0))
        best_loss = float(meta.get("val_loss", float("inf")))
    else:
        model = HumanChessNet().to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ce = nn.CrossEntropyLoss()

    val_dir = shard_dir / "val"
    has_val = val_dir.exists() and any(val_dir.glob("shard_*.npz"))
    best_acc_path = out_dir / "best_acc.pt"
    best_loss_path = out_dir / "best_loss.pt"

    for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
        model.train()
        train_ds = ShardedChessDataset(
            shard_dir / "train", shuffle=True, seed=42 + epoch, batch_size=batch_size
        )
        train_loader = DataLoader(train_ds, batch_size=None, pin_memory=use_amp)

        for x, y_move, y_wdl in train_loader:
            x = x.to(dev, non_blocking=True)
            y_move = y_move.to(dev, non_blocking=True)
            y_wdl = y_wdl.to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                p_logits, v_logits = model(x)
                loss = ce(p_logits, y_move) + 0.5 * ce(v_logits, y_wdl)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        val_loss, val_acc = (0.0, 0.0)
        if has_val:
            val_ds = ShardedChessDataset(val_dir, shuffle=False, batch_size=batch_size)
            val_loader = DataLoader(val_ds, batch_size=None, pin_memory=use_amp)
            val_loss, val_acc = evaluate(model, val_loader, dev)

        print(f"Epoch {epoch}: val_loss={val_loss:.4f}, val_acc={val_acc:.4f}", flush=True)
        ckpt_path = out_dir / f"epoch_{epoch:03d}.pt"
        save_checkpoint(model, ckpt_path, epoch=epoch, val_acc=val_acc, val_loss=val_loss, optimizer=optimizer)
        if val_acc > best_acc or not best_acc_path.exists():
            best_acc = val_acc
            save_checkpoint(model, best_acc_path, epoch=epoch, val_acc=val_acc, val_loss=val_loss, optimizer=optimizer)
        if val_loss < best_loss or not best_loss_path.exists():
            best_loss = val_loss
            save_checkpoint(model, best_loss_path, epoch=epoch, val_acc=val_acc, val_loss=val_loss, optimizer=optimizer)

    return best_acc_path
