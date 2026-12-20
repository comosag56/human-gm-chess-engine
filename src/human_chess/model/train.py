"""Mixed-precision AMP training loop with EMA, warmup, gradient clipping, and GPU bitboard unpacking."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from human_chess.data.dataset import ShardedChessDataset, unpack_bitboards_torch
from human_chess.model.net import HumanChessNet


class ModelEMA:
    """Exponential Moving Average of model weights for better generalization at zero inference cost."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])

    def state_dict(self) -> dict[str, Any]:
        return self.ema.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.ema.load_state_dict(state)


def _save_payload(
    model_state: dict[str, Any],
    config: dict[str, Any],
    path: Path,
    epoch: int,
    val_acc: float = 0.0,
    val_loss: float = float("inf"),
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    ema_state: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state": model_state,
        "config": config,
        "epoch": epoch,
        "val_acc": val_acc,
        "val_loss": val_loss,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state"] = scaler.state_dict()
    if ema_state is not None:
        payload["ema_state"] = ema_state
    torch.save(payload, path)


def save_checkpoint(
    model: HumanChessNet,
    path: Path,
    epoch: int,
    val_acc: float = 0.0,
    val_loss: float = float("inf"),
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    ema_state: dict[str, Any] | None = None,
) -> None:
    """Save model weights, architecture config, and optional training state."""
    _save_payload(
        model_state=model.state_dict(),
        config=model.config,
        path=path,
        epoch=epoch,
        val_acc=val_acc,
        val_loss=val_loss,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        ema_state=ema_state,
    )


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


def load_checkpoint_full(path: Path, device: str = "cpu") -> dict[str, Any]:
    """Load full checkpoint dictionary including optimizer, scheduler, scaler, and EMA state."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = HumanChessNet(**cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    return {
        "model": model,
        "epoch": int(ckpt.get("epoch", 0)),
        "val_acc": float(ckpt.get("val_acc", -1.0)),
        "val_loss": float(ckpt.get("val_loss", float("inf"))),
        "optimizer_state": ckpt.get("optimizer_state"),
        "scheduler_state": ckpt.get("scheduler_state"),
        "scaler_state": ckpt.get("scaler_state"),
        "ema_state": ckpt.get("ema_state"),
    }


def _to_planes(x: torch.Tensor, device: str, raw_bitboards: bool) -> torch.Tensor:
    x = x.to(device, non_blocking=True)
    return unpack_bitboards_torch(x) if raw_bitboards else x


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    value_loss_weight: float = 0.15,
    raw_bitboards: bool = False,
) -> tuple[float, float]:
    """Return (avg_loss, top1_accuracy) on a validation DataLoader."""
    model.eval()
    ce = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y_move, y_wdl in loader:
            x = _to_planes(x, device, raw_bitboards)
            y_move = y_move.to(device, non_blocking=True)
            y_wdl = y_wdl.to(device, non_blocking=True)
            p_logits, v_logits = model(x)
            loss = ce(p_logits, y_move) + value_loss_weight * ce(v_logits, y_wdl)
            total_loss += float(loss.item()) * x.size(0)
            correct += int((p_logits.argmax(dim=1) == y_move).sum().item())
            total += x.size(0)

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 0,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(total_epochs, 1)
    warmup = max(warmup_epochs, 0)

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        progress = float(epoch_idx - warmup) / float(max(total - warmup, 1))
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_pipeline(
    shard_dir: Path,
    out_dir: Path,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    resume_from: Path | None = None,
    device: str | None = None,
    model_config: dict[str, Any] | None = None,
    value_loss_weight: float = 0.15,
    label_smoothing: float = 0.0,
    grad_clip: float = 1.0,
    warmup_epochs: int = 0,
    ema_decay: float = 0.999,
    num_workers: int = 0,
    raw_bitboards: bool = True,
    reset_optimizer: bool = False,
) -> Path:
    """Train HumanChessNet on sharded datasets using AMP, EMA, warmup+cosine LR, and GPU unpacking."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    start_epoch = 0
    best_acc = -1.0
    best_loss = float("inf")
    resumed: dict[str, Any] | None = None

    if resume_from is not None:
        resumed = load_checkpoint_full(resume_from, device=dev)
        model = resumed["model"]
        start_epoch = resumed["epoch"]
        best_acc = resumed["val_acc"]
        best_loss = resumed["val_loss"]
    else:
        cfg = model_config or {}
        model = HumanChessNet(**cfg).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = _make_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    if resumed is not None and not reset_optimizer:
        if resumed["optimizer_state"] is not None:
            optimizer.load_state_dict(resumed["optimizer_state"])
            print(f"Resumed optimizer state from epoch {start_epoch}.", flush=True)
        if resumed["scheduler_state"] is not None:
            scheduler.load_state_dict(resumed["scheduler_state"])
        if resumed["scaler_state"] is not None and use_scaler:
            scaler.load_state_dict(resumed["scaler_state"])
        if ema is not None and resumed["ema_state"] is not None:
            ema.load_state_dict(resumed["ema_state"])
            print("Resumed EMA weights.", flush=True)

    policy_ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    value_ce = nn.CrossEntropyLoss()

    val_dir = shard_dir / "val"
    has_val = val_dir.exists() and any(val_dir.glob("shard_*.npz"))
    best_acc_path = out_dir / "best_acc.pt"
    best_loss_path = out_dir / "best_loss.pt"

    loader_kwargs: dict[str, Any] = {
        "batch_size": None,
        "pin_memory": use_amp,
        "num_workers": num_workers,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
        model.train()
        train_ds = ShardedChessDataset(
            shard_dir / "train",
            shuffle=True,
            seed=42 + epoch,
            batch_size=batch_size,
            raw_bitboards=raw_bitboards,
        )
        train_loader = DataLoader(train_ds, **loader_kwargs)

        running_loss = 0.0
        seen = 0
        for x, y_move, y_wdl in train_loader:
            x = _to_planes(x, dev, raw_bitboards)
            y_move = y_move.to(dev, non_blocking=True)
            y_wdl = y_wdl.to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                p_logits, v_logits = model(x)
                loss = policy_ce(p_logits, y_move) + value_loss_weight * value_ce(v_logits, y_wdl)

            if use_scaler:
                scaler.scale(loss).backward()
                if grad_clip > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            if ema is not None:
                ema.update(model)

            running_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)

        scheduler.step()
        train_loss = running_loss / seen if seen > 0 else 0.0

        eval_model = ema.ema if ema is not None else model
        val_loss, val_acc = (0.0, 0.0)
        if has_val:
            val_ds = ShardedChessDataset(
                val_dir,
                shuffle=False,
                batch_size=batch_size,
                raw_bitboards=raw_bitboards,
            )
            val_loader = DataLoader(val_ds, **loader_kwargs)
            val_loss, val_acc = evaluate(
                eval_model,
                val_loader,
                dev,
                value_loss_weight=value_loss_weight,
                raw_bitboards=raw_bitboards,
            )

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
            f"val_acc={val_acc:.4f}, lr={current_lr:.2e}",
            flush=True,
        )

        ema_state = ema.state_dict() if ema is not None else None
        ckpt_path = out_dir / f"epoch_{epoch:03d}.pt"
        save_checkpoint(
            model,
            ckpt_path,
            epoch=epoch,
            val_acc=val_acc,
            val_loss=val_loss,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if use_scaler else None,
            ema_state=ema_state,
        )

        # Save EMA weights directly into best_acc.pt / best_loss.pt for best inference accuracy.
        best_state = ema_state if ema_state is not None else model.state_dict()
        if val_acc > best_acc or not best_acc_path.exists():
            best_acc = val_acc
            _save_payload(
                model_state=best_state,
                config=model.config,
                path=best_acc_path,
                epoch=epoch,
                val_acc=val_acc,
                val_loss=val_loss,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler if use_scaler else None,
                ema_state=ema_state,
            )
        if val_loss < best_loss or not best_loss_path.exists():
            best_loss = val_loss
            _save_payload(
                model_state=best_state,
                config=model.config,
                path=best_loss_path,
                epoch=epoch,
                val_acc=val_acc,
                val_loss=val_loss,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler if use_scaler else None,
                ema_state=ema_state,
            )

    return best_acc_path
