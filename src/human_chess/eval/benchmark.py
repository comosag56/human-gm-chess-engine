"""Benchmarks for GM move-matching accuracy, Stockfish divergence, and blunder rate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from human_chess.data.dataset import ShardedChessDataset
from human_chess.engine.predictor import HumanChessEngine


def run_benchmark(
    engine: HumanChessEngine,
    test_shard_dir: Path,
    max_positions: int = 5000,
    batch_size: int = 256,
) -> dict[str, float]:
    """Evaluate Top-1 and Top-3 GM move-matching accuracy on a sharded test set."""
    ds = ShardedChessDataset(test_shard_dir, shuffle=False, batch_size=batch_size)
    loader = DataLoader(ds, batch_size=None)

    top1_hits = 0
    top3_hits = 0
    total = 0

    use_amp = str(engine.device).startswith("cuda")
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported(including_emulation=False))
        else torch.float16
    )

    engine.model.eval()
    with torch.no_grad():
        for x, y_move, _ in loader:
            if total >= max_positions:
                break
            remaining = max_positions - total
            if x.size(0) > remaining:
                x = x[:remaining]
                y_move = y_move[:remaining]

            x = x.to(engine.device)
            y_move = y_move.to(engine.device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                p_logits, _ = engine.model(x)
            probs = F.softmax(p_logits.float(), dim=1)
            top3 = probs.topk(3, dim=1).indices

            top1_hits += int((top3[:, 0] == y_move).sum().item())
            top3_hits += int((top3 == y_move.unsqueeze(1)).any(dim=1).sum().item())
            total += x.size(0)

    if total == 0:
        return {
            "positions_evaluated": 0,
            "top1_acc": 0.0,
            "top3_acc": 0.0,
        }

    return {
        "positions_evaluated": int(total),
        "top1_acc": float(np.round(top1_hits / total, 6)),
        "top3_acc": float(np.round(top3_hits / total, 6)),
    }
