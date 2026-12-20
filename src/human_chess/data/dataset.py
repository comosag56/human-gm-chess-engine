"""Streaming PyTorch IterableDataset over bit-packed .npz shards."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from human_chess.encoding import bitboards_batch_to_planes, bitboards_to_planes

_BINARY_PLANE_INDICES = (*range(17), 18, 19)
_SHIFT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_bit_shifts(device: torch.device) -> torch.Tensor:
    shifts = _SHIFT_CACHE.get(device)
    if shifts is None:
        shifts = torch.arange(64, dtype=torch.int64, device=device).view(1, 1, 64)
        _SHIFT_CACHE[device] = shifts
    return shifts


def unpack_bitboards_torch(bitboards: torch.Tensor) -> torch.Tensor:
    """Unpack (N, 20) int64-viewed uint64 bitboards into (N, 20, 8, 8) float32 on any device."""
    n = bitboards.shape[0]
    device = bitboards.device
    shifts = _get_bit_shifts(device)
    planes = torch.empty((n, 20, 8, 8), dtype=torch.float32, device=device)

    binary_bb = bitboards[:, _BINARY_PLANE_INDICES].unsqueeze(-1)
    # In two's complement, ((val >> k) & 1) extracts bit k accurately even for bit 63.
    binary_planes = ((binary_bb >> shifts) & 1).to(dtype=torch.float32).view(n, len(_BINARY_PLANE_INDICES), 8, 8)

    planes[:, :17] = binary_planes[:, :17]
    planes[:, 17] = (bitboards[:, 17].to(dtype=torch.float32) / 100.0).view(n, 1, 1).expand(n, 8, 8)
    planes[:, 18:] = binary_planes[:, 17:]
    return planes


class ShardedChessDataset(IterableDataset):
    """Streams bit-packed chess shards from disk.

    When raw_bitboards=True and batch_size is set, yields compact (B, 20) int64 tensors
    so unpacking can run directly on the GPU (32x less CPU->GPU bandwidth).
    """

    def __init__(
        self,
        shard_dir: Path,
        shuffle: bool = True,
        seed: int = 42,
        batch_size: int | None = None,
        raw_bitboards: bool = False,
    ) -> None:
        super().__init__()
        self.shard_paths = sorted(Path(shard_dir).glob("shard_*.npz"))
        self.shuffle = shuffle
        self.seed = seed
        self.batch_size = batch_size
        self.raw_bitboards = raw_bitboards

    def __iter__(self):
        paths = list(self.shard_paths)
        rng = random.Random(self.seed)
        if self.shuffle:
            rng.shuffle(paths)

        worker = get_worker_info()
        worker_seed = self.seed
        if worker is not None:
            paths = paths[worker.id :: worker.num_workers]
            worker_seed = self.seed + worker.id * 1009
            rng = random.Random(worker_seed)

        np_rng = np.random.default_rng(worker_seed)

        for path in paths:
            with np.load(path) as data:
                bitboards = data["bitboards"]
                moves = data["moves"]
                outcomes = data["outcomes"]

            n = len(moves)
            if self.batch_size is not None:
                order = np_rng.permutation(n) if self.shuffle else np.arange(n)
                for start in range(0, n, self.batch_size):
                    idx = order[start : start + self.batch_size]
                    if self.raw_bitboards:
                        bb_i64 = np.ascontiguousarray(bitboards[idx].view(np.int64))
                        x_tensor = torch.from_numpy(bb_i64)
                    else:
                        x_tensor = torch.from_numpy(bitboards_batch_to_planes(bitboards[idx]))
                    yield (
                        x_tensor,
                        torch.from_numpy(moves[idx].astype(np.int64)),
                        torch.from_numpy(outcomes[idx].astype(np.int64)),
                    )
            else:
                indices = list(range(n))
                if self.shuffle:
                    rng.shuffle(indices)
                for idx in indices:
                    if self.raw_bitboards:
                        x_tensor = torch.from_numpy(bitboards[idx].view(np.int64).copy())
                    else:
                        x_tensor = torch.from_numpy(bitboards_to_planes(bitboards[idx]))
                    yield (
                        x_tensor,
                        torch.tensor(int(moves[idx]), dtype=torch.long),
                        torch.tensor(int(outcomes[idx]), dtype=torch.long),
                    )
