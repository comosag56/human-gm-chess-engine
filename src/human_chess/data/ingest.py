"""PGN archive fetching, Elo filtering, and bit-packed shard generation."""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Iterator
import zipfile

import chess
import chess.pgn
import numpy as np
import requests
import zstandard as zstd

from human_chess.encoding import (
    board_to_planes,
    move_to_policy_index,
    planes_to_bitboards,
)

_RESULT_MAP = {
    "1-0": 1,
    "0-1": -1,
    "1/2-1/2": 0,
}


def fetch_pgn_archive(url: str, dest_dir: Path) -> Path:
    """Download a PGN archive (.pgn, .pgn.zst, or .zip) and return the extracted .pgn path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    filename = url.rstrip("/").split("/")[-1] or "archive.pgn"
    raw_path = dest_dir / filename

    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with raw_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    if filename.endswith(".zst"):
        out_path = dest_dir / filename[:-4]
        dctx = zstd.ZstdDecompressor()
        with raw_path.open("rb") as src, out_path.open("wb") as dst:
            dctx.copy_stream(src, dst)
        return out_path

    if filename.endswith(".zip"):
        with zipfile.ZipFile(raw_path, "r") as zf:
            pgn_names = [n for n in zf.namelist() if n.lower().endswith(".pgn")]
            if not pgn_names:
                raise ValueError(f"No .pgn file found inside {raw_path}")
            extracted = Path(zf.extract(pgn_names[0], dest_dir))
            return extracted

    return raw_path


def _parse_elo(val: str | None) -> int:
    if not val:
        return 0
    try:
        return int(val.strip())
    except ValueError:
        return 0


def _open_pgn_text(path: Path):
    if path.suffix == ".zst":
        dctx = zstd.ZstdDecompressor()
        fh = path.open("rb")
        reader = dctx.stream_reader(fh)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace"), fh
    fh = path.open("r", encoding="utf-8", errors="replace")
    return fh, fh


def iter_filtered_games(pgn_paths: list[Path], min_elo: int = 2550) -> Iterator[chess.pgn.Game]:
    """Yield games where both players have Elo >= min_elo and a decisive/draw result."""
    for path in pgn_paths:
        text_stream, raw_handle = _open_pgn_text(path)
        try:
            while True:
                game = chess.pgn.read_game(text_stream)
                if game is None:
                    break
                w_elo = _parse_elo(game.headers.get("WhiteElo"))
                b_elo = _parse_elo(game.headers.get("BlackElo"))
                result = game.headers.get("Result", "")
                if w_elo >= min_elo and b_elo >= min_elo and result in _RESULT_MAP:
                    yield game
        finally:
            text_stream.close()
            if raw_handle is not text_stream:
                raw_handle.close()


def _wdl_from_side_perspective(white_result: int, turn: chess.Color) -> int:
    # Returns 0=loss, 1=draw, 2=win for side to move
    if white_result == 0:
        return 1
    side_sign = 1 if turn == chess.WHITE else -1
    return 2 if (white_result * side_sign) > 0 else 0


class _ShardWriter:
    def __init__(self, split_dir: Path, shard_size: int) -> None:
        self.split_dir = split_dir
        self.shard_size = shard_size
        self.split_dir.mkdir(parents=True, exist_ok=True)
        self.bb_buf: list[np.ndarray] = []
        self.move_buf: list[int] = []
        self.wdl_buf: list[int] = []
        self.shard_idx = 0
        self.total = 0

    def add(self, bb: np.ndarray, move_idx: int, wdl: int) -> None:
        self.bb_buf.append(bb)
        self.move_buf.append(move_idx)
        self.wdl_buf.append(wdl)
        self.total += 1
        if len(self.bb_buf) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.bb_buf:
            return
        out_path = self.split_dir / f"shard_{self.shard_idx:05d}.npz"
        np.savez(
            out_path,
            bitboards=np.stack(self.bb_buf).astype(np.uint64),
            moves=np.asarray(self.move_buf, dtype=np.uint16),
            outcomes=np.asarray(self.wdl_buf, dtype=np.int8),
        )
        self.shard_idx += 1
        self.bb_buf.clear()
        self.move_buf.clear()
        self.wdl_buf.clear()


def build_shards(
    pgn_paths: list[Path],
    out_dir: Path,
    min_elo: int = 2550,
    shard_size: int = 100_000,
    seed: int = 42,
    max_positions: int | None = None,
) -> dict[str, int]:
    """Convert filtered PGNs into bit-packed uint64 shards with game-level 90/5/5 split."""
    rng = random.Random(seed)
    writers = {
        "train": _ShardWriter(out_dir / "train", shard_size),
        "val": _ShardWriter(out_dir / "val", shard_size),
        "test": _ShardWriter(out_dir / "test", shard_size),
    }

    total_positions = 0
    for game in iter_filtered_games(pgn_paths, min_elo=min_elo):
        r = rng.random()
        split = "train" if r < 0.90 else ("val" if r < 0.95 else "test")
        writer = writers[split]
        white_res = _RESULT_MAP[game.headers["Result"]]

        board = game.board()
        last_move: chess.Move | None = None
        for move in game.mainline_moves():
            planes = board_to_planes(board, last_move=last_move)
            bb = planes_to_bitboards(planes, halfmove_clock=board.halfmove_clock)
            move_idx = move_to_policy_index(move, board.turn)
            wdl = _wdl_from_side_perspective(white_res, board.turn)
            writer.add(bb, move_idx, wdl)
            board.push(move)
            last_move = move
            total_positions += 1
            if max_positions is not None and total_positions >= max_positions:
                break
        if max_positions is not None and total_positions >= max_positions:
            break

    for w in writers.values():
        w.flush()

    return {k: w.total for k, w in writers.items()}
