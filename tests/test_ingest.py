from pathlib import Path
import chess
import chess.pgn
import torch

from human_chess.data.dataset import ShardedChessDataset
from human_chess.data.ingest import build_shards, iter_filtered_games


def _write_sample_pgn(path: Path) -> None:
    games = []
    for i, (w_elo, b_elo) in enumerate([(2600, 2580), (2400, 2650), (2700, 2710), (2550, 2550)]):
        g = chess.pgn.Game()
        g.headers["Event"] = f"Test {i}"
        g.headers["WhiteElo"] = str(w_elo)
        g.headers["BlackElo"] = str(b_elo)
        g.headers["Result"] = "1-0" if i % 2 == 0 else "1/2-1/2"
        node = g.add_variation(chess.Move.from_uci("e2e4"))
        node = node.add_variation(chess.Move.from_uci("e7e5"))
        node.add_variation(chess.Move.from_uci("g1f3"))
        games.append(str(g))
    path.write_text("\n\n".join(games), encoding="utf-8")


def test_elo_filter_and_raw_moves(tmp_path: Path):
    pgn = tmp_path / "sample.pgn"
    _write_sample_pgn(pgn)
    kept = list(iter_filtered_games([pgn], min_elo=2550))
    assert len(kept) == 3  # 2400 vs 2650 excluded


def test_game_level_split_no_leakage(tmp_path: Path):
    pgn = tmp_path / "many.pgn"
    blocks = []
    for i in range(20):
        g = chess.pgn.Game()
        g.headers["Event"] = f"G{i}"
        g.headers["WhiteElo"] = "2600"
        g.headers["BlackElo"] = "2600"
        g.headers["Result"] = "1-0"
        node = g.add_variation(chess.Move.from_uci("e2e4"))
        node = node.add_variation(chess.Move.from_uci("e7e5"))
        node.add_variation(chess.Move.from_uci("g1f3"))
        blocks.append(str(g))
    pgn.write_text("\n\n".join(blocks), encoding="utf-8")

    out_dir = tmp_path / "shards"
    counts = build_shards([pgn], out_dir, min_elo=2550, shard_size=100, seed=42)
    assert counts["train"] + counts["val"] + counts["test"] == 60
    assert counts["train"] % 3 == 0 and counts["val"] % 3 == 0 and counts["test"] % 3 == 0

    ds = ShardedChessDataset(out_dir / "train", shuffle=False)
    sample_x, sample_y, sample_wdl = next(iter(ds))
    assert sample_x.shape == (20, 8, 8) and sample_x.dtype == torch.float32
    assert 0 <= int(sample_y) < 1858
    assert int(sample_wdl) in (0, 1, 2)
