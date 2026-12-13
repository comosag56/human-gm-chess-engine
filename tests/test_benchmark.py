from pathlib import Path
import chess.pgn

from human_chess.data.ingest import build_shards
from human_chess.engine.predictor import HumanChessEngine
from human_chess.eval.benchmark import run_benchmark
from human_chess.model.net import HumanChessNet


def test_run_benchmark_returns_metrics(tmp_path: Path):
    pgn = tmp_path / "bench.pgn"
    g = chess.pgn.Game()
    g.headers["WhiteElo"] = "2650"
    g.headers["BlackElo"] = "2650"
    g.headers["Result"] = "1-0"
    node = g.add_variation(chess.Move.from_uci("e2e4"))
    node = node.add_variation(chess.Move.from_uci("e7e5"))
    node.add_variation(chess.Move.from_uci("g1f3"))
    pgn.write_text(str(g), encoding="utf-8")

    shards = tmp_path / "shards"
    build_shards([pgn], shards, min_elo=2550, shard_size=100, seed=1)

    engine = HumanChessEngine(HumanChessNet(num_blocks=1, channels=8, se_ratio=2), device="cpu")
    metrics = run_benchmark(engine, shards / "train", max_positions=10)
    assert 0.0 <= metrics["top1_acc"] <= 1.0
    assert 0.0 <= metrics["top3_acc"] <= 1.0
    assert metrics["positions_evaluated"] == 3
