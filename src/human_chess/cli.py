"""Command-line interface for ingesting PGNs, training, benchmarking, UCI, and Web UI."""

from __future__ import annotations

import argparse
from pathlib import Path

from human_chess.config import get_settings
from human_chess.data.ingest import build_shards, fetch_pgn_archive
from human_chess.engine.predictor import HumanChessEngine
from human_chess.eval.benchmark import run_benchmark
from human_chess.model.net import HumanChessNet
from human_chess.model.train import load_checkpoint, train_pipeline
from human_chess.uci import run_uci_loop


def _load_engine(checkpoint: Path | None, stockfish: Path | None) -> HumanChessEngine:
    settings = get_settings()
    ckpt = checkpoint or settings.checkpoint_path
    sf = stockfish or settings.stockfish_path
    meta: dict = {}
    if ckpt and ckpt.exists():
        model, meta = load_checkpoint(ckpt)
    else:
        model = HumanChessNet(
            num_blocks=settings.num_res_blocks,
            channels=settings.num_channels,
            se_ratio=settings.se_ratio,
            policy_size=settings.policy_size,
        )
    return HumanChessEngine(model=model, stockfish_path=sf, metadata=meta)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="human-chess")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Download a PGN archive")
    p_fetch.add_argument("url")
    p_fetch.add_argument("--out", type=Path, default=settings.data_dir / "raw")

    p_ingest = sub.add_parser("ingest", help="Filter 2550+ PGNs and build bit-packed shards")
    p_ingest.add_argument("pgns", nargs="+", type=Path)
    p_ingest.add_argument("--out", type=Path, default=settings.data_dir / "shards")
    p_ingest.add_argument("--min-elo", type=int, default=settings.min_elo)
    p_ingest.add_argument("--max-positions", type=int, default=None)

    p_train = sub.add_parser("train", help="Train SE-ResNet on shards")
    p_train.add_argument("--shards", type=Path, default=settings.data_dir / "shards")
    p_train.add_argument("--out", type=Path, default=settings.checkpoints_dir)
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.add_argument("--batch-size", type=int, default=256)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--resume", type=Path, default=None)

    p_bench = sub.add_parser("benchmark", help="Evaluate GM move-matching accuracy")
    p_bench.add_argument("--checkpoint", type=Path, default=None)
    p_bench.add_argument("--shards", type=Path, default=settings.data_dir / "shards" / "test")
    p_bench.add_argument("--max-positions", type=int, default=5000)

    p_uci = sub.add_parser("uci", help="Run stdio UCI engine")
    p_uci.add_argument("--checkpoint", type=Path, default=None)
    p_uci.add_argument("--stockfish", type=Path, default=None)

    p_serve = sub.add_parser("serve", help="Start FastAPI Web UI")
    p_serve.add_argument("--checkpoint", type=Path, default=None)
    p_serve.add_argument("--stockfish", type=Path, default=None)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command == "fetch":
        print(fetch_pgn_archive(args.url, args.out))
    elif args.command == "ingest":
        print(build_shards(args.pgns, args.out, min_elo=args.min_elo, max_positions=args.max_positions))
    elif args.command == "train":
        print(
            train_pipeline(
                args.shards,
                args.out,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                resume_from=args.resume,
            )
        )
    elif args.command == "benchmark":
        engine = _load_engine(args.checkpoint, None)
        print(run_benchmark(engine, args.shards, max_positions=args.max_positions))
    elif args.command == "uci":
        run_uci_loop(_load_engine(args.checkpoint, args.stockfish))
    elif args.command == "serve":
        import uvicorn
        from human_chess.web.server import create_app

        app = create_app(_load_engine(args.checkpoint, args.stockfish))
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
