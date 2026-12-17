from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Central configuration for training, inference, and serving."""

    project_root: Path = Path(__file__).resolve().parents[2]
    data_dir: Path = project_root / "data"
    checkpoints_dir: Path = project_root / "checkpoints"
    checkpoint_path: Path | None = None
    stockfish_path: Path | None = None

    num_res_blocks: int = 12
    num_channels: int = 128
    se_ratio: int = 4
    policy_size: int = 1858

    min_elo: int = 2550
    shard_size: int = 100_000
    guardrail_depth: int = 8
    guardrail_cp_threshold: int = 200
    guardrail_top_k: int = 3


def get_settings() -> Settings:
    """Build Settings with optional environment variable overrides."""
    defaults = Settings()
    data_dir = Path(os.environ["HUMAN_CHESS_DATA_DIR"]) if "HUMAN_CHESS_DATA_DIR" in os.environ else defaults.data_dir
    ckpt = Path(os.environ["HUMAN_CHESS_CHECKPOINT"]) if os.environ.get("HUMAN_CHESS_CHECKPOINT") else None
    sf = Path(os.environ["HUMAN_CHESS_STOCKFISH_PATH"]) if os.environ.get("HUMAN_CHESS_STOCKFISH_PATH") else None
    return Settings(
        project_root=defaults.project_root,
        data_dir=data_dir,
        checkpoints_dir=defaults.checkpoints_dir,
        checkpoint_path=ckpt,
        stockfish_path=sf,
    )
