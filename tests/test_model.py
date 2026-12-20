from pathlib import Path
import chess
import chess.pgn
import numpy as np
import torch

from human_chess.data.dataset import ShardedChessDataset, unpack_bitboards_torch
from human_chess.data.ingest import build_shards
from human_chess.encoding import (
    bitboards_batch_to_planes,
    board_to_planes,
    planes_to_bitboards,
)
from human_chess.model.net import HumanChessNet
from human_chess.model.train import (
    load_checkpoint,
    load_checkpoint_full,
    save_checkpoint,
    train_pipeline,
)


def test_model_forward_shapes():
    net = HumanChessNet(num_blocks=12, channels=128, se_ratio=4, policy_size=1858)
    x = torch.randn(4, 20, 8, 8)
    policy, wdl = net(x)
    assert policy.shape == (4, 1858)
    assert wdl.shape == (4, 3)


def test_attention_policy_head_compact_and_valid():
    dense = HumanChessNet(num_blocks=4, channels=128, policy_head="dense")
    attn = HumanChessNet(
        num_blocks=4,
        channels=128,
        policy_head="attention",
        num_attn_layers=2,
        attn_heads=8,
    )
    x = torch.randn(2, 20, 8, 8)
    p, v = attn(x)
    assert p.shape == (2, 1858)
    assert v.shape == (2, 3)
    assert torch.isfinite(p).all() and torch.isfinite(v).all()
    # Attention policy head must be dramatically smaller than dense Linear(2048, 1858)
    dense_head_params = sum(p.numel() for p in dense.policy_fc.parameters())
    attn_head_params = sum(p.numel() for p in attn.policy_head.parameters())
    assert attn_head_params < dense_head_params // 10


def test_unpack_bitboards_torch_matches_numpy_including_bit63():
    boards = [
        chess.Board(),
        chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1"),
    ]
    # Push moves so last-move planes are also populated
    boards[0].push_uci("e2e4")
    boards[0].push_uci("e7e5")
    bbs = []
    for b in boards:
        planes = board_to_planes(b)
        bb = planes_to_bitboards(planes, halfmove_clock=b.halfmove_clock)
        # Force bit 63 (h8) set on plane 0 to verify signed int64 shift safety
        bb[0] |= np.uint64(1) << np.uint64(63)
        bbs.append(bb)

    bb_arr = np.stack(bbs)
    expected = bitboards_batch_to_planes(bb_arr)
    bb_tensor = torch.from_numpy(bb_arr.view(np.int64).copy())
    actual = unpack_bitboards_torch(bb_tensor).numpy()
    assert actual.shape == expected.shape
    assert np.allclose(actual, expected)


def test_checkpoint_roundtrip(tmp_path: Path):
    net = HumanChessNet(num_blocks=2, channels=32)
    ckpt = tmp_path / "test.pt"
    save_checkpoint(net, ckpt, epoch=3, val_acc=0.45, val_loss=2.1)
    loaded, meta = load_checkpoint(ckpt, device="cpu")
    assert meta["epoch"] == 3
    assert meta["val_loss"] == 2.1
    x = torch.randn(1, 20, 8, 8)
    p1, _ = net.eval()(x)
    p2, _ = loaded.eval()(x)
    assert torch.allclose(p1, p2, atol=1e-5)


def test_resume_restores_optimizer_state(tmp_path: Path):
    pgn = tmp_path / "mini.pgn"
    blocks = []
    for _ in range(12):
        g = chess.pgn.Game()
        g.headers["WhiteElo"] = "2600"
        g.headers["BlackElo"] = "2600"
        g.headers["Result"] = "1-0"
        node = g.add_variation(chess.Move.from_uci("e2e4"))
        node.add_variation(chess.Move.from_uci("e7e5"))
        blocks.append(str(g))
    pgn.write_text("\n\n".join(blocks), encoding="utf-8")

    shards = tmp_path / "shards"
    build_shards([pgn], shards, min_elo=2550, shard_size=100, seed=42)
    out = tmp_path / "ckpts"

    model_cfg = {
        "num_blocks": 2,
        "channels": 32,
        "policy_head": "attention",
        "num_attn_layers": 1,
        "attn_heads": 4,
    }
    train_pipeline(
        shards,
        out,
        epochs=1,
        batch_size=8,
        device="cpu",
        model_config=model_cfg,
        ema_decay=0.9,
        value_loss_weight=0.15,
    )
    ep1 = load_checkpoint_full(out / "epoch_001.pt", device="cpu")
    assert ep1["optimizer_state"] is not None
    assert ep1["scheduler_state"] is not None
    assert ep1["ema_state"] is not None

    train_pipeline(
        shards,
        out,
        epochs=1,
        batch_size=8,
        device="cpu",
        resume_from=out / "epoch_001.pt",
        ema_decay=0.9,
        value_loss_weight=0.15,
    )
    ep2 = load_checkpoint_full(out / "epoch_002.pt", device="cpu")
    assert ep2["epoch"] == 2
    assert (out / "best_acc.pt").exists()
    assert (out / "best_loss.pt").exists()
    # Optimizer step count must continue accumulating rather than resetting to 1
    first_state = next(iter(ep2["optimizer_state"]["state"].values()))
    ep1_first = next(iter(ep1["optimizer_state"]["state"].values()))
    assert first_state["step"] > ep1_first["step"]


def test_raw_bitboards_dataset_yields_int64(tmp_path: Path):
    pgn = tmp_path / "raw.pgn"
    g = chess.pgn.Game()
    g.headers["WhiteElo"] = "2600"
    g.headers["BlackElo"] = "2600"
    g.headers["Result"] = "1-0"
    g.add_variation(chess.Move.from_uci("e2e4")).add_variation(chess.Move.from_uci("e7e5"))
    pgn.write_text(str(g), encoding="utf-8")

    shards = tmp_path / "shards"
    build_shards([pgn], shards, min_elo=2550, shard_size=100, seed=42)
    ds = ShardedChessDataset(shards / "train", shuffle=False, batch_size=4, raw_bitboards=True)
    bb, moves, outcomes = next(iter(ds))
    assert bb.dtype == torch.int64
    assert bb.shape == (2, 20)
    assert moves.dtype == torch.int64
    assert outcomes.dtype == torch.int64
