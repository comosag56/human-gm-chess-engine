from pathlib import Path
import chess.pgn
import torch

from human_chess.data.ingest import build_shards
from human_chess.model.net import HumanChessNet
from human_chess.model.train import load_checkpoint, save_checkpoint, train_pipeline


def test_model_forward_shapes():
    net = HumanChessNet(num_blocks=12, channels=128, se_ratio=4, policy_size=1858)
    x = torch.randn(4, 20, 8, 8)
    policy, wdl = net(x)
    assert policy.shape == (4, 1858)
    assert wdl.shape == (4, 3)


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


def test_dual_checkpoints_created(tmp_path: Path):
    pgn = tmp_path / "mini.pgn"
    blocks = []
    for i in range(10):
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
    train_pipeline(shards, out, epochs=2, batch_size=8, device="cpu")
    assert (out / "best_acc.pt").exists()
    assert (out / "best_loss.pt").exists()
