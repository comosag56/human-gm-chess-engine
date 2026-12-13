from pathlib import Path
import torch

from human_chess.model.net import HumanChessNet
from human_chess.model.train import load_checkpoint, save_checkpoint


def test_model_forward_shapes():
    net = HumanChessNet(num_blocks=8, channels=96, se_ratio=4, policy_size=1858)
    x = torch.randn(4, 18, 8, 8)
    policy, wdl = net(x)
    assert policy.shape == (4, 1858)
    assert wdl.shape == (4, 3)


def test_checkpoint_roundtrip(tmp_path: Path):
    net = HumanChessNet(num_blocks=2, channels=32)
    ckpt = tmp_path / "test.pt"
    save_checkpoint(net, ckpt, epoch=3, val_acc=0.45)
    loaded, meta = load_checkpoint(ckpt, device="cpu")
    assert meta["epoch"] == 3
    x = torch.randn(1, 18, 8, 8)
    p1, _ = net.eval()(x)
    p2, _ = loaded.eval()(x)
    assert torch.allclose(p1, p2, atol=1e-5)
