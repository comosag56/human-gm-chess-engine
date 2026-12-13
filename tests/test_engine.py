import chess
import torch

from human_chess.encoding import move_to_policy_index
from human_chess.engine.predictor import HumanChessEngine
from human_chess.model.net import HumanChessNet


class _StubNet(HumanChessNet):
    def __init__(self, preferred_moves: list[tuple[chess.Move, float]]):
        super().__init__(num_blocks=1, channels=8, se_ratio=2)
        self.preferred = preferred_moves

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        policy = torch.full((b, 1858), -10.0, device=x.device)
        for move, logit in self.preferred:
            idx = move_to_policy_index(move, chess.WHITE)
            policy[:, idx] = logit
        wdl = torch.zeros((b, 3), device=x.device)
        return policy, wdl


def test_guardrail_off_picks_top_policy_move():
    m1 = chess.Move.from_uci("e2e4")
    m2 = chess.Move.from_uci("d2d4")
    engine = HumanChessEngine(_StubNet([(m1, 5.0), (m2, 3.0)]), stockfish_path=None, device="cpu")
    res = engine.analyze(chess.Board(), top_k=3, guardrail=False)
    assert res.selected_move == "e2e4"
    assert res.guardrail_triggered is False


def test_guardrail_on_vetoes_blunder(monkeypatch):
    m1 = chess.Move.from_uci("e2e4")
    m2 = chess.Move.from_uci("d2d4")
    m3 = chess.Move.from_uci("c2c4")
    engine = HumanChessEngine(_StubNet([(m1, 5.0), (m2, 3.0), (m3, 1.0)]), stockfish_path=None, device="cpu")

    def fake_eval(board, moves):
        scores = {"e2e4": -350, "d2d4": -20, "c2c4": -50}
        return ({m.uci(): scores[m.uci()] for m in moves}, "d2d4", -20)

    monkeypatch.setattr(engine, "_evaluate_with_stockfish", fake_eval)
    res = engine.analyze(chess.Board(), top_k=3, guardrail=True)
    assert res.guardrail_triggered is True
    assert res.selected_move == "d2d4"


def test_guardrail_preserves_sound_human_move(monkeypatch):
    m1 = chess.Move.from_uci("e2e4")
    m2 = chess.Move.from_uci("d2d4")
    engine = HumanChessEngine(_StubNet([(m1, 5.0), (m2, 3.0)]), stockfish_path=None, device="cpu")

    def fake_eval(board, moves):
        scores = {"e2e4": -40, "d2d4": 0}
        return ({m.uci(): scores.get(m.uci(), -100) for m in moves}, "d2d4", 0)

    monkeypatch.setattr(engine, "_evaluate_with_stockfish", fake_eval)
    res = engine.analyze(chess.Board(), top_k=3, guardrail=True)
    assert res.guardrail_triggered is False
    assert res.selected_move == "e2e4"
