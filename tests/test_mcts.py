import chess
import torch

from human_chess.encoding import move_to_policy_index
from human_chess.engine.mcts import run_mcts
from human_chess.engine.predictor import HumanChessEngine
from human_chess.model.net import HumanChessNet


def test_mcts_avoids_losing_policy_trap():
    # Position where White plays e2e4 (trap) vs d2d4 (winning) according to stub value fn.
    board = chess.Board()
    e4 = chess.Move.from_uci("e2e4")
    d4 = chess.Move.from_uci("d2d4")

    def fake_forward(boards):
        p_list, w_list = [], []
        for b in boards:
            probs = torch.full((1858,), 1e-6)
            if b.move_stack == []:
                probs[move_to_policy_index(e4, chess.WHITE)] = 0.65
                probs[move_to_policy_index(d4, chess.WHITE)] = 0.35
                wdl = torch.tensor([0.2, 0.6, 0.2])
            elif b.move_stack and b.move_stack[0] == e4:
                # e4 is losing for White (-0.93 for White -> inverted when Black to move)
                for m in b.legal_moves:
                    probs[move_to_policy_index(m, b.turn)] = 1.0 / max(b.legal_moves.count(), 1)
                wdl = torch.tensor([0.95, 0.03, 0.02]) if b.turn == chess.WHITE else torch.tensor([0.02, 0.03, 0.95])
            else:
                # d4 is winning for White (+0.85 for White -> inverted when Black to move)
                for m in b.legal_moves:
                    probs[move_to_policy_index(m, b.turn)] = 1.0 / max(b.legal_moves.count(), 1)
                wdl = torch.tensor([0.05, 0.05, 0.90]) if b.turn == chess.WHITE else torch.tensor([0.90, 0.05, 0.05])
            p_list.append(probs)
            w_list.append(wdl)
        return torch.stack(p_list), torch.stack(w_list)

    res = run_mcts(fake_forward, board, simulations=40, max_branching=2)
    assert res.selected_move == d4
    assert res.simulations == 40
    assert len(res.move_stats) == 2


def test_engine_analyze_with_mcts():
    net = HumanChessNet(num_blocks=1, channels=8, se_ratio=2)
    engine = HumanChessEngine(net, device="cpu")
    res = engine.analyze(chess.Board(), top_k=3, mcts_sims=12, line_depth=2)
    assert res.mcts_sims == 12
    assert len(res.top_moves) == 3
    assert all(m.visits is not None for m in res.top_moves)
    assert chess.Move.from_uci(res.selected_move) in chess.Board().legal_moves
