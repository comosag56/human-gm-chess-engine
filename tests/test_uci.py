import chess

from human_chess.engine.predictor import HumanChessEngine
from human_chess.model.net import HumanChessNet
from human_chess.uci import UCISession


def test_uci_protocol_flow():
    engine = HumanChessEngine(HumanChessNet(num_blocks=1, channels=8, se_ratio=2), device="cpu")
    session = UCISession(engine)

    out_uci = session.handle_line("uci")
    assert any("uciok" in line for line in out_uci)
    assert session.handle_line("isready") == ["readyok"]

    session.handle_line("setoption name Guardrail value false")
    session.handle_line("position startpos moves e2e4 e7e5")
    out_go = session.handle_line("go depth 1")
    assert len(out_go) == 1 and out_go[0].startswith("bestmove ")
    best_uci = out_go[0].split()[1]
    assert chess.Move.from_uci(best_uci) in session.board.legal_moves
