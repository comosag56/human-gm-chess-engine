import chess
from fastapi.testclient import TestClient

from human_chess.engine.predictor import HumanChessEngine
from human_chess.model.net import HumanChessNet
from human_chess.web.server import create_app


def _client() -> TestClient:
    net = HumanChessNet(num_blocks=1, channels=8, se_ratio=2)
    engine = HumanChessEngine(net, stockfish_path=None, device="cpu")
    return TestClient(create_app(engine))


def test_index_and_analyze():
    c = _client()
    assert c.get("/").status_code == 200
    r = c.post("/api/analyze", json={"fen": chess.STARTING_FEN, "guardrail": False, "top_k": 3})
    assert r.status_code == 200
    data = r.json()
    assert len(data["top_moves"]) == 3
    assert "selected_move" in data


def test_terminal_and_invalid_fen():
    c = _client()
    assert c.post("/api/analyze", json={"fen": "not-a-fen"}).status_code == 400
    mate_fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    r = c.post("/api/analyze", json={"fen": mate_fen})
    assert r.status_code == 400
