import chess
from fastapi.testclient import TestClient

from human_chess.engine.predictor import HumanChessEngine
from human_chess.model.net import HumanChessNet
from human_chess.web.server import create_app


def _client() -> TestClient:
    net = HumanChessNet(num_blocks=1, channels=8, se_ratio=2)
    engine = HumanChessEngine(net, stockfish_path=None, device="cpu", metadata={"epoch": 10, "val_acc": 0.5477})
    return TestClient(create_app(engine))


def test_index_and_info():
    c = _client()
    assert c.get("/").status_code == 200
    r = c.get("/api/info")
    assert r.status_code == 200
    data = r.json()
    assert data["metadata"]["val_acc"] == 0.5477
    assert data["stockfish_available"] is False


def test_index_and_analyze():
    c = _client()
    assert c.get("/").status_code == 200
    r = c.post(
        "/api/analyze",
        json={"fen": chess.STARTING_FEN, "moves": ["e2e4", "e7e5"], "guardrail": False, "top_k": 3, "line_depth": 4},
    )
    assert r.status_code == 200
    data = r.json()
    assert len(data["top_moves"]) == 3
    assert "selected_move" in data
    assert data["last_move"] == "e7e5"
    assert data["last_move_san"] == "e5"
    assert len(data["top_moves"][0]["pv_san"]) == 4
    assert 0.0 <= data["white_score"] <= 1.0
    assert data["opening"] is not None
    assert "King's Pawn" in data["opening"]["name"] or data["opening"]["eco"].startswith("C")


def test_play_weighted_mode():
    c = _client()
    r = c.post(
        "/api/play",
        json={
            "fen": chess.STARTING_FEN,
            "moves": [],
            "move_uci": "e2e4",
            "sample_mode": "weighted",
            "line_depth": 3,
            "mcts_sims": 8,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["user_move_san"] == "e4"
    assert data["engine_move_uci"] is not None
    assert data["engine_move_san"] is not None
    assert data["game_over"] is False


def test_parse_pgn_and_review():
    c = _client()
    sample = """[Event "Test"]
[White "Carlsen"]
[Black "Nepo"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0"""
    p = c.post("/api/parse-pgn", json={"pgn_text": sample})
    assert p.status_code == 200
    games = p.json()["games"]
    assert len(games) == 1
    g = games[0]
    assert g["headers"]["White"] == "Carlsen"
    assert g["ply_count"] == 6

    rev = c.post("/api/review", json={"initial_fen": g["initial_fen"], "moves_uci": g["moves_uci"]})
    assert rev.status_code == 200
    rdata = rev.json()
    assert len(rdata["white_scores"]) == 7
    assert len(rdata["moves"]) == 6
    assert "white_top1_pct" in rdata["summary"]


def test_terminal_and_invalid_fen():
    c = _client()
    assert c.post("/api/analyze", json={"fen": "not-a-fen"}).status_code == 400
    mate_fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    r = c.post("/api/analyze", json={"fen": mate_fen})
    assert r.status_code == 400
    assert c.post("/api/parse-pgn", json={"pgn_text": ""}).status_code == 400
