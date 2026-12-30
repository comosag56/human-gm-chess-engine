"""FastAPI backend serving the Human-GM Chess Studio Web UI and analysis endpoints."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Literal

import chess
import chess.pgn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from human_chess.data.openings import get_opening_book
from human_chess.engine.predictor import HumanChessEngine, wdl_to_white_score

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


class AnalyzeRequest(BaseModel):
    fen: str = chess.STARTING_FEN
    moves: list[str] | None = None
    guardrail: bool = False
    top_k: int = Field(default=3, ge=1, le=10)
    line_depth: int = Field(default=5, ge=0, le=8)
    mcts_sims: int = Field(default=0, ge=0, le=200)


class PlayRequest(BaseModel):
    fen: str = chess.STARTING_FEN
    moves: list[str] | None = None
    move_uci: str
    guardrail: bool = False
    top_k: int = Field(default=3, ge=1, le=10)
    line_depth: int = Field(default=4, ge=0, le=8)
    sample_mode: Literal["top1", "weighted"] = "top1"
    mcts_sims: int = Field(default=64, ge=0, le=200)


class ParsePgnRequest(BaseModel):
    pgn_text: str


class ReviewRequest(BaseModel):
    initial_fen: str = chess.STARTING_FEN
    moves_uci: list[str] = Field(default_factory=list, max_length=400)


def _material_diff(board: chess.Board) -> int:
    diff = 0
    for pt, val in _PIECE_VALUES.items():
        diff += val * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK)))
    return diff


def _parse_board(fen: str, moves: list[str] | None = None, allow_game_over: bool = False) -> chess.Board:
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    if moves:
        for uci in moves:
            try:
                m = chess.Move.from_uci(uci)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid move in history: {uci}") from exc
            if m not in board.legal_moves:
                raise HTTPException(status_code=400, detail=f"Illegal move in history: {uci}")
            board.push(m)

    if not allow_game_over and board.is_game_over():
        raise HTTPException(status_code=400, detail="Position is already game over.")
    return board


def _game_over_label(board: chess.Board) -> str | None:
    if not board.is_game_over():
        return None
    if board.is_checkmate():
        winner = "Black" if board.turn == chess.WHITE else "White"
        return f"Checkmate — {winner} wins"
    if board.is_stalemate():
        return "Draw by stalemate"
    if board.is_insufficient_material():
        return "Draw by insufficient material"
    if board.is_fifty_moves():
        return "Draw by 50-move rule"
    if board.is_repetition(3):
        return "Draw by threefold repetition"
    return f"Game over ({board.result()})"


def create_app(engine: HumanChessEngine) -> FastAPI:
    app = FastAPI(title="Human-GM Chess Studio")
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(_STATIC_DIR / "index.html")

    @app.get("/api/info")
    def info():
        cfg = getattr(engine.model, "config", {})
        params = sum(p.numel() for p in engine.model.parameters())
        return {
            "config": cfg,
            "params": int(params),
            "metadata": engine.metadata,
            "device": str(engine.device),
            "stockfish_available": engine.stockfish_available,
        }

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest):
        board = _parse_board(req.fen, req.moves, allow_game_over=False)
        result = engine.analyze(
            board,
            top_k=req.top_k,
            guardrail=req.guardrail,
            line_depth=req.line_depth,
            mcts_sims=req.mcts_sims,
        )
        last_move = board.peek().uci() if board.move_stack else None
        last_move_san: str | None = None
        if board.move_stack:
            prev_move = board.pop()
            last_move_san = board.san(prev_move)
            board.push(prev_move)
        opening = get_opening_book().detect(board)
        return {
            **result.to_dict(),
            "fen": board.fen(),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "white_score": round(wdl_to_white_score(result.wdl, board.turn), 4),
            "in_check": board.is_check(),
            "material_diff": _material_diff(board),
            "last_move": last_move,
            "last_move_san": last_move_san,
            "legal_moves": [m.uci() for m in board.legal_moves],
            "stockfish_available": engine.stockfish_available,
            "opening": opening.to_dict() if opening else None,
        }

    @app.post("/api/play")
    def play(req: PlayRequest):
        board = _parse_board(req.fen, req.moves, allow_game_over=False)
        try:
            user_move = chess.Move.from_uci(req.move_uci)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid move UCI: {exc}") from exc
        if user_move not in board.legal_moves:
            raise HTTPException(status_code=400, detail=f"Illegal move: {req.move_uci}")

        user_san = board.san(user_move)
        board.push(user_move)
        if board.is_game_over():
            res = board.result()
            ws = 1.0 if res == "1-0" else (0.0 if res == "0-1" else 0.5)
            return {
                "fen": board.fen(),
                "game_over": True,
                "result": res,
                "game_over_label": _game_over_label(board),
                "user_move_uci": user_move.uci(),
                "user_move_san": user_san,
                "engine_move_uci": None,
                "engine_move_san": None,
                "engine_reply": None,
                "white_score": ws,
                "in_check": board.is_check(),
                "material_diff": _material_diff(board),
                "legal_moves": [],
            }

        reply = engine.analyze(
            board,
            top_k=req.top_k,
            guardrail=req.guardrail,
            line_depth=req.line_depth,
            sample_mode=req.sample_mode,
            mcts_sims=req.mcts_sims,
        )
        reply_move = chess.Move.from_uci(reply.selected_move)
        reply_san = board.san(reply_move)
        board.push(reply_move)

        if board.is_game_over():
            res = board.result()
            ws = 1.0 if res == "1-0" else (0.0 if res == "0-1" else 0.5)
        else:
            # Estimate White score right after engine's reply using the selected candidate's line eval if available
            sel_pred = next((p for p in reply.top_moves if p.move_uci == reply.selected_move), None)
            if sel_pred and sel_pred.white_score is not None:
                ws = sel_pred.white_score
            else:
                turn_before = not board.turn
                ws = round(wdl_to_white_score(reply.wdl, turn_before), 4)

        return {
            "fen": board.fen(),
            "game_over": board.is_game_over(),
            "result": board.result() if board.is_game_over() else None,
            "game_over_label": _game_over_label(board),
            "user_move_uci": user_move.uci(),
            "user_move_san": user_san,
            "engine_move_uci": reply.selected_move,
            "engine_move_san": reply_san,
            "engine_reply": reply.to_dict(),
            "white_score": ws,
            "in_check": board.is_check(),
            "material_diff": _material_diff(board),
            "legal_moves": [m.uci() for m in board.legal_moves],
        }

    @app.post("/api/parse-pgn")
    def parse_pgn(req: ParsePgnRequest):
        text = req.pgn_text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="PGN text is empty.")

        stream = io.StringIO(text)
        games = []
        max_games = 50
        while len(games) < max_games:
            try:
                game = chess.pgn.read_game(stream)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Could not parse PGN: {exc}") from exc
            if game is None:
                break
            board = game.board()
            initial_fen = board.fen()
            moves_uci: list[str] = []
            moves_san: list[str] = []
            for move in game.mainline_moves():
                moves_san.append(board.san(move))
                moves_uci.append(move.uci())
                board.push(move)

            if not moves_uci and not game.headers:
                continue

            headers = dict(game.headers)
            detected = get_opening_book().detect(board)
            eco_val = headers.get("ECO", "") or (detected.eco if detected else "")
            open_val = headers.get("Opening", "") or (detected.name if detected and detected.eco else "")
            games.append({
                "index": len(games),
                "headers": {
                    "White": headers.get("White", "White"),
                    "Black": headers.get("Black", "Black"),
                    "WhiteElo": headers.get("WhiteElo", ""),
                    "BlackElo": headers.get("BlackElo", ""),
                    "Event": headers.get("Event", ""),
                    "Date": headers.get("Date", ""),
                    "Result": headers.get("Result", "*"),
                    "ECO": eco_val,
                    "Opening": open_val,
                },
                "initial_fen": initial_fen,
                "moves_uci": moves_uci,
                "moves_san": moves_san,
                "ply_count": len(moves_uci),
            })

        if not games:
            raise HTTPException(status_code=400, detail="No valid chess game found in PGN text.")
        return {"games": games}

    @app.post("/api/review")
    def review(req: ReviewRequest):
        try:
            initial_board = chess.Board(req.initial_fen)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid initial FEN: {exc}") from exc

        temp = initial_board.copy(stack=True)
        parsed_moves: list[chess.Move] = []
        for uci in req.moves_uci:
            try:
                m = chess.Move.from_uci(uci)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid move UCI: {uci}") from exc
            if m not in temp.legal_moves:
                raise HTTPException(status_code=400, detail=f"Illegal move in PGN review: {uci}")
            parsed_moves.append(m)
            temp.push(m)

        return engine.review_game(initial_board, parsed_moves)

    return app
