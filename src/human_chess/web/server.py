"""FastAPI backend serving the interactive chess UI and engine endpoints."""

from __future__ import annotations

from pathlib import Path

import chess
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from human_chess.engine.predictor import HumanChessEngine

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class AnalyzeRequest(BaseModel):
    fen: str = chess.STARTING_FEN
    guardrail: bool = False
    top_k: int = Field(default=3, ge=1, le=10)


class PlayRequest(BaseModel):
    fen: str = chess.STARTING_FEN
    move_uci: str
    guardrail: bool = False
    top_k: int = Field(default=3, ge=1, le=10)


def _parse_board(fen: str) -> chess.Board:
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc
    if board.is_game_over():
        raise HTTPException(status_code=400, detail="Position is already game over.")
    return board


def create_app(engine: HumanChessEngine) -> FastAPI:
    app = FastAPI(title="Human-GM Chess Engine")
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(_STATIC_DIR / "index.html")

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest):
        board = _parse_board(req.fen)
        result = engine.analyze(board, top_k=req.top_k, guardrail=req.guardrail)
        return {
            **result.to_dict(),
            "fen": board.fen(),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "legal_moves": [m.uci() for m in board.legal_moves],
        }

    @app.post("/api/play")
    def play(req: PlayRequest):
        board = _parse_board(req.fen)
        try:
            user_move = chess.Move.from_uci(req.move_uci)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid move UCI: {exc}") from exc
        if user_move not in board.legal_moves:
            raise HTTPException(status_code=400, detail=f"Illegal move: {req.move_uci}")

        board.push(user_move)
        if board.is_game_over():
            return {
                "fen": board.fen(),
                "game_over": True,
                "result": board.result(),
                "engine_reply": None,
            }

        reply = engine.analyze(board, top_k=req.top_k, guardrail=req.guardrail)
        board.push(chess.Move.from_uci(reply.selected_move))
        return {
            "fen": board.fen(),
            "game_over": board.is_game_over(),
            "result": board.result() if board.is_game_over() else None,
            "engine_reply": reply.to_dict(),
            "legal_moves": [m.uci() for m in board.legal_moves],
        }

    return app
