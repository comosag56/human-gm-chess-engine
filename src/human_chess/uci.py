"""Standard UCI protocol interface for HumanChessEngine."""

from __future__ import annotations

from pathlib import Path
import sys

import chess

from human_chess.engine.predictor import HumanChessEngine


class UCISession:
    """Handles UCI protocol commands against a HumanChessEngine instance."""

    def __init__(self, engine: HumanChessEngine) -> None:
        self.engine = engine
        self.board = chess.Board()
        self.guardrail = False

    def handle_line(self, line: str) -> list[str]:
        tokens = line.strip().split()
        if not tokens:
            return []

        cmd = tokens[0]
        if cmd == "uci":
            return [
                "id name HumanGMChess",
                "id author Daksh",
                "option name Guardrail type check default false",
                "option name StockfishPath type string default",
                "uciok",
            ]
        if cmd == "isready":
            return ["readyok"]
        if cmd == "ucinewgame":
            self.board = chess.Board()
            return []
        if cmd == "setoption":
            self._handle_setoption(tokens[1:])
            return []
        if cmd == "position":
            self._handle_position(tokens[1:])
            return []
        if cmd == "go":
            result = self.engine.analyze(self.board, top_k=3, guardrail=self.guardrail)
            return [f"bestmove {result.selected_move}"]
        if cmd == "stop":
            return []
        return []

    def _handle_setoption(self, args: list[str]) -> None:
        if "name" not in args or "value" not in args:
            return
        name_idx = args.index("name") + 1
        val_idx = args.index("value")
        name = " ".join(args[name_idx:val_idx]).lower()
        value = " ".join(args[val_idx + 1 :])
        if name == "guardrail":
            self.guardrail = value.lower() in ("true", "1", "yes")
        elif name == "stockfishpath":
            self.engine.stockfish_path = Path(value) if value else None

    def _handle_position(self, args: list[str]) -> None:
        if not args:
            return
        if args[0] == "startpos":
            self.board = chess.Board()
            idx = 1
        elif args[0] == "fen":
            if "moves" in args:
                m_idx = args.index("moves")
                fen = " ".join(args[1:m_idx])
                idx = m_idx
            else:
                fen = " ".join(args[1:])
                idx = len(args)
            self.board = chess.Board(fen)
        else:
            return

        if idx < len(args) and args[idx] == "moves":
            for uci in args[idx + 1 :]:
                self.board.push_uci(uci)


def run_uci_loop(engine: HumanChessEngine) -> None:
    """Run blocking stdio UCI loop."""
    session = UCISession(engine)
    for raw in sys.stdin:
        line = raw.strip()
        if line == "quit":
            break
        for out in session.handle_line(line):
            print(out, flush=True)
