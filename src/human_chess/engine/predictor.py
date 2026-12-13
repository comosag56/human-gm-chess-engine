"""Neural policy predictor with optional shallow Stockfish blunder guardrail."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import chess.engine
import torch
import torch.nn.functional as F

from human_chess.encoding import board_to_planes, legal_move_mask, policy_index_to_move
from human_chess.model.net import HumanChessNet


@dataclass(frozen=True)
class MovePrediction:
    move_uci: str
    move_san: str
    probability: float


@dataclass(frozen=True)
class EngineResult:
    selected_move: str
    selected_san: str
    top_moves: list[MovePrediction]
    wdl: tuple[float, float, float]
    guardrail_triggered: bool
    stockfish_best: str | None
    stockfish_cp: int | None

    def to_dict(self) -> dict:
        return asdict(self)


class HumanChessEngine:
    """Predicts human-GM moves and optionally guards against >2.0 pawn blunders."""

    def __init__(
        self,
        model: HumanChessNet,
        stockfish_path: Path | None = None,
        device: str | None = None,
        guardrail_depth: int = 8,
        guardrail_cp_threshold: int = 200,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.stockfish_path = Path(stockfish_path) if stockfish_path else None
        self.guardrail_depth = guardrail_depth
        self.guardrail_cp_threshold = guardrail_cp_threshold

    def _evaluate_with_stockfish(
        self, board: chess.Board, moves: list[chess.Move]
    ) -> tuple[dict[str, int], str | None, int | None] | None:
        if self.stockfish_path is None or not self.stockfish_path.exists():
            return None

        scores: dict[str, int] = {}
        turn = board.turn
        with chess.engine.SimpleEngine.popen_uci(str(self.stockfish_path)) as sf:
            overall = sf.analyse(board, chess.engine.Limit(depth=self.guardrail_depth))
            pv = overall.get("pv", [])
            sf_best = pv[0].uci() if pv else None
            sf_score = overall["score"].pov(turn).score(mate_score=100_000)

            for move in moves:
                info = sf.analyse(
                    board,
                    chess.engine.Limit(depth=self.guardrail_depth),
                    root_moves=[move],
                )
                cp = info["score"].pov(turn).score(mate_score=100_000)
                scores[move.uci()] = int(cp) if cp is not None else 0

        return scores, sf_best, int(sf_score) if sf_score is not None else None

    def analyze(self, board: chess.Board, top_k: int = 3, guardrail: bool = False) -> EngineResult:
        """Analyze a board and return top-K human GM moves and the selected move."""
        if board.is_game_over():
            raise ValueError("Cannot analyze a game-over position.")

        planes = torch.from_numpy(board_to_planes(board)).unsqueeze(0).to(self.device)
        mask = torch.from_numpy(legal_move_mask(board)).to(self.device)

        with torch.no_grad():
            policy_logits, wdl_logits = self.model(planes)
            masked_logits = policy_logits[0].masked_fill(~mask, -1e9)
            probs = F.softmax(masked_logits, dim=0)
            wdl_probs = F.softmax(wdl_logits[0], dim=0).cpu().tolist()

        k = min(top_k, int(mask.sum().item()))
        top_probs, top_indices = torch.topk(probs, k=k)

        candidate_moves: list[chess.Move] = []
        top_predictions: list[MovePrediction] = []
        for prob, idx in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist()):
            move = policy_index_to_move(idx, board)
            candidate_moves.append(move)
            top_predictions.append(
                MovePrediction(
                    move_uci=move.uci(),
                    move_san=board.san(move),
                    probability=float(prob),
                )
            )

        selected = top_predictions[0]
        guardrail_triggered = False
        sf_best: str | None = None
        sf_cp: int | None = None

        sf_eval = self._evaluate_with_stockfish(board, candidate_moves)
        if sf_eval is not None:
            scores, sf_best, sf_cp = sf_eval
            if guardrail and scores:
                best_candidate_cp = max(scores.values())
                top1_cp = scores.get(selected.move_uci, best_candidate_cp)
                if best_candidate_cp - top1_cp > self.guardrail_cp_threshold:
                    for pred in top_predictions:
                        if best_candidate_cp - scores.get(pred.move_uci, best_candidate_cp) <= self.guardrail_cp_threshold:
                            selected = pred
                            guardrail_triggered = True
                            break

        return EngineResult(
            selected_move=selected.move_uci,
            selected_san=selected.move_san,
            top_moves=top_predictions,
            wdl=(float(wdl_probs[0]), float(wdl_probs[1]), float(wdl_probs[2])),
            guardrail_triggered=guardrail_triggered,
            stockfish_best=sf_best,
            stockfish_cp=sf_cp,
        )
