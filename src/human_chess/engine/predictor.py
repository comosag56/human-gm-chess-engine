"""Neural policy predictor with multi-line PV rollout, game review, and optional Stockfish guardrail."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import random

import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F

from human_chess.encoding import board_to_planes, legal_move_mask, policy_index_to_move
from human_chess.model.net import HumanChessNet


def wdl_to_white_score(wdl: tuple[float, float, float] | list[float], turn: chess.Color) -> float:
    """Convert side-to-move (loss, draw, win) probabilities into White's expected score in [0, 1]."""
    loss, draw, win = float(wdl[0]), float(wdl[1]), float(wdl[2])
    stm_score = win + 0.5 * draw
    return stm_score if turn == chess.WHITE else (1.0 - stm_score)


@dataclass(frozen=True)
class MovePrediction:
    move_uci: str
    move_san: str
    probability: float
    pv_uci: list[str] = field(default_factory=list)
    pv_san: list[str] = field(default_factory=list)
    white_score: float | None = None
    visits: int | None = None


@dataclass(frozen=True)
class EngineResult:
    selected_move: str
    selected_san: str
    top_moves: list[MovePrediction]
    wdl: tuple[float, float, float]
    guardrail_triggered: bool
    stockfish_best: str | None
    stockfish_cp: int | None
    mcts_sims: int = 0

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
        metadata: dict | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.stockfish_path = Path(stockfish_path) if stockfish_path else None
        self.guardrail_depth = guardrail_depth
        self.guardrail_cp_threshold = guardrail_cp_threshold
        self.metadata = metadata or {}

    @property
    def stockfish_available(self) -> bool:
        return self.stockfish_path is not None and self.stockfish_path.exists()

    def _evaluate_with_stockfish(
        self, board: chess.Board, moves: list[chess.Move]
    ) -> tuple[dict[str, int], str | None, int | None] | None:
        if not self.stockfish_available:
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

    def _forward_batch(
        self, boards: list[chess.Board]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run batched policy + WDL inference and return masked policy probs and WDL probs."""
        planes_np = np.stack([board_to_planes(b) for b in boards])
        masks_np = np.stack([legal_move_mask(b) for b in boards])
        planes = torch.from_numpy(planes_np).to(self.device)
        masks = torch.from_numpy(masks_np).to(self.device)

        use_amp = str(self.device).startswith("cuda")
        amp_dtype = (
            torch.bfloat16
            if (use_amp and torch.cuda.is_bf16_supported(including_emulation=False))
            else torch.float16
        )

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                policy_logits, wdl_logits = self.model(planes)
            masked_logits = policy_logits.float().masked_fill(~masks, -1e9)
            probs = F.softmax(masked_logits, dim=1)
            wdl_probs = F.softmax(wdl_logits.float(), dim=1)
        return probs, wdl_probs

    def _rollout_lines(
        self,
        board: chess.Board,
        candidate_moves: list[chess.Move],
        line_depth: int,
    ) -> tuple[list[list[str]], list[list[str]], list[float]]:
        """Greedily roll out GM continuation lines for each candidate move in parallel batches."""
        k = len(candidate_moves)
        branches = [board.copy(stack=True) for _ in range(k)]
        pv_uci: list[list[str]] = []
        pv_san: list[list[str]] = []
        for i, m in enumerate(candidate_moves):
            pv_san.append([branches[i].san(m)])
            pv_uci.append([m.uci()])
            branches[i].push(m)

        # Evaluate WDL immediately after each candidate move (depth 1).
        line_white_scores: list[float] = [0.5] * k
        if branches:
            active_idx = [i for i, b in enumerate(branches) if not b.is_game_over()]
            if active_idx:
                probs, wdl_probs = self._forward_batch([branches[i] for i in active_idx])
                wdl_cpu = wdl_probs.cpu().tolist()
                for local_i, branch_i in enumerate(active_idx):
                    line_white_scores[branch_i] = wdl_to_white_score(wdl_cpu[local_i], branches[branch_i].turn)
                # Follow step 1 continuation if requested.
                if line_depth > 1:
                    top_idx = probs.argmax(dim=1).cpu().tolist()
                    for local_i, branch_i in enumerate(active_idx):
                        next_move = policy_index_to_move(top_idx[local_i], branches[branch_i])
                        pv_san[branch_i].append(branches[branch_i].san(next_move))
                        pv_uci[branch_i].append(next_move.uci())
                        branches[branch_i].push(next_move)
            # Terminal candidate outcomes override neural WDL.
            for i, b in enumerate(branches):
                if b.is_game_over():
                    res = b.result()
                    line_white_scores[i] = 1.0 if res == "1-0" else (0.0 if res == "0-1" else 0.5)

        # Continue remaining plies up to line_depth.
        for _ in range(2, line_depth):
            active_idx = [i for i, b in enumerate(branches) if not b.is_game_over()]
            if not active_idx:
                break
            probs, _ = self._forward_batch([branches[i] for i in active_idx])
            top_idx = probs.argmax(dim=1).cpu().tolist()
            for local_i, branch_i in enumerate(active_idx):
                next_move = policy_index_to_move(top_idx[local_i], branches[branch_i])
                pv_san[branch_i].append(branches[branch_i].san(next_move))
                pv_uci[branch_i].append(next_move.uci())
                branches[branch_i].push(next_move)

        return pv_uci, pv_san, line_white_scores

    def analyze(
        self,
        board: chess.Board,
        top_k: int = 3,
        guardrail: bool = False,
        line_depth: int = 0,
        sample_mode: str = "top1",
        mcts_sims: int = 0,
    ) -> EngineResult:
        """Analyze a board and return top-K human GM moves (with optional MCTS & PV rollouts)."""
        if board.is_game_over():
            raise ValueError("Cannot analyze a game-over position.")

        probs_batch, wdl_batch = self._forward_batch([board])
        probs = probs_batch[0]
        wdl_probs = wdl_batch[0].cpu().tolist()

        k = min(top_k, board.legal_moves.count())
        visits_map: dict[str, int] = {}
        white_score_override: dict[str, float] = {}
        mcts_selected_uci: str | None = None

        if mcts_sims > 0:
            from human_chess.engine.mcts import run_mcts

            mcts_res = run_mcts(
                forward_fn=self._forward_batch,
                root_board=board,
                simulations=mcts_sims,
                root_priors_hint=(probs, wdl_probs),
            )
            mcts_selected_uci = mcts_res.selected_move.uci()
            candidate_moves = [row[0] for row in mcts_res.move_stats[:k]]
            total_visits = max(sum(row[1] for row in mcts_res.move_stats), 1)
            base_probs = [row[1] / total_visits for row in mcts_res.move_stats[:k]]
            for m_item, visits, w_q, _ in mcts_res.move_stats:
                visits_map[m_item.uci()] = visits
                white_score_override[m_item.uci()] = w_q
        else:
            top_probs, top_indices = torch.topk(probs, k=k)
            candidate_moves = [policy_index_to_move(idx, board) for idx in top_indices.cpu().tolist()]
            base_probs = top_probs.cpu().tolist()

        if line_depth > 0:
            pv_uci_list, pv_san_list, white_scores = self._rollout_lines(board, candidate_moves, line_depth)
        else:
            pv_uci_list = [[m.uci()] for m in candidate_moves]
            pv_san_list = [[board.san(m)] for m in candidate_moves]
            white_scores = [white_score_override.get(m.uci()) for m in candidate_moves]

        top_predictions: list[MovePrediction] = []
        for m, p, pv_u, pv_s, ws in zip(candidate_moves, base_probs, pv_uci_list, pv_san_list, white_scores):
            final_ws = white_score_override.get(m.uci(), ws)
            top_predictions.append(
                MovePrediction(
                    move_uci=m.uci(),
                    move_san=board.san(m),
                    probability=float(p),
                    pv_uci=pv_u,
                    pv_san=pv_s,
                    white_score=(round(float(final_ws), 4) if final_ws is not None else None),
                    visits=visits_map.get(m.uci()),
                )
            )

        if sample_mode == "weighted" and len(top_predictions) > 1:
            weights = [max(pred.probability, 1e-4) for pred in top_predictions]
            selected = random.choices(top_predictions, weights=weights, k=1)[0]
        elif mcts_selected_uci is not None:
            selected = next((p for p in top_predictions if p.move_uci == mcts_selected_uci), top_predictions[0])
        else:
            selected = top_predictions[0]

        guardrail_triggered = False
        sf_best: str | None = None
        sf_cp: int | None = None

        sf_eval = self._evaluate_with_stockfish(board, candidate_moves)
        if sf_eval is not None:
            scores, sf_best, sf_cp = sf_eval
            if guardrail and scores:
                best_candidate_cp = max(scores.values())
                selected_cp = scores.get(selected.move_uci, best_candidate_cp)
                if best_candidate_cp - selected_cp > self.guardrail_cp_threshold:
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
            mcts_sims=int(mcts_sims),
        )

    def review_game(self, initial_board: chess.Board, moves: list[chess.Move]) -> dict:
        """Batch-evaluate every ply of a game to build an eval curve and GM match report."""
        positions: list[chess.Board] = [initial_board.copy(stack=True)]
        cur = initial_board.copy(stack=True)
        for m in moves:
            cur.push(m)
            positions.append(cur.copy(stack=True))

        non_terminal_idx = [i for i, b in enumerate(positions) if not b.is_game_over()]
        wdl_curve: list[tuple[float, float, float]] = [(0.0, 1.0, 0.0)] * len(positions)
        white_scores: list[float] = [0.5] * len(positions)
        per_pos_top3: list[list[dict]] = [[] for _ in positions]
        probs_by_pos: dict[int, torch.Tensor] = {}

        # Process in chunks of 64 to keep peak memory tiny.
        chunk_size = 64
        for start in range(0, len(non_terminal_idx), chunk_size):
            batch_indices = non_terminal_idx[start : start + chunk_size]
            batch_boards = [positions[i] for i in batch_indices]
            probs, wdl_probs = self._forward_batch(batch_boards)
            probs_cpu = probs.cpu()
            wdl_cpu = wdl_probs.cpu().tolist()

            for local_i, pos_i in enumerate(batch_indices):
                b = positions[pos_i]
                w = (float(wdl_cpu[local_i][0]), float(wdl_cpu[local_i][1]), float(wdl_cpu[local_i][2]))
                wdl_curve[pos_i] = w
                white_scores[pos_i] = round(wdl_to_white_score(w, b.turn), 4)
                probs_by_pos[pos_i] = probs_cpu[local_i]

                k = min(3, b.legal_moves.count())
                tp, ti = torch.topk(probs_cpu[local_i], k=k)
                entries = []
                for p_val, idx_val in zip(tp.tolist(), ti.tolist()):
                    cand = policy_index_to_move(idx_val, b)
                    entries.append({
                        "move_uci": cand.uci(),
                        "move_san": b.san(cand),
                        "probability": round(float(p_val), 4),
                    })
                per_pos_top3[pos_i] = entries

        # Override terminal positions with exact game outcome.
        for i, b in enumerate(positions):
            if b.is_game_over():
                res = b.result()
                white_scores[i] = 1.0 if res == "1-0" else (0.0 if res == "0-1" else 0.5)

        move_reviews = []
        w_top1 = w_top3 = w_total = 0
        b_top1 = b_top3 = b_total = 0
        w_prob_sum = b_prob_sum = 0.0

        from human_chess.encoding import move_to_policy_index

        for ply_i, move in enumerate(moves):
            board_before = positions[ply_i]
            top3 = per_pos_top3[ply_i]
            top_ucis = [t["move_uci"] for t in top3]
            rank = (top_ucis.index(move.uci()) + 1) if move.uci() in top_ucis else 0
            played_prob = 0.0
            if ply_i in probs_by_pos:
                m_idx = move_to_policy_index(move, board_before.turn)
                played_prob = float(probs_by_pos[ply_i][m_idx].item())

            if board_before.turn == chess.WHITE:
                w_total += 1
                w_prob_sum += played_prob
                if rank == 1:
                    w_top1 += 1
                if 1 <= rank <= 3:
                    w_top3 += 1
            else:
                b_total += 1
                b_prob_sum += played_prob
                if rank == 1:
                    b_top1 += 1
                if 1 <= rank <= 3:
                    b_top3 += 1

            before_ws = white_scores[ply_i]
            after_ws = white_scores[ply_i + 1]
            # Delta from the mover's perspective (negative means winning chances dropped).
            stm_delta = (after_ws - before_ws) if board_before.turn == chess.WHITE else (before_ws - after_ws)

            move_reviews.append({
                "ply": ply_i + 1,
                "turn": "white" if board_before.turn == chess.WHITE else "black",
                "move_uci": move.uci(),
                "move_san": board_before.san(move),
                "rank": rank,
                "played_prob": round(played_prob, 4),
                "delta": round(stm_delta, 4),
                "white_score_after": after_ws,
                "top3": top3,
            })

        return {
            "white_scores": white_scores,
            "moves": move_reviews,
            "summary": {
                "white_top1_pct": round((w_top1 / w_total) * 100, 1) if w_total else 0.0,
                "white_top3_pct": round((w_top3 / w_total) * 100, 1) if w_total else 0.0,
                "white_avg_prob": round((w_prob_sum / w_total) * 100, 1) if w_total else 0.0,
                "black_top1_pct": round((b_top1 / b_total) * 100, 1) if b_total else 0.0,
                "black_top3_pct": round((b_top3 / b_total) * 100, 1) if b_total else 0.0,
                "black_avg_prob": round((b_prob_sum / b_total) * 100, 1) if b_total else 0.0,
            },
        }
