"""Stockfish-free PUCT Monte Carlo Tree Search guided by HumanChessEngine."""

from __future__ import annotations

from dataclasses import dataclass
import math

import chess
import numpy as np
import torch

from human_chess.encoding import move_to_policy_index, policy_index_to_move
from human_chess.engine.predictor import wdl_to_white_score


def _wdl_to_stm_value(wdl: tuple[float, float, float] | list[float]) -> float:
    """Convert side-to-move (loss, draw, win) into scalar value in [-1, 1]."""
    loss, _, win = float(wdl[0]), float(wdl[1]), float(wdl[2])
    return win - loss


@dataclass
class MCTSNode:
    board: chess.Board
    prior: float = 1.0
    parent: MCTSNode | None = None
    move_from_parent: chess.Move | None = None
    visits: int = 0
    value_sum: float = 0.0  # Stored from this node's side-to-move perspective
    children: dict[chess.Move, MCTSNode] | None = None

    @property
    def is_expanded(self) -> bool:
        return self.children is not None

    @property
    def q_stm(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    def q_for_parent(self) -> float:
        # Parent wants the negative of child's side-to-move value.
        return -self.q_stm


@dataclass(frozen=True)
class MCTSResult:
    selected_move: chess.Move
    move_stats: list[tuple[chess.Move, int, float, float]]  # (move, visits, white_score, prior)
    root_white_score: float
    simulations: int


def run_mcts(
    forward_fn,
    root_board: chess.Board,
    simulations: int = 64,
    c_puct: float = 1.5,
    max_branching: int = 8,
    root_priors_hint: tuple[torch.Tensor, list[float]] | None = None,
) -> MCTSResult:
    """Run PUCT MCTS using the neural policy + value head (no Stockfish required).

    Args:
        forward_fn: Callable taking list[chess.Board] -> (masked_policy_probs, wdl_probs).
        root_board: Starting position (non-terminal).
        simulations: Number of PUCT iterations.
        c_puct: Exploration constant.
        max_branching: Expand only top-K human GM moves per node for speed and human feel.
        root_priors_hint: Optional precomputed (probs_1d, wdl_list) for root_board.
    """
    if root_board.is_game_over():
        raise ValueError("Cannot run MCTS on a game-over position.")

    eval_cache: dict[str, tuple[np.ndarray, tuple[float, float, float]]] = {}

    def evaluate_board(board: chess.Board) -> tuple[np.ndarray, tuple[float, float, float]]:
        # Use board FEN + last move key so 20-plane encodings stay exact on cache hits.
        last_uci = board.peek().uci() if board.move_stack else ""
        key = f"{board.fen()}|{last_uci}"
        cached = eval_cache.get(key)
        if cached is not None:
            return cached
        probs_b, wdl_b = forward_fn([board])
        probs_np = probs_b[0].cpu().numpy()
        w = wdl_b[0].cpu().tolist()
        wdl = (float(w[0]), float(w[1]), float(w[2]))
        eval_cache[key] = (probs_np, wdl)
        return probs_np, wdl

    def expand_node(node: MCTSNode, probs_np: np.ndarray) -> None:
        legal_moves = list(node.board.legal_moves)
        if not legal_moves:
            node.children = {}
            return
        turn = node.board.turn
        scored = [
            (float(probs_np[move_to_policy_index(m, turn)]), m)
            for m in legal_moves
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = scored[:max_branching]
        total_p = sum(p for p, _ in top)
        children: dict[chess.Move, MCTSNode] = {}
        for p, m in top:
            norm_p = (p / total_p) if total_p > 0 else (1.0 / len(top))
            child_board = node.board.copy(stack=True)
            child_board.push(m)
            children[m] = MCTSNode(
                board=child_board,
                prior=norm_p,
                parent=node,
                move_from_parent=m,
            )
        node.children = children

    def select_child(node: MCTSNode) -> MCTSNode:
        sqrt_n = math.sqrt(max(node.visits, 1))
        best_score = -1e18
        best_child = None
        parent_q = node.q_stm
        for child in node.children.values():  # type: ignore[union-attr]
            # Unvisited children inherit slightly pessimistic FPU relative to parent Q.
            q = child.q_for_parent() if child.visits > 0 else (parent_q - 0.1)
            u = c_puct * child.prior * (sqrt_n / (1.0 + child.visits))
            score = q + u
            if score > best_score:
                best_score = score
                best_child = child
        assert best_child is not None
        return best_child

    def backpropagate(node: MCTSNode | None, leaf_value_stm: float) -> None:
        val = leaf_value_stm
        cur = node
        while cur is not None:
            cur.visits += 1
            cur.value_sum += val
            val = -val
            cur = cur.parent

    root = MCTSNode(board=root_board.copy(stack=True))
    if root_priors_hint is not None:
        root_probs_np = root_priors_hint[0].detach().cpu().numpy()
        r_wdl = (float(root_priors_hint[1][0]), float(root_priors_hint[1][1]), float(root_priors_hint[1][2]))
        last_uci = root.board.peek().uci() if root.board.move_stack else ""
        eval_cache[f"{root.board.fen()}|{last_uci}"] = (root_probs_np, r_wdl)
    else:
        root_probs_np, r_wdl = evaluate_board(root.board)

    expand_node(root, root_probs_np)
    backpropagate(root, _wdl_to_stm_value(r_wdl))

    total_sims = max(int(simulations), 1)
    for _ in range(total_sims):
        node = root
        while node.is_expanded and node.children:
            node = select_child(node)

        if node.board.is_game_over():
            res = node.board.result()
            if res == "1/2-1/2":
                v_stm = 0.0
            else:
                winner = chess.WHITE if res == "1-0" else chess.BLACK
                v_stm = 1.0 if node.board.turn == winner else -1.0
        else:
            probs_np, wdl = evaluate_board(node.board)
            expand_node(node, probs_np)
            v_stm = _wdl_to_stm_value(wdl)

        backpropagate(node, v_stm)

    stats: list[tuple[chess.Move, int, float, float]] = []
    for move, child in (root.children or {}).items():
        # child.q_stm is from child's turn perspective; convert to White's [0, 1] score.
        white_q = ((child.q_stm + 1.0) * 0.5) if child.board.turn == chess.WHITE else ((1.0 - child.q_stm) * 0.5)
        stats.append((move, child.visits, float(white_q), float(child.prior)))

    # Pick primarily by visit count (robust against single-node noise), tie-break by parent Q and prior.
    stats.sort(key=lambda row: (row[1], row[2] if root_board.turn == chess.WHITE else (1.0 - row[2]), row[3]), reverse=True)
    selected_move = stats[0][0]
    root_ws = ((root.q_stm + 1.0) * 0.5) if root_board.turn == chess.WHITE else ((1.0 - root.q_stm) * 0.5)
    return MCTSResult(
        selected_move=selected_move,
        move_stats=stats,
        root_white_score=float(root_ws),
        simulations=total_sims,
    )
