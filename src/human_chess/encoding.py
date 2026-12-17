"""Board and 1,858-move policy encoding in side-to-move perspective."""

from __future__ import annotations

import chess
import numpy as np

from human_chess.config import Settings

POLICY_SIZE = Settings.policy_size  # 1858

_PIECE_TYPES = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)
_UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


def _build_policy_table() -> tuple[
    list[tuple[int, int, int | None]],
    dict[tuple[int, int, int | None], int],
]:
    moves: list[tuple[int, int, int | None]] = []

    # 1. All queen-like and knight moves (1792 total)
    for from_sq in range(64):
        r1, c1 = divmod(from_sq, 8)
        for to_sq in range(64):
            if from_sq == to_sq:
                continue
            r2, c2 = divmod(to_sq, 8)
            dr, dc = r2 - r1, c2 - c1
            is_queen_move = dr == 0 or dc == 0 or abs(dr) == abs(dc)
            is_knight_move = (abs(dr), abs(dc)) in ((1, 2), (2, 1))
            if is_queen_move or is_knight_move:
                moves.append((from_sq, to_sq, None))

    # 2. Underpromotions from 7th rank (row 6) to 8th rank (row 7) (66 total)
    for c1 in range(8):
        from_sq = 6 * 8 + c1
        for dc in (-1, 0, 1):
            c2 = c1 + dc
            if 0 <= c2 < 8:
                to_sq = 7 * 8 + c2
                for promo in _UNDERPROMOTIONS:
                    moves.append((from_sq, to_sq, promo))

    assert len(moves) == POLICY_SIZE, f"Expected {POLICY_SIZE}, got {len(moves)}"
    idx_map = {m: i for i, m in enumerate(moves)}
    return moves, idx_map


_POLICY_MOVES, _MOVE_TO_IDX = _build_policy_table()
_BIT_MASKS = (np.uint64(1) << np.arange(64, dtype=np.uint64)).reshape(8, 8)


def _orient_square(sq: int, turn: chess.Color) -> int:
    return sq if turn == chess.WHITE else (sq ^ 56)


def board_to_planes(board: chess.Board, last_move: chess.Move | None = None) -> np.ndarray:
    """Encode a chess.Board into a (20, 8, 8) float32 tensor from side-to-move perspective."""
    planes = np.zeros((20, 8, 8), dtype=np.float32)
    us = board.turn
    them = not us

    for i, pt in enumerate(_PIECE_TYPES):
        for sq in board.pieces(pt, us):
            osq = _orient_square(sq, us)
            r, c = divmod(osq, 8)
            planes[i, r, c] = 1.0
        for sq in board.pieces(pt, them):
            osq = _orient_square(sq, us)
            r, c = divmod(osq, 8)
            planes[6 + i, r, c] = 1.0

    if board.has_kingside_castling_rights(us):
        planes[12].fill(1.0)
    if board.has_queenside_castling_rights(us):
        planes[13].fill(1.0)
    if board.has_kingside_castling_rights(them):
        planes[14].fill(1.0)
    if board.has_queenside_castling_rights(them):
        planes[15].fill(1.0)

    if board.ep_square is not None:
        osq = _orient_square(board.ep_square, us)
        r, c = divmod(osq, 8)
        planes[16, r, c] = 1.0

    planes[17].fill(min(board.halfmove_clock, 100) / 100.0)

    prev = last_move if last_move is not None else (board.peek() if board.move_stack else None)
    if prev is not None:
        from_osq = _orient_square(prev.from_square, us)
        to_osq = _orient_square(prev.to_square, us)
        fr, fc = divmod(from_osq, 8)
        tr, tc = divmod(to_osq, 8)
        planes[18, fr, fc] = 1.0
        planes[19, tr, tc] = 1.0

    return planes


def planes_to_bitboards(planes: np.ndarray, halfmove_clock: int = 0) -> np.ndarray:
    """Pack 19 binary (8, 8) planes + halfmove_clock into a (20,) uint64 array."""
    bb = np.zeros(20, dtype=np.uint64)
    binary = (planes > 0.5).astype(np.uint64)
    for i in range(17):
        bb[i] = np.bitwise_or.reduce((binary[i] * _BIT_MASKS).ravel())
    bb[17] = np.uint64(min(max(int(halfmove_clock), 0), 100))
    for i in (18, 19):
        bb[i] = np.bitwise_or.reduce((binary[i] * _BIT_MASKS).ravel())
    return bb


def bitboards_to_planes(bitboards: np.ndarray) -> np.ndarray:
    """Unpack a (20,) uint64 array back into a (20, 8, 8) float32 tensor."""
    planes = np.zeros((20, 8, 8), dtype=np.float32)
    for i in range(17):
        val = np.uint64(bitboards[i])
        planes[i] = ((val & _BIT_MASKS) != 0).astype(np.float32)
    planes[17].fill(float(bitboards[17]) / 100.0)
    for i in (18, 19):
        val = np.uint64(bitboards[i])
        planes[i] = ((val & _BIT_MASKS) != 0).astype(np.float32)
    return planes


def bitboards_batch_to_planes(bitboards: np.ndarray) -> np.ndarray:
    """Vectorized unpack of (N, 20) uint64 bitboards into (N, 20, 8, 8) float32."""
    n = bitboards.shape[0]
    planes = np.zeros((n, 20, 8, 8), dtype=np.float32)
    masks = _BIT_MASKS[None, :, :]
    for i in (*range(17), 18, 19):
        planes[:, i] = (bitboards[:, i, None, None] & masks) != 0
    planes[:, 17] = (bitboards[:, 17].astype(np.float32) / 100.0)[:, None, None]
    return planes


def move_to_policy_index(move: chess.Move, turn: chess.Color) -> int:
    """Map a chess.Move to its 0..1857 policy index in side-to-move perspective."""
    from_sq = _orient_square(move.from_square, turn)
    to_sq = _orient_square(move.to_square, turn)
    promo = None if move.promotion in (None, chess.QUEEN) else move.promotion
    return _MOVE_TO_IDX[(from_sq, to_sq, promo)]


def policy_index_to_move(idx: int, board: chess.Board) -> chess.Move:
    """Map a 0..1857 policy index back to a chess.Move for the given board."""
    from_sq_rel, to_sq_rel, promo = _POLICY_MOVES[idx]
    from_sq = _orient_square(from_sq_rel, board.turn)
    to_sq = _orient_square(to_sq_rel, board.turn)
    if promo is None:
        piece = board.piece_at(from_sq)
        if piece is not None and piece.piece_type == chess.PAWN and chess.square_rank(to_sq) in (0, 7):
            promo = chess.QUEEN
    return chess.Move(from_sq, to_sq, promotion=promo)


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """Return a boolean (1858,) mask where True indicates a legal move."""
    mask = np.zeros(POLICY_SIZE, dtype=bool)
    turn = board.turn
    for move in board.legal_moves:
        mask[move_to_policy_index(move, turn)] = True
    return mask
