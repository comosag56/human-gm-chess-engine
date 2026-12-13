import chess
import numpy as np
from human_chess.encoding import (
    bitboards_to_planes,
    board_to_planes,
    legal_move_mask,
    move_to_policy_index,
    planes_to_bitboards,
    policy_index_to_move,
)


def test_white_and_black_perspective_roundtrip():
    for fen in [
        chess.STARTING_FEN,
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3",
    ]:
        board = chess.Board(fen)
        planes = board_to_planes(board)
        assert planes.shape == (18, 8, 8)
        bb = planes_to_bitboards(planes[:17], halfmove_clock=board.halfmove_clock)
        assert bb.shape == (18,) and bb.dtype == np.uint64
        restored = bitboards_to_planes(bb)
        assert np.allclose(planes, restored)


def test_black_perspective_roundtrip():
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    for move in board.legal_moves:
        idx = move_to_policy_index(move, board.turn)
        assert 0 <= idx < 1858
        assert policy_index_to_move(idx, board) == move


def test_special_moves_roundtrip():
    fens = [
        "3r4/4P3/8/8/8/8/8/4K2k w - - 0 1",
        "4k2K/8/8/8/8/8/4p3/3R4 b - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    ]
    for fen in fens:
        board = chess.Board(fen)
        mask = legal_move_mask(board)
        assert mask.sum() == board.legal_moves.count()
        for move in board.legal_moves:
            idx = move_to_policy_index(move, board.turn)
            assert mask[idx]
            assert policy_index_to_move(idx, board) == move
