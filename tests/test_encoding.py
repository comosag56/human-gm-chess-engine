import chess
import numpy as np
from human_chess.encoding import (
    bitboards_batch_to_planes,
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
        assert planes.shape == (20, 8, 8)
        assert np.all(planes[18:] == 0.0)
        bb = planes_to_bitboards(planes, halfmove_clock=board.halfmove_clock)
        assert bb.shape == (20,) and bb.dtype == np.uint64
        restored = bitboards_to_planes(bb)
        assert np.allclose(planes, restored)


def test_last_move_planes_white_and_black():
    board = chess.Board()
    e2e4 = chess.Move.from_uci("e2e4")
    board.push(e2e4)  # Now Black to move; last move was e2->e4
    planes_b = board_to_planes(board)
    # In Black's flipped perspective, rank 1 (e2) -> row 6, file 4; rank 3 (e4) -> row 4, file 4
    assert planes_b[18, 6, 4] == 1.0 and planes_b[18].sum() == 1.0
    assert planes_b[19, 4, 4] == 1.0 and planes_b[19].sum() == 1.0

    e7e5 = chess.Move.from_uci("e7e5")
    board.push(e7e5)  # Now White to move; last move was e7->e5
    planes_w = board_to_planes(board)
    assert planes_w[18, 6, 4] == 1.0 and planes_w[18].sum() == 1.0
    assert planes_w[19, 4, 4] == 1.0 and planes_w[19].sum() == 1.0

    bb = planes_to_bitboards(planes_w, halfmove_clock=board.halfmove_clock)
    assert np.allclose(planes_w, bitboards_to_planes(bb))
    batch_planes = bitboards_batch_to_planes(np.stack([bb, bb]))
    assert batch_planes.shape == (2, 20, 8, 8)
    assert np.allclose(batch_planes[0], planes_w)
    assert np.allclose(batch_planes[1], planes_w)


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
