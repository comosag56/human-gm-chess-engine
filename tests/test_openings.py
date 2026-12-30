import chess

from human_chess.data.openings import get_opening_book


def test_opening_book_loads_and_detects_najdorf():
    book = get_opening_book()
    assert len(book) > 3000

    board = chess.Board()
    for san in ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6"]:
        board.push_san(san)
    info = book.detect(board)
    assert info is not None
    assert info.eco == "B90"
    assert info.family == "Sicilian Defense"
    assert info.variation == "Najdorf Variation"
    assert info.is_transposition is False
    assert len(info.continuations) > 0


def test_opening_book_detects_transposition():
    book = get_opening_book()
    # Nimzo-Indian reached via English/Reti move order (1. c4 Nf6 2. Nc3 e6 3. d4 Bb4)
    board = chess.Board()
    for san in ["c4", "Nf6", "Nc3", "e6", "d4", "Bb4"]:
        board.push_san(san)
    info = book.detect(board)
    assert info is not None
    assert "Nimzo-Indian" in info.name
    assert info.eco.startswith("E")
