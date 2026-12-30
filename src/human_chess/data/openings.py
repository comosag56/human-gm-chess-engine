"""Offline ECO opening name & variation detector backed by Lichess opening TSVs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import io
from pathlib import Path

import chess
import chess.pgn

_OPENINGS_DIR = Path(__file__).resolve().parent / "openings_data"


@dataclass(frozen=True)
class OpeningContinuation:
    move_uci: str
    move_san: str
    eco: str
    name: str
    short_name: str


@dataclass(frozen=True)
class OpeningInfo:
    eco: str
    name: str
    family: str
    variation: str | None
    sub_variation: str | None
    matched_ply: int
    sequence_san: list[str]
    is_transposition: bool
    exact_match: bool
    continuations: list[OpeningContinuation]

    def to_dict(self) -> dict:
        return asdict(self)


def _split_opening_name(name: str) -> tuple[str, str | None, str | None]:
    if ":" not in name:
        return name.strip(), None, None
    family, rest = name.split(":", 1)
    family = family.strip()
    rest = rest.strip()
    if "," in rest:
        variation, sub = rest.split(",", 1)
        return family, variation.strip(), sub.strip()
    return family, rest, None


def _short_variation_label(full_name: str, parent_family: str) -> str:
    if full_name.startswith(parent_family + ":"):
        return full_name[len(parent_family) + 1 :].strip()
    if ":" in full_name:
        return full_name.split(":", 1)[1].strip()
    return full_name


def _position_key(board: chess.Board) -> str:
    # Piece placement + turn + castling + ep square catches transpositions accurately.
    parts = board.fen().split(" ")
    return " ".join(parts[:4])


@dataclass(frozen=True)
class _BookEntry:
    eco: str
    name: str
    family: str
    variation: str | None
    sub_variation: str | None
    uci_seq: tuple[str, ...]
    san_seq: tuple[str, ...]
    pos_key: str


class OpeningBook:
    """Fast prefix + transposition lookup across all ECO openings (A00-E99)."""

    def __init__(self, openings_dir: Path = _OPENINGS_DIR) -> None:
        self._by_seq: dict[tuple[str, ...], _BookEntry] = {}
        self._by_pos: dict[str, _BookEntry] = {}
        self._next_by_pos: dict[str, dict[str, _BookEntry]] = {}
        self._pos_popularity: dict[str, int] = {}
        self._load_dir(openings_dir)

    def __len__(self) -> int:
        return len(self._by_seq)

    def _load_dir(self, openings_dir: Path) -> None:
        if not openings_dir.exists():
            return
        for tsv in sorted(openings_dir.glob("*.tsv")):
            with tsv.open("r", encoding="utf-8") as fh:
                next(fh, None)  # header
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    eco, name, pgn_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
                    game = chess.pgn.read_game(io.StringIO(pgn_str))
                    if game is None:
                        continue
                    board = game.board()
                    ucis: list[str] = []
                    sans: list[str] = []
                    prev_key = _position_key(board)
                    for move in game.mainline_moves():
                        sans.append(board.san(move))
                        ucis.append(move.uci())
                        board.push(move)

                    if not ucis:
                        continue

                    family, variation, sub = _split_opening_name(name)
                    pos_key = _position_key(board)
                    entry = _BookEntry(
                        eco=eco,
                        name=name,
                        family=family,
                        variation=variation,
                        sub_variation=sub,
                        uci_seq=tuple(ucis),
                        san_seq=tuple(sans),
                        pos_key=pos_key,
                    )
                    self._by_seq[entry.uci_seq] = entry
                    if pos_key not in self._by_pos or len(entry.uci_seq) < len(self._by_pos[pos_key].uci_seq):
                        self._by_pos[pos_key] = entry

                    # Index 1-move child transitions and count theory depth for ranking.
                    parent_board = chess.Board()
                    for idx_u, u in enumerate(ucis):
                        pk = _position_key(parent_board)
                        if idx_u == len(ucis) - 1:
                            child_map = self._next_by_pos.setdefault(pk, {})
                            if u not in child_map or len(name) < len(child_map[u].name):
                                child_map[u] = entry
                        parent_board.push_uci(u)
                        ck = _position_key(parent_board)
                        self._pos_popularity[ck] = self._pos_popularity.get(ck, 0) + 1
                    _ = prev_key

    def detect(self, board: chess.Board) -> OpeningInfo | None:
        """Identify the deepest matching opening (with transposition check) and child variations."""
        uci_history = tuple(m.uci() for m in board.move_stack)
        exact_entry: _BookEntry | None = None
        exact_ply = 0

        # 1. Exact move-order prefix match from deepest ply down.
        for ply in range(len(uci_history), 0, -1):
            found = self._by_seq.get(uci_history[:ply])
            if found is not None:
                exact_entry = found
                exact_ply = ply
                break

        # 2. Check current position for a transposition to a named opening.
        cur_key = _position_key(board)
        trans_entry = self._by_pos.get(cur_key)

        chosen: _BookEntry | None = None
        is_transposition = False
        matched_ply = 0

        if trans_entry is not None and (exact_entry is None or len(trans_entry.uci_seq) > exact_ply or exact_ply < len(uci_history)):
            chosen = trans_entry
            is_transposition = trans_entry.uci_seq != uci_history
            matched_ply = len(uci_history)
        elif exact_entry is not None:
            chosen = exact_entry
            is_transposition = False
            matched_ply = exact_ply

        # Build list of named next-move variations ranked by ECO theory breadth (most famous first!).
        continuations: list[OpeningContinuation] = []
        child_map = self._next_by_pos.get(cur_key, {})
        parent_family = chosen.family if chosen is not None else ""
        ranked_children = sorted(
            child_map.items(),
            key=lambda kv: (-self._pos_popularity.get(kv[1].pos_key, 0), kv[1].eco, kv[1].name),
        )
        for move_uci, child_entry in ranked_children:
            try:
                m = chess.Move.from_uci(move_uci)
                if m not in board.legal_moves:
                    continue
                san = board.san(m)
            except ValueError:
                continue
            short = _short_variation_label(child_entry.name, parent_family) if parent_family else child_entry.name
            continuations.append(
                OpeningContinuation(
                    move_uci=move_uci,
                    move_san=san,
                    eco=child_entry.eco,
                    name=child_entry.name,
                    short_name=short,
                )
            )
            if len(continuations) >= 6:
                break

        if chosen is None:
            if not continuations:
                return None
            return OpeningInfo(
                eco="",
                name="Starting Position",
                family="Starting Position",
                variation=None,
                sub_variation=None,
                matched_ply=0,
                sequence_san=[],
                is_transposition=False,
                exact_match=False,
                continuations=continuations,
            )

        return OpeningInfo(
            eco=chosen.eco,
            name=chosen.name,
            family=chosen.family,
            variation=chosen.variation,
            sub_variation=chosen.sub_variation,
            matched_ply=matched_ply,
            sequence_san=list(chosen.san_seq),
            is_transposition=is_transposition,
            exact_match=(matched_ply == len(uci_history) and not is_transposition),
            continuations=continuations,
        )


@lru_cache(maxsize=1)
def get_opening_book() -> OpeningBook:
    return OpeningBook()
