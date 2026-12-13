# Human-GM Chess Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a human-aligned chess engine trained on 2550+ FIDE OTB GM games that predicts the most humanly best moves, with a toggleable Stockfish blunder guardrail, UCI interface, evaluation benchmarks, and a local interactive Web UI.

**Architecture:** PGN games (`WhiteElo >= 2550`, `BlackElo >= 2550`, all raw moves) are ingested into bit-packed `uint64` shards (147 bytes/position) split strictly by game. A compact PyTorch SE-ResNet (8 blocks, 96 channels) trains via `fp16` streaming mini-batches to output a 1,858-move policy and WDL value. The engine core serves both a stdio UCI loop and a FastAPI + static HTML/JS Web UI, optionally checking Top-3 policy moves with Stockfish (`depth=8`) to veto `> 2.0` pawn blunders.

**Tech Stack:** Python 3.12, PyTorch (CUDA), `python-chess`, NumPy, FastAPI, Uvicorn, pytest, httpx.

**Spec:** `docs/superpowers/specs/2026-12-13-human-gm-chess-design.md`

## Global Constraints

- Project root: `C:\Users\HP\Desktop\Daksh\chess engine`
- Python 3.12.10 on Windows; NVIDIA RTX 3050 6GB Laptop GPU (`fp16` AMP required for training).
- Keep all raw moves in games where `WhiteElo >= 2550` and `BlackElo >= 2550` (do not drop opening plies or losing-side moves).
- Board encoding: 18 planes (`18 × 8 × 8`, side-to-move perspective); policy space: 1,858 Lc0-style moves.
- Bit-packed shard format: 18 `uint64` bitboards + `uint16` move index + `int8` outcome (147 bytes/position).
- Guardrail: toggleable, `depth=8`, checks only Top-3 policy candidates, vetoes only `> 2.0` pawn (`200` cp) drops.

## Review Focus

- **Black-to-move perspective mismatch:** Board planes and move indices must both flip vertically for Black; tested in `tests/test_encoding.py::test_black_perspective_roundtrip`.
- **Special moves (underpromotions, castling, en passant):** `move_to_policy_index` and `policy_index_to_move` must round-trip all legal moves without collisions; tested in `tests/test_encoding.py::test_special_moves_roundtrip`.
- **Game-level split leakage:** Train/val/test splits must be partitioned by game ID, never by position; tested in `tests/test_ingest.py::test_game_level_split_no_leakage`.
- **Guardrail over-triggering:** A sound human move (-40 cp vs Stockfish #1) must NOT be overridden when guardrail is ON; tested in `tests/test_engine.py::test_guardrail_preserves_sound_human_move`.
- **Terminal/invalid FENs in Web UI:** Checkmate/stalemate or malformed FENs must return clean 400/structured responses instead of 500 crashes; tested in `tests/test_web.py::test_terminal_and_invalid_fen`.

---

### Task 1: Project Scaffolding & Configuration

**Files:**
- Create: `requirements.txt`
- Create: `pyproject.toml`
- Create: `src/human_chess/__init__.py`
- Create: `src/human_chess/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings` dataclass and `get_settings() -> Settings` in `src/human_chess/config.py`.

- [ ] **Step 1: Write `requirements.txt` and `pyproject.toml`**

Pin core dependencies (`torch`, `python-chess`, `numpy`, `fastapi`, `uvicorn`, `pydantic`, `requests`, `zstandard`, `pytest`, `httpx`) and configure `pytest` `pythonpath = ["src"]` in `pyproject.toml`.

- [ ] **Step 2: Write the failing test in `tests/test_config.py`**

```python
from human_chess.config import Settings, get_settings


def test_default_settings():
    s = get_settings()
    assert isinstance(s, Settings)
    assert s.num_res_blocks == 8
    assert s.num_channels == 96
    assert s.se_ratio == 4
    assert s.policy_size == 1858
    assert s.guardrail_depth == 8
    assert s.guardrail_cp_threshold == 200
    assert s.min_elo == 2550
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_config.py::test_default_settings -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'human_chess'`

- [ ] **Step 4: Implement `src/human_chess/__init__.py` and `Settings` / `get_settings()` in `src/human_chess/config.py`**

Use `@dataclass` with environment-variable overrides (`HUMAN_CHESS_STOCKFISH_PATH`, `HUMAN_CHESS_CHECKPOINT`, `HUMAN_CHESS_DATA_DIR`).

- [ ] **Step 5: Run test to verify it passes and commit**

Run: `pytest tests/test_config.py -v`
Expected: PASS

```bash
git init
git add requirements.txt pyproject.toml src/human_chess/__init__.py src/human_chess/config.py tests/test_config.py docs/
git commit -m "chore: scaffold project and config"
```

---

### Task 2: Board & 1,858-Move Policy Encoding

**Files:**
- Create: `src/human_chess/encoding.py`
- Test: `tests/test_encoding.py`

**Interfaces:**
- Consumes: `POLICY_SIZE` from `human_chess.config`.
- Produces:
  - `board_to_planes(board: chess.Board) -> np.ndarray` (`(18, 8, 8)`, `float32`)
  - `planes_to_bitboards(planes: np.ndarray) -> np.ndarray` (`(18,)`, `uint64`)
  - `bitboards_to_planes(bitboards: np.ndarray, halfmove_clock: int = 0) -> np.ndarray` (`(18, 8, 8)`, `float32`)
  - `move_to_policy_index(move: chess.Move, turn: chess.Color) -> int`
  - `policy_index_to_move(idx: int, board: chess.Board) -> chess.Move`
  - `legal_move_mask(board: chess.Board) -> np.ndarray` (`(1858,)`, `bool`)

- [ ] **Step 1: Write failing tests in `tests/test_encoding.py`**

```python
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
        bb = planes_to_bitboards(planes[:17])
        assert bb.shape == (17,) and bb.dtype == np.uint64
        restored = bitboards_to_planes(bb, halfmove_clock=board.halfmove_clock)
        assert np.allclose(planes, restored)


def test_black_perspective_roundtrip():
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    for move in board.legal_moves:
        idx = move_to_policy_index(move, board.turn)
        assert 0 <= idx < 1858
        assert policy_index_to_move(idx, board) == move


def test_special_moves_roundtrip():
    # White & Black underpromotions, castling, en passant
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_encoding.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'human_chess.encoding'`

- [ ] **Step 3: Implement `src/human_chess/encoding.py`**

Build a deterministic, precomputed lookup table of all 1,858 Lc0-style `(from_sq, to_sq, promotion)` tuples in side-to-move coordinates (flipping rank `r -> 7 - r` when `turn == chess.BLACK`). Note: `planes[17]` stores `halfmove_clock / 100.0` as a scalar plane, while `planes[:17]` are binary bitboard planes packed into `uint64` (17 `uint64`s + 1 `uint64` storing `halfmove_clock` = 18 `uint64`s total, preserving exact 144-byte bitboard layout).

- [ ] **Step 4: Run tests to verify they pass and commit**

Run: `pytest tests/test_encoding.py -v`
Expected: PASS

```bash
git add src/human_chess/encoding.py tests/test_encoding.py
git commit -m "feat: add 18-plane board and 1858-move policy encoding"
```

---

### Task 3: Data Ingestion, PGN Filtering & Bit-Packed Sharding

**Files:**
- Create: `src/human_chess/data/__init__.py`
- Create: `src/human_chess/data/ingest.py`
- Create: `src/human_chess/data/dataset.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `board_to_planes`, `planes_to_bitboards`, `bitboards_to_planes`, `move_to_policy_index` from `human_chess.encoding`.
- Produces:
  - `fetch_pgn_archive(url: str, dest_dir: Path) -> Path`
  - `iter_filtered_games(pgn_paths: list[Path], min_elo: int = 2550) -> Iterator[chess.pgn.Game]`
  - `build_shards(pgn_paths: list[Path], out_dir: Path, min_elo: int = 2550, shard_size: int = 100_000, seed: int = 42) -> dict[str, int]`
  - `ShardedChessDataset(shard_dir: Path, shuffle: bool = True)` (`torch.utils.data.IterableDataset` yielding `(planes_tensor, move_idx, outcome_idx)`)

- [ ] **Step 1: Write failing tests in `tests/test_ingest.py`**

```python
from pathlib import Path
import chess.pgn
import torch
from human_chess.data.dataset import ShardedChessDataset
from human_chess.data.ingest import build_shards, iter_filtered_games


def _write_sample_pgn(path: Path) -> None:
    games = []
    for i, (w_elo, b_elo) in enumerate([(2600, 2580), (2400, 2650), (2700, 2710), (2550, 2550)]):
        g = chess.pgn.Game()
        g.headers["Event"] = f"Test {i}"
        g.headers["WhiteElo"] = str(w_elo)
        g.headers["BlackElo"] = str(b_elo)
        g.headers["Result"] = "1-0" if i % 2 == 0 else "1/2-1/2"
        node = g.add_variation(chess.Move.from_uci("e2e4"))
        node = node.add_variation(chess.Move.from_uci("e7e5"))
        node.add_variation(chess.Move.from_uci("g1f3"))
        games.append(str(g))
    path.write_text("\n\n".join(games), encoding="utf-8")


def test_elo_filter_and_raw_moves(tmp_path: Path):
    pgn = tmp_path / "sample.pgn"
    _write_sample_pgn(pgn)
    kept = list(iter_filtered_games([pgn], min_elo=2550))
    assert len(kept) == 3  # 2400 vs 2650 excluded


def test_game_level_split_no_leakage(tmp_path: Path):
    pgn = tmp_path / "many.pgn"
    # Create 20 distinct qualifying games with unique first moves/headers
    blocks = []
    for i in range(20):
        g = chess.pgn.Game()
        g.headers["Event"] = f"G{i}"
        g.headers["WhiteElo"] = "2600"
        g.headers["BlackElo"] = "2600"
        g.headers["Result"] = "1-0"
        node = g.add_variation(chess.Move.from_uci("e2e4"))
        node = node.add_variation(chess.Move.from_uci("e7e5"))
        node.add_variation(chess.Move.from_uci("g1f3"))
        blocks.append(str(g))
    pgn.write_text("\n\n".join(blocks), encoding="utf-8")

    out_dir = tmp_path / "shards"
    counts = build_shards([pgn], out_dir, min_elo=2550, shard_size=100, seed=42)
    assert counts["train"] + counts["val"] + counts["test"] == 60
    assert counts["train"] % 3 == 0 and counts["val"] % 3 == 0 and counts["test"] % 3 == 0

    ds = ShardedChessDataset(out_dir / "train", shuffle=False)
    sample_x, sample_y, sample_wdl = next(iter(ds))
    assert sample_x.shape == (18, 8, 8) and sample_x.dtype == torch.float32
    assert 0 <= int(sample_y) < 1858
    assert int(sample_wdl) in (0, 1, 2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ingest.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `ingest.py` and `dataset.py`**

Store each shard as compressed or uncompressed `.npz` containing `bitboards: (N, 18) uint64`, `moves: (N,) uint16`, `outcomes: (N,) int8` (where `outcome` from side-to-move perspective is `0=loss, 1=draw, 2=win`). Deterministic game-level hash/shuffle assigns each game to `train` (90%), `val` (5%), or `test` (5%).

- [ ] **Step 4: Run tests to verify they pass and commit**

Run: `pytest tests/test_ingest.py -v`
Expected: PASS

```bash
git add src/human_chess/data/ tests/test_ingest.py
git commit -m "feat: add PGN ingestion, Elo filtering, and bit-packed sharding"
```

---

### Task 4: Compact SE-ResNet Policy+Value Model & Training Pipeline

**Files:**
- Create: `src/human_chess/model/__init__.py`
- Create: `src/human_chess/model/net.py`
- Create: `src/human_chess/model/train.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `ShardedChessDataset` from `human_chess.data.dataset`, `Settings` from `human_chess.config`.
- Produces:
  - `HumanChessNet(num_blocks: int = 8, channels: int = 96, se_ratio: int = 4, policy_size: int = 1858)` with `forward(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`
  - `train_pipeline(shard_dir: Path, out_dir: Path, epochs: int = 5, batch_size: int = 256, lr: float = 1e-3, resume_from: Path | None = None) -> Path`

- [ ] **Step 1: Write failing tests in `tests/test_model.py`**

```python
from pathlib import Path
import torch
from human_chess.model.net import HumanChessNet
from human_chess.model.train import save_checkpoint, load_checkpoint


def test_model_forward_shapes():
    net = HumanChessNet(num_blocks=8, channels=96, se_ratio=4, policy_size=1858)
    x = torch.randn(4, 18, 8, 8)
    policy, wdl = net(x)
    assert policy.shape == (4, 1858)
    assert wdl.shape == (4, 3)


def test_checkpoint_roundtrip(tmp_path: Path):
    net = HumanChessNet(num_blocks=2, channels=32)
    ckpt = tmp_path / "test.pt"
    save_checkpoint(net, ckpt, epoch=3, val_acc=0.45)
    loaded, meta = load_checkpoint(ckpt, device="cpu")
    assert meta["epoch"] == 3
    x = torch.randn(1, 18, 8, 8)
    p1, _ = net.eval()(x)
    p2, _ = loaded.eval()(x)
    assert torch.allclose(p1, p2, atol=1e-5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_model.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `net.py` and `train.py`**

Implement `SEBlock`, `ResBlock`, `HumanChessNet`, `save_checkpoint`, `load_checkpoint`, and `train_pipeline` using `torch.amp.autocast` when CUDA is available, `AdamW`, `CosineAnnealingLR`, and `CrossEntropyLoss` for both policy and WDL value heads (`loss = policy_loss + 0.5 * value_loss`).

- [ ] **Step 4: Run tests to verify they pass and commit**

Run: `pytest tests/test_model.py -v`
Expected: PASS

```bash
git add src/human_chess/model/ tests/test_model.py
git commit -m "feat: add compact SE-ResNet policy+value model and AMP training pipeline"
```

---

### Task 5: Engine Core & Toggleable Stockfish Blunder Guardrail

**Files:**
- Create: `src/human_chess/engine/__init__.py`
- Create: `src/human_chess/engine/predictor.py`
- Test: `tests/test_engine.py`

**Interfaces:**
- Consumes: `board_to_planes`, `legal_move_mask`, `policy_index_to_move` from `human_chess.encoding`; `HumanChessNet`, `load_checkpoint` from `human_chess.model`.
- Produces:
  - `MovePrediction(move_uci: str, move_san: str, probability: float)`
  - `EngineResult(selected_move: str, selected_san: str, top_moves: list[MovePrediction], wdl: tuple[float, float, float], guardrail_triggered: bool, stockfish_best: str | None, stockfish_cp: int | None)`
  - `HumanChessEngine(model: HumanChessNet, stockfish_path: Path | None = None, device: str = "cpu")`
  - `HumanChessEngine.analyze(board: chess.Board, top_k: int = 3, guardrail: bool = False) -> EngineResult`

- [ ] **Step 1: Write failing tests in `tests/test_engine.py`**

Test three critical behaviors using a deterministic dummy/small `HumanChessNet` and a mocked Stockfish evaluator:
1. `test_guardrail_off_picks_top_policy_move`
2. `test_guardrail_on_vetoes_blunder`: #1 policy move evaluates at `-350` cp while #2 evaluates at `-20` cp -> `guardrail_triggered is True`, `selected_move == top_moves[1].move_uci`.
3. `test_guardrail_preserves_sound_human_move`: #1 policy move evaluates at `-40` cp while #2 / Stockfish #1 evaluates at `0` cp (drop is `40 < 200` cp) -> `guardrail_triggered is False`, `selected_move == top_moves[0].move_uci`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_engine.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/human_chess/engine/predictor.py`**

Mask illegal moves to `-1e9` before `softmax`, extract Top-K moves, compute WDL probabilities, and if `guardrail=True` and Stockfish is configured, evaluate Top-K candidates at `depth=8` via `chess.engine.SimpleEngine.popen_uci` to veto `> 200` cp drops relative to the best of Top-K.

- [ ] **Step 4: Run tests to verify they pass and commit**

Run: `pytest tests/test_engine.py -v`
Expected: PASS

```bash
git add src/human_chess/engine/ tests/test_engine.py
git commit -m "feat: add engine core and toggleable Stockfish blunder guardrail"
```

---

### Task 6: UCI Engine Interface

**Files:**
- Create: `src/human_chess/uci.py`
- Test: `tests/test_uci.py`

**Interfaces:**
- Consumes: `HumanChessEngine` from `human_chess.engine.predictor`.
- Produces: `UCISession(engine: HumanChessEngine)` with `handle_line(line: str) -> list[str]` and `run_uci_loop()`.

- [ ] **Step 1: Write failing tests in `tests/test_uci.py`**

Test `uci` -> `uciok`, `isready` -> `readyok`, `setoption name Guardrail value true`, `position startpos moves e2e4 e7e5`, and `go` -> `bestmove <valid_uci>`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_uci.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/human_chess/uci.py`**

Support `uci`, `isready`, `ucinewgame`, `setoption`, `position`, `go`, `stop`, `quit`.

- [ ] **Step 4: Run tests to verify they pass and commit**

Run: `pytest tests/test_uci.py -v`
Expected: PASS

```bash
git add src/human_chess/uci.py tests/test_uci.py
git commit -m "feat: add UCI protocol interface"
```

---

### Task 7: Evaluation & Stockfish-Divergence Benchmarks

**Files:**
- Create: `src/human_chess/eval/__init__.py`
- Create: `src/human_chess/eval/benchmark.py`
- Test: `tests/test_benchmark.py`

**Interfaces:**
- Consumes: `HumanChessEngine`, `ShardedChessDataset`.
- Produces: `run_benchmark(engine: HumanChessEngine, test_shard_dir: Path, max_positions: int = 5000) -> dict[str, float]` returning `top1_acc`, `top3_acc`, `divergence_count`, `divergence_top1_acc`, `blunder_rate_off`, `blunder_rate_on`.

- [ ] **Step 1: Write failing test in `tests/test_benchmark.py`**

Test `run_benchmark` on a small synthetic test shard and verify all expected metric keys and `[0.0, 1.0]` ranges.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_benchmark.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/human_chess/eval/benchmark.py`**

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_benchmark.py -v`
Expected: PASS

```bash
git add src/human_chess/eval/ tests/test_benchmark.py
git commit -m "feat: add GM move-matching and Stockfish-divergence benchmarks"
```

---

### Task 8: FastAPI Server & Interactive Static Web UI

**Files:**
- Create: `src/human_chess/web/__init__.py`
- Create: `src/human_chess/web/server.py`
- Create: `src/human_chess/web/static/index.html`
- Create: `src/human_chess/web/static/style.css`
- Create: `src/human_chess/web/static/app.js`
- Test: `tests/test_web.py`

**Interfaces:**
- Consumes: `HumanChessEngine` from `human_chess.engine.predictor`.
- Produces: `create_app(engine: HumanChessEngine) -> FastAPI` with `GET /`, `POST /api/analyze`, `POST /api/play`.

- [ ] **Step 1: Write failing tests in `tests/test_web.py`**

```python
from fastapi.testclient import TestClient
import chess
from human_chess.engine.predictor import HumanChessEngine
from human_chess.model.net import HumanChessNet
from human_chess.web.server import create_app


def _client():
    net = HumanChessNet(num_blocks=2, channels=32)
    engine = HumanChessEngine(net, stockfish_path=None, device="cpu")
    return TestClient(create_app(engine))


def test_index_and_analyze():
    c = _client()
    assert c.get("/").status_code == 200
    r = c.post("/api/analyze", json={"fen": chess.STARTING_FEN, "guardrail": False, "top_k": 3})
    assert r.status_code == 200
    data = r.json()
    assert len(data["top_moves"]) == 3
    assert "selected_move" in data


def test_terminal_and_invalid_fen():
    c = _client()
    assert c.post("/api/analyze", json={"fen": "not-a-fen"}).status_code == 400
    # Fool's mate checkmate FEN
    mate_fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    r = c.post("/api/analyze", json={"fen": mate_fen})
    assert r.status_code == 400
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_web.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `server.py` and static frontend (`index.html`, `style.css`, `app.js`)**

Build a clean, dark-themed single-page board UI with:
- Interactive SVG/DOM chessboard (click-to-move, Flip Board, Reset, Load FEN/PGN).
- Top-3 Human GM Moves panel with probability bars + colored board arrows.
- Blunder Guardrail toggle (ON/OFF) + Stockfish #1 move & eval comparison panel.

- [ ] **Step 4: Run full test suite to verify everything passes and commit**

Run: `pytest -v`
Expected: All tests PASS

```bash
git add src/human_chess/web/ tests/test_web.py
git commit -m "feat: add FastAPI backend and interactive Web UI"
```
