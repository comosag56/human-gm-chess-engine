# Human-GM Chess Engine — Design Specification

**Date:** 2026-12-13
**Project Directory:** `C:\Users\HP\Desktop\Daksh\chess engine`
**Status:** Draft (awaiting user approval)

---

## 1. Intent & Problem Statement

Standard chess engines like Stockfish optimize for objective computer-best play, often recommending sharp 15-ply tactical sequences or counter-intuitive sacrifices that are virtually impossible for humans to find or verify over the board.

This project builds a **human-aligned neural chess engine** trained on **2550+ FIDE OTB Grandmaster games** to predict and rank the **most humanly best move**—moves that strong GMs actually find and play in practical games—paired with an optional, toggleable Stockfish blunder guardrail and a visual Web UI for analysis and play.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Predict and rank the top human-GM candidate moves (with probabilities) from any chess position (FEN or game state).
- Train a compact, fast neural policy (+ value) network locally on an **NVIDIA RTX 3050 6GB Laptop GPU** using disk-sharded streaming mini-batches.
- Provide a **toggleable Stockfish blunder guardrail** that vetoes catastrophic 1–2 move blunders (>2.0 pawn drops) without replacing human-style moves with computer-only lines.
- Expose the engine both as a **standard UCI engine** (usable in Arena/Nibbler/Lichess) and via a **local interactive Web UI** comparing Top-3 GM moves against Stockfish.
- Measure quality using **Top-1 / Top-3 GM move-matching accuracy**, a **Stockfish-divergence benchmark** (positions where GM #1 != Stockfish #1), and **blunder rate** (guardrail off vs. on).

### Non-Goals
- Beating Stockfish or Leela Chess Zero in engine-vs-engine Elo matches.
- Supporting multi-GPU distributed training or full 112-plane Lc0 history tensors in v1.
- Hosting a public multi-user SaaS web app (local single-user server only).

### Anti-Goals (What Would Make This Fail)
- **Becoming a Stockfish wrapper:** If the guardrail overrides non-blundering human moves, the engine loses its purpose.
- **Unbounded disk/VRAM usage:** Naive `float32` board tensors would consume ~14 GB for 3M positions; shards must stay compact.
- **Memorizing only openings:** Evaluation must test middlegame/endgame generalization on held-out 2600+ OTB games.

---

## 3. Hardware & Environment Constraints

- **OS:** Windows
- **Python:** 3.12.10
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (6144 MiB VRAM)
- **Disk Budget:** ~5–6.5 GB total (~3.5–5 GB PyTorch CUDA environment + ~1–1.5 GB project, PGNs, bit-packed shards, checkpoints, and Stockfish binary).

---

## 4. Approaches Considered

1. **Stockfish + Human Re-Ranker (Rejected):** Run Stockfish to get candidate moves within 0.3–0.5 pawns, then re-rank using a GM database/heuristic. Faster to build, but limited by database coverage and still anchored to Stockfish's candidate list.
2. **Pure Neural Policy Model + Optional Guardrail (Selected):** Train a PyTorch SE-ResNet policy+value network directly on 2550+ FIDE OTB GM PGNs to predict human GM moves natively, with a toggleable shallow Stockfish safety gate (>2.0 pawn veto) for practical play.

---

## 5. System Architecture

```text
[Public OTB Archives / Local PGNs]
        │  (WhiteElo >= 2550 & BlackElo >= 2550, raw moves)
        ▼
[Data Ingestion & Sharding] ──► Bit-packed uint64 shards (~150 MB / 1M pos)
        │
        ▼
[PyTorch SE-ResNet Training] ──► Policy head (1858 moves) + Value head (WDL)
        │                          (fp16 AMP, streaming mini-batches on RTX 3050)
        ▼
[Engine Core] ──► Pure Policy Inference (Top-K GM moves + probs)
        │            └── Optional Guardrail: Stockfish depth=8 on Top-3 (veto >2.0p)
        ├──► [UCI Interface] (stdio UCI protocol for chess GUIs)
        └──► [FastAPI + Static Web UI] (Play / FEN / Top-3 Arrows / Stockfish Compare)
```

### 5.1 Data Ingestion & Bit-Packed Sharding
- **Sources:** Automated downloader for public OTB GM archives (e.g., TWIC / LumbrasGigaBase / Lichess Masters) plus support for any local `.pgn` files placed in `data/raw/`.
- **Filtering:** Keep games where both `WhiteElo >= 2550` and `BlackElo >= 2550` (and classical/rapid OTB time controls where tagged). Keep **all raw moves** in qualifying games (no dropping opening plies or losing-side moves).
- **Train/Val/Test Split:** Split strictly by **game** (not by position) so no game leaks across splits (e.g., 90% train, 5% val, 5% held-out 2600+ OTB test set).
- **Storage Format:** Store each position as 18 `uint64` bitboards (`144 bytes`) + `uint16` policy move index (`2 bytes`) + `int8` game outcome (`1 byte`) = **147 bytes/position** (~150 MB per 1M positions, ~450 MB for 3M positions). Unpack to `float16`/`float32` `(18, 8, 8)` tensors on the fly in the PyTorch `Dataset`.

### 5.2 Board & Move Representation
- **Board Input (18 planes, `18 × 8 × 8`, side-to-move perspective):**
  - Planes 0–5: Current player's `P, N, B, R, Q, K`
  - Planes 6–11: Opponent's `P, N, B, R, Q, K`
  - Planes 12–15: Castling rights (current K, current Q, opponent K, opponent Q)
  - Plane 16: En passant target square
  - Plane 17: Halfmove clock (normalized `halfmove_clock / 100.0`)
  - *Note:* Always oriented from the side-to-move's perspective (flipped vertically for Black) so the network learns symmetric chess patterns.
- **Move Output (1,858-move Lc0-style policy space):**
  - Standard fixed mapping of all legal queen-like moves, knight moves, and underpromotions from side-to-move perspective.
  - Illegal moves are masked to `-inf` before `softmax`.

### 5.3 Neural Network Architecture (Our Call on Defaults)
- **Backbone:** Compact **SE-ResNet** (`8 residual blocks`, `96 channels`, Squeeze-and-Excitation ratio `4`).
- **Policy Head:** `1×1` conv → flatten → linear/conv head outputting logits over `1,858` moves.
- **Value Head:** `1×1` conv → flatten → `128`-dim hidden → `3` logits (`Win / Draw / Loss`).
- **Training:** PyTorch `fp16` mixed precision (`torch.amp`), `AdamW` optimizer, `CosineAnnealingLR`, batch size `256`–`512`, cross-entropy loss on policy + weighted WDL cross-entropy on value. Starts with **1–3M positions** locally; supports resuming from checkpoints on additional shards.

### 5.4 Engine Core & Blunder Guardrail
- Given a `chess.Board`, the model runs a forward pass, masks illegal moves, and returns the **Top-K human GM moves** with probabilities and WDL eval.
- **Guardrail OFF:** Plays/recommends the #1 policy move directly.
- **Guardrail ON:** Queries a local Stockfish binary (via `python-chess`, path configured in `.env`/config) at `depth=8` on the **Top-3 policy candidates**. If the #1 human move loses > `2.0` pawns relative to the best of the Top-3 (or current eval), it vetoes it and selects the highest-ranked non-blundering human move.

### 5.5 Interfaces
1. **UCI Engine (`uci_engine.py`):** Standard UCI loop (`uci`, `isready`, `position`, `go`, `stop`, `quit`) with UCI options for `Guardrail` (`true`/`false`) and `StockfishPath`.
2. **FastAPI + Static Web UI (`server.py` + `static/`):**
   - Interactive chessboard (Play vs. Engine, or load any FEN/PGN).
   - Displays **Top-3 Human GM Moves** with probability bars and colored board arrows.
   - Toggle button for **Blunder Guardrail (ON/OFF)**.
   - Side-by-side **Stockfish #1 move + centipawn eval** for comparison.

### 5.6 Evaluation & Benchmarks
- **GM Move-Matching:** Top-1 and Top-3 accuracy on the held-out 2600+ OTB test set.
- **Stockfish-Divergence Benchmark:** Subset of test positions where Stockfish #1 != actual GM move; measure how often our model's Top-1 matches the GM move.
- **Blunder Rate:** Percentage of moves dropping >2.0 pawns on the test set with Guardrail OFF vs. ON.

---

## 6. Design Calls Made for You (Confirm or Adjust)
- **Default model size:** `8` SE-ResNet blocks × `96` channels (fits comfortably in 6GB VRAM with fast inference).
- **Guardrail threshold:** `depth=8`, `> 2.0` pawn drop veto across Top-3 policy candidates.
- **Frontend:** Zero-build static HTML/CSS/JS served by FastAPI (using `chess.js` + `chessboard.js` or clean SVG board) so there's no Node/npm overhead.
