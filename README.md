# Human-GM Chess Engine

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Top-1 GM Accuracy](https://img.shields.io/badge/Top--1%20GM%20Accuracy-52.33%25-2e9e6b)
![Top-3 GM Accuracy](https://img.shields.io/badge/Top--3%20GM%20Accuracy-81.73%25-4a90d9)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

A neural chess engine trained on **20.3 million positions from 2550+ FIDE OTB Grandmaster games** to play the **most humanly best move**—not just 15-ply computer-only Stockfish tactics.

It combines a compact **`12×128` SE-ResNet + 2 Transformer attention layers + Lc0-style attention policy head** (**4.14M params, ~50 MB**), **Stockfish-free PUCT MCTS lookahead**, an **offline 3,500+ ECO opening book**, a **standard UCI interface**, and an **optional Stockfish blunder guardrail**.

---

## Highlights

- **52.33% Top-1 / 81.73% Top-3 GM move-matching accuracy** on `10,000` unseen 2550+ OTB test positions (strict game-level split, zero leakage).
- **Compact & fast:** Only `4,143,270` parameters (`49.96 MB` checkpoint)—trains comfortably on a laptop GPU or free Kaggle T4 and runs in milliseconds per move.
- **20-plane side-to-move encoding:** Includes piece planes, castling rights, en passant, halfmove clock, and opponent's **last-move from/to planes** (flipped symmetrically for Black).
- **Bit-packed shards:** Stores 1M positions in ~150 MB using `uint64` bitboards, unpacked on the GPU inside PyTorch.
- **Stockfish-free PUCT MCTS:** Explores only natural GM candidate moves guided by the model's own Policy + WDL Value head to avoid 1–2 move tactical traps without losing human style.
- **Offline ECO opening detector:** Identifies ECO codes (`A00–E99`), opening family, variation, sub-variation, transpositions, and next theory branches.
- **UCI compatible:** Plug directly into Arena, Nibbler, Cutechess, or Lichess bots.

---

## Benchmark Progression (Unseen 2550+ OTB Test Set)

| Version | Architecture | Input | Dataset | Params | Top-1 GM Acc | Top-3 GM Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v1** | `8×96` SE-ResNet (dense head) | 18 planes | 1.5M | — | `37.48%` | `63.04%` |
| **v2** | `8×96` SE-ResNet (dense head) | 20 planes | 1.5M | — | `37.96%` | `62.74%` |
| **v3 (Ep 3)** | `12×128` SE-ResNet (dense head) | 20 planes | 20.3M | `7.66M` | `48.52%` | `77.08%` |
| **v3 (Ep 8)** | `12×128` SE-ResNet (dense head) | 20 planes | 20.3M | `7.66M` | `49.22%` | `78.87%` |
| **v3.1 (Ep 10)** | **`12×128` SE-ResNet + 2 Attn + Attn Policy Head** | **20 planes** | **20.3M** | **`4.14M`** | **`52.33%`** | **`81.73%`** |

---

## Architecture

```text
PGN Archives (WhiteElo >= 2550 & BlackElo >= 2550, raw moves)
    │  (strict 90/5/5 game-level split)
    ▼
Bit-packed uint64 Shards (20 planes × uint64 + move uint16 + WDL int8)
    │  (GPU bitboard unpacking + native FP16/BF16 AMP + fused EMA)
    ▼
HumanChessNet (4.14M params)
    ├── Stem: 3×3 Conv (20 → 128) + BN + ReLU
    ├── Tower: 12× SE-ResNet blocks (128 ch, SE ratio 4)
    ├── Global Context: 2× Pre-LN Transformer attention blocks (64 square tokens, 8 heads)
    ├── Policy Head: AttentionPolicyHead (1,858 Lc0-style moves + underpromo bias)
    └── Value Head: WDL logits (Loss / Draw / Win)
    │
    ├── Optional PUCT MCTS (Stockfish-free lookahead via Policy + Value)
    ├── Optional Stockfish Blunder Guardrail (depth=8, >2.0p veto on Top-3)
    └── Offline ECO Opening Book (3,500+ openings with transposition check)
```

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/comosag56/human-gm-chess-engine.git
cd human-gm-chess-engine
python -m venv .venv
.venv\Scripts\activate      # Windows (or: source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

*(For CUDA training on Windows/Linux, install PyTorch with CUDA from [pytorch.org](https://pytorch.org/get-started/locally/).)*

### 2. Run as a UCI Chess Bot
```bash
export PYTHONPATH=src       # PowerShell: $env:PYTHONPATH = "src"
python -m human_chess.cli uci --checkpoint checkpoints/best_acc.pt
```
Optional UCI options:
- `Guardrail` (`true` / `false`): toggle shallow Stockfish blunder veto (`> 2.0` pawns).
- `StockfishPath` (`string`): path to a local Stockfish binary.

### 3. Use from Python
```python
import chess
from human_chess.data.openings import get_opening_book
from human_chess.engine.predictor import HumanChessEngine
from human_chess.model.train import load_checkpoint

model, meta = load_checkpoint("checkpoints/best_acc.pt")
engine = HumanChessEngine(model, metadata=meta)

board = chess.Board()
for san in ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6"]:
    board.push_san(san)

opening = get_opening_book().detect(board)
print(opening.eco, opening.name)  # B90 Sicilian Defense: Najdorf Variation

result = engine.analyze(board, top_k=3, line_depth=5, mcts_sims=64)
for pred in result.top_moves:
    print(f"{pred.move_san:6s}  prob={pred.probability:.1%}  pv={' '.join(pred.pv_san)}")
```

---

## Training Pipeline

### 1. Ingest PGNs into Bit-Packed Shards
Supports `.pgn`, `.pgn.zst`, and `.zip` archives (e.g., [LumbrasGigaBase](https://lumbrasgigabase.com/) `OTB Elite - ELO > 2400`).
```bash
python -m human_chess.cli ingest data/raw/LumbrasGigabase_OTB_ELO2400.pgn --min-elo 2550
```

### 2. Train Locally (CUDA AMP)
```bash
python -m human_chess.cli train --shards data/shards --out checkpoints --epochs 10 --batch-size 256 --lr 1e-3
```
Or upload `data/shards/` + `src/` to Kaggle and run [`kaggle_train.ipynb`](kaggle_train.ipynb) (auto-selects native FP16 on Tesla T4/P100 via `torch.cuda.is_bf16_supported(including_emulation=False)` and logs live `pos/s` every 5,000 batches).

### 3. Benchmark on Held-Out Test Split
```bash
python -m human_chess.cli benchmark --checkpoint checkpoints/best_acc.pt --max-positions 10000
```

---

## Project Structure

```text
├── kaggle_train.ipynb               # 1-click Kaggle GPU auto-trainer
├── pyproject.toml                   # Project & pytest config
├── requirements.txt                 # Core Python dependencies
├── docs/superpowers/                # Design spec & implementation plan
├── src/human_chess/
│   ├── cli.py                       # CLI: fetch, ingest, train, benchmark, uci
│   ├── config.py                    # Centralized defaults & env overrides
│   ├── encoding.py                  # 20-plane board & 1,858-move policy encoding
│   ├── uci.py                       # Standard UCI protocol engine loop
│   ├── data/
│   │   ├── dataset.py               # Streaming IterableDataset + GPU bitboard unpacker
│   │   ├── ingest.py                # PGN downloader, Elo filter, game-level sharder
│   │   ├── openings.py              # ECO opening & transposition detector
│   │   └── openings_data/           # Lichess ECO TSVs (a.tsv - e.tsv)
│   ├── engine/
│   │   ├── mcts.py                  # Stockfish-free PUCT MCTS search
│   │   └── predictor.py             # Inference, PV rollouts, game review, guardrail
│   ├── eval/
│   │   └── benchmark.py             # Top-1 / Top-3 GM move-matching benchmark
│   └── model/
│       ├── net.py                   # SE-ResNet + Transformer + AttentionPolicyHead
│       └── train.py                 # Native AMP training, fused EMA, dual checkpoints
└── tests/                           # 22 unit tests (encoding, ingest, model, MCTS, openings, UCI)
```

---

## Notes

- **Checkpoints & data are gitignored** (`checkpoints/*.pt`, `data/`, `*.pgn`, `*.npz`, `*.zip`). Place your trained `best_acc.pt` inside `checkpoints/` before running inference or UCI.
- **Bot-only repository:** This repo contains only the chess bot, training pipeline, opening book, and benchmarks (no web UI files included).

## Credits

- **Training games:** [LumbrasGigaBase](https://lumbrasgigabase.com/) OTB Elite (`ELO > 2400`)
- **Opening taxonomy:** [lichess-org/chess-openings](https://github.com/lichess-org/chess-openings) (ECO `A00–E99` TSVs)

## License

This project is licensed under the [MIT License](LICENSE).
