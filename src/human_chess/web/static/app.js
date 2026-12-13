const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const PIECE_UNICODE = {
  P: "♙", N: "♘", B: "♗", R: "♖", Q: "♕", K: "♔",
  p: "♟", n: "♞", b: "♝", r: "♜", q: "♛", k: "♚",
};
const ARROW_COLORS = ["#10b981", "#38bdf8", "#f59e0b"];

let currentFen = START_FEN;
let legalMoves = [];
let selectedSq = null;
let flipped = false;

const boardEl = document.getElementById("board");
const arrowLayer = document.getElementById("arrowLayer");
const fenInput = document.getElementById("fenInput");
const guardrailToggle = document.getElementById("guardrailToggle");
const playModeToggle = document.getElementById("playModeToggle");

function parseBoardFromFen(fen) {
  const rows = fen.split(" ")[0].split("/");
  const grid = [];
  for (const row of rows) {
    const line = [];
    for (const ch of row) {
      if (/\d/.test(ch)) {
        for (let i = 0; i < Number(ch); i++) line.push("");
      } else {
        line.push(ch);
      }
    }
    grid.push(line);
  }
  return grid;
}

function sqName(r, c) {
  return "abcdefgh"[c] + String(8 - r);
}

function sqCenter(sq) {
  const c = "abcdefgh".indexOf(sq[0]);
  const r = 8 - Number(sq[1]);
  const vr = flipped ? 7 - r : r;
  const vc = flipped ? 7 - c : c;
  return { x: vc * 100 + 50, y: vr * 100 + 50 };
}

function renderBoard() {
  boardEl.innerHTML = "";
  fenInput.value = currentFen;
  const grid = parseBoardFromFen(currentFen);
  const legalTargets = new Set(
    selectedSq ? legalMoves.filter((m) => m.startsWith(selectedSq)).map((m) => m.slice(2, 4)) : []
  );

  for (let vr = 0; vr < 8; vr++) {
    for (let vc = 0; vc < 8; vc++) {
      const r = flipped ? 7 - vr : vr;
      const c = flipped ? 7 - vc : vc;
      const name = sqName(r, c);
      const piece = grid[r][c];
      const sq = document.createElement("div");
      sq.className = `sq ${(r + c) % 2 === 0 ? "light" : "dark"}`;
      if (name === selectedSq) sq.classList.add("selected");
      if (legalTargets.has(name)) sq.classList.add("legal");
      if (piece) {
        const span = document.createElement("span");
        span.className = piece === piece.toUpperCase() ? "piece-w" : "piece-b";
        span.textContent = PIECE_UNICODE[piece] || piece;
        sq.appendChild(span);
      }
      sq.addEventListener("click", () => onSquareClick(name));
      boardEl.appendChild(sq);
    }
  }
}

function renderArrows(topMoves) {
  arrowLayer.innerHTML = "";
  topMoves.slice(0, 3).forEach((m, idx) => {
    const from = sqCenter(m.move_uci.slice(0, 2));
    const to = sqCenter(m.move_uci.slice(2, 4));
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", from.x);
    line.setAttribute("y1", from.y);
    line.setAttribute("x2", to.x);
    line.setAttribute("y2", to.y);
    line.setAttribute("stroke", ARROW_COLORS[idx]);
    line.setAttribute("stroke-width", idx === 0 ? "12" : "8");
    line.setAttribute("stroke-linecap", "round");
    line.setAttribute("opacity", idx === 0 ? "0.85" : "0.55");
    arrowLayer.appendChild(line);
  });
}

function renderResult(data) {
  const topEl = document.getElementById("topMoves");
  const sfEl = document.getElementById("sfCompare");
  const wdlLabels = document.getElementById("wdlLabels");

  if (!data || !data.top_moves) return;
  renderArrows(data.top_moves);

  topEl.innerHTML = data.top_moves
    .map((m, i) => {
      const pct = (m.probability * 100).toFixed(1);
      const color = ARROW_COLORS[i] || ARROW_COLORS[2];
      return `
        <div class="move-row">
          <strong>${m.move_san}</strong>
          <div class="bar-bg"><div class="bar-fill" style="width:${pct}%;background:${color}"></div></div>
          <span>${pct}%</span>
        </div>`;
    })
    .join("");

  if (data.guardrail_triggered) {
    topEl.innerHTML += `<div class="badge">Guardrail vetoed #1 blunder → ${data.selected_san}</div>`;
  }

  if (data.stockfish_best) {
    const cp = data.stockfish_cp !== null ? `${(data.stockfish_cp / 100).toFixed(2)}` : "—";
    sfEl.innerHTML = `<p>Stockfish #1: <strong>${data.stockfish_best}</strong> (eval: ${cp})</p>`;
  } else {
    sfEl.innerHTML = `<p class="muted">Stockfish not configured (set HUMAN_CHESS_STOCKFISH_PATH).</p>`;
  }

  if (data.wdl) {
    const [w, d, l] = data.wdl.map((v) => Math.round(v * 100));
    document.querySelector(".wdl-w").style.width = `${w}%`;
    document.querySelector(".wdl-d").style.width = `${d}%`;
    document.querySelector(".wdl-l").style.width = `${l}%`;
    wdlLabels.textContent = `W: ${w}% | D: ${d}% | L: ${l}%`;
  }
}

async function analyzeCurrent() {
  const res = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fen: currentFen, guardrail: guardrailToggle.checked, top_k: 3 }),
  });
  if (!res.ok) return;
  const data = await res.json();
  legalMoves = data.legal_moves || [];
  renderBoard();
  renderResult(data);
}

async function onSquareClick(sq) {
  if (!selectedSq) {
    if (legalMoves.some((m) => m.startsWith(sq))) {
      selectedSq = sq;
      renderBoard();
    }
    return;
  }
  const candidate = legalMoves.find((m) => m.startsWith(selectedSq + sq));
  selectedSq = null;
  if (!candidate) {
    renderBoard();
    return;
  }

  if (playModeToggle.checked) {
    const res = await fetch("/api/play", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fen: currentFen, move_uci: candidate, guardrail: guardrailToggle.checked }),
    });
    if (res.ok) {
      const data = await res.json();
      currentFen = data.fen;
      legalMoves = data.legal_moves || [];
      renderBoard();
      if (data.engine_reply) renderResult(data.engine_reply);
    }
  } else {
    renderBoard();
  }
}

document.getElementById("resetBtn").addEventListener("click", () => {
  currentFen = START_FEN;
  selectedSq = null;
  analyzeCurrent();
});
document.getElementById("flipBtn").addEventListener("click", () => {
  flipped = !flipped;
  renderBoard();
});
document.getElementById("analyzeBtn").addEventListener("click", analyzeCurrent);
document.getElementById("loadFenBtn").addEventListener("click", () => {
  currentFen = fenInput.value.trim() || START_FEN;
  selectedSq = null;
  analyzeCurrent();
});

analyzeCurrent();
