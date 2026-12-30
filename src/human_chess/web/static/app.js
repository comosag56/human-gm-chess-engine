(() => {
  "use strict";

  const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  const FILES = "abcdefgh";
  const LINE_COLORS = ["#32a874", "#5098e6", "#db9a3f"];
  const PIECE_VALUES = { p: 1, n: 3, b: 3, r: 5, q: 9 };
  const START_COUNTS = { p: 8, n: 2, b: 2, r: 2, q: 1 };

  const SAMPLE_PGNS = {
    carlsen: `[Event "World Chess Championship 2021"]
[Site "Dubai UAE"]
[Date "2021.12.03"]
[Round "6"]
[White "Magnus Carlsen"]
[Black "Ian Nepomniachtchi"]
[WhiteElo "2856"]
[BlackElo "2782"]
[Result "1-0"]

1. d4 Nf6 2. Nf3 d5 3. g3 e6 4. Bg2 Be7 5. O-O O-O 6. b3 c5 7. dxc5 Bxc5 8. c4 dxc4 9. Qc2 Qe7 10. Nbd2 Nc6 11. Nxc4 e5 12. Bb2 e4 13. Ng5 Bf5 14. Bxf6 Qxf6 15. Nxe4 Qe7 16. e3 Rad8 17. Rad1 Rxd1 18. Rxd1 Nb4 19. Qb1 Re8 20. Ncd2 h5 21. h4 Bb6 22. a3 Nd5 23. Qd3 Nf6 24. Nxf6+ Qxf6 25. Qd5 Bg4 26. Nf3 Rd8 1-0`,
    kasparov: `[Event "Hoogovens 1999"]
[Site "Wijk aan Zee NED"]
[Date "1999.01.20"]
[Round "4"]
[White "Garry Kasparov"]
[Black "Veselin Topalov"]
[WhiteElo "2812"]
[BlackElo "2700"]
[Result "1-0"]

1. e4 d6 2. d4 Nf6 3. Nc3 g6 4. Be3 Bg7 5. Qd2 c6 6. f3 b5 7. Nge2 Nbd7 8. Bh6 Bxh6 9. Qxh6 Bb7 10. a3 e5 11. O-O-O Qe7 12. Kb1 a6 13. Nc1 O-O-O 14. Nb3 exd4 15. Rxd4 c5 16. Rd1 Nb6 17. g3 Kb8 18. Na5 Ba8 19. Bh3 d5 20. Qf4+ Ka7 21. Rhe1 d4 22. Nd5 Nbxd5 23. exd5 Qd6 24. Rxd4 cxd4 25. Re7+ Kb6 26. Qxd4+ Kxa5 27. b4+ Ka4 28. Qc3 Qxd5 29. Ra7 Bb7 30. Rxb7 Qc4 31. Qxf6 Kxa3 32. Qxa6+ Kxb4 33. c3+ Kxc3 34. Qa1+ Kd2 35. Qb2+ Kd1 36. Bf1 Rd2 37. Rd7 Rxd7 38. Bxc4 bxc4 39. Qxh8 1-0`,
  };

  // --- Board Helpers ---
  function fenToGrid(fen) {
    const grid = Array.from({ length: 8 }, () => Array(8).fill(""));
    const rows = fen.split(" ")[0].split("/");
    for (let r = 0; r < 8; r++) {
      let c = 0;
      for (const ch of rows[r]) {
        if (ch >= "1" && ch <= "8") c += Number(ch);
        else grid[r][c++] = ch;
      }
    }
    return grid;
  }

  function gridToFenPiecePart(grid) {
    const rows = [];
    for (let r = 0; r < 8; r++) {
      let empty = 0;
      let s = "";
      for (let c = 0; c < 8; c++) {
        if (!grid[r][c]) empty++;
        else { if (empty) { s += empty; empty = 0; } s += grid[r][c]; }
      }
      if (empty) s += empty;
      rows.push(s);
    }
    return rows.join("/");
  }

  function sqToRC(sq) { return { r: 8 - Number(sq[1]), c: FILES.indexOf(sq[0]) }; }
  function rcToSq(r, c) { return FILES[c] + String(8 - r); }

  function applyUciToState(prev, uci) {
    const grid = prev.grid.map((row) => row.slice());
    const from = sqToRC(uci.slice(0, 2));
    const to = sqToRC(uci.slice(2, 4));
    const promo = uci.length > 4 ? uci[4] : "";
    const piece = grid[from.r][from.c];
    const isWhite = piece === piece.toUpperCase();
    const target = grid[to.r][to.c];

    let captured = Boolean(target);
    let castle = false;

    if (piece.toLowerCase() === "p" && from.c !== to.c && !target) {
      grid[from.r][to.c] = "";
      captured = true;
    }

    grid[from.r][from.c] = "";
    grid[to.r][to.c] = promo ? (isWhite ? promo.toUpperCase() : promo.toLowerCase()) : piece;

    if (piece.toLowerCase() === "k" && Math.abs(to.c - from.c) === 2) {
      castle = true;
      if (to.c === 6) { grid[from.r][5] = grid[from.r][7]; grid[from.r][7] = ""; }
      else if (to.c === 2) { grid[from.r][3] = grid[from.r][0]; grid[from.r][0] = ""; }
    }

    const parts = prev.fen.split(" ");
    let rights = parts[2] || "-";
    const dropRight = (ch) => { rights = rights.replace(ch, ""); };
    if (piece === "K") { dropRight("K"); dropRight("Q"); }
    if (piece === "k") { dropRight("k"); dropRight("q"); }
    if (uci.slice(0, 2) === "h1" || uci.slice(2, 4) === "h1") dropRight("K");
    if (uci.slice(0, 2) === "a1" || uci.slice(2, 4) === "a1") dropRight("Q");
    if (uci.slice(0, 2) === "h8" || uci.slice(2, 4) === "h8") dropRight("k");
    if (uci.slice(0, 2) === "a8" || uci.slice(2, 4) === "a8") dropRight("q");
    if (!rights) rights = "-";

    let ep = "-";
    if (piece.toLowerCase() === "p" && Math.abs(to.r - from.r) === 2) {
      ep = rcToSq((from.r + to.r) / 2, from.c);
    }

    const nextTurn = isWhite ? "b" : "w";
    const half = (piece.toLowerCase() === "p" || captured) ? 0 : (Number(parts[4] || 0) + 1);
    const full = isWhite ? Number(parts[5] || 1) : (Number(parts[5] || 1) + 1);
    const fen = `${gridToFenPiecePart(grid)} ${nextTurn} ${rights} ${ep} ${half} ${full}`;
    return { fen, grid, lastMove: uci, captured, castle };
  }

  function pieceImgSrc(code) {
    const color = code === code.toUpperCase() ? "w" : "b";
    return `/static/pieces/${color}${code.toUpperCase()}.svg`;
  }

  function computeCaptures(grid) {
    const cur = { w: { p: 0, n: 0, b: 0, r: 0, q: 0 }, b: { p: 0, n: 0, b: 0, r: 0, q: 0 } };
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const ch = grid[r][c];
        if (!ch || ch.toLowerCase() === "k") continue;
        if (ch === ch.toUpperCase()) cur.w[ch.toLowerCase()]++;
        else cur.b[ch.toLowerCase()]++;
      }
    }
    const whiteCaptured = [];
    const blackCaptured = [];
    let wMat = 0, bMat = 0;
    for (const k of ["q", "r", "b", "n", "p"]) {
      wMat += cur.w[k] * PIECE_VALUES[k];
      bMat += cur.b[k] * PIECE_VALUES[k];
      for (let i = 0; i < Math.max(0, START_COUNTS[k] - cur.b[k]); i++) whiteCaptured.push(k);
      for (let i = 0; i < Math.max(0, START_COUNTS[k] - cur.w[k]); i++) blackCaptured.push(k.toUpperCase());
    }
    return { whiteCaptured, blackCaptured, diff: wMat - bMat };
  }

  function findKing(grid, turnColor) {
    const target = turnColor === "w" ? "K" : "k";
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        if (grid[r][c] === target) return rcToSq(r, c);
      }
    }
    return null;
  }

  function formatClock(seconds) {
    const s = Math.max(0, Math.floor(seconds));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${m}:${String(rem).padStart(2, "0")}`;
  }

  // --- App State ---
  const state = {
    mode: "analyze",          // "analyze" | "play"
    flipped: false,
    showArrows: true,
    hoveredLineIdx: null,
    initialFen: START_FEN,
    movesUci: [],
    movesSan: [],
    positions: [{ fen: START_FEN, grid: fenToGrid(START_FEN), lastMove: null }],
    ply: 0,
    legalMoves: [],
    selectedSq: null,
    inCheck: false,
    whiteScore: 0.5,
    lastAnalysis: null,
    reviewData: null,
    headers: { White: "White", Black: "Black", WhiteElo: "", BlackElo: "", Result: "*" },
    playSide: "white",
    playStyle: "top1",
    gameEnded: false,
    busy: false,
    stockfishAvailable: false,
    autoplayTimer: null,
    analyzeAbort: null,
    parsedGames: [],
    soundMuted: false,
    clockBase: 0,
    clocks: { white: 0, black: 0 },
    clockTimer: null,
  };

  // --- DOM Refs ---
  const $ = (id) => document.getElementById(id);
  const boardStageEl = document.querySelector(".board-stage");
  const modeSwitchEl = $("modeSwitch");
  const boardSquaresEl = $("boardSquares");
  const fxLayerEl = $("fxLayer");
  const boardCoordsEl = $("boardCoords");
  const piecesLayerEl = $("piecesLayer");
  const arrowsLayerEl = $("arrowsLayer");
  const boardFrameEl = $("boardFrame");
  const evalBarEl = $("evalBar");
  const evalFillWhiteEl = $("evalFillWhite");
  const evalScoreTopEl = $("evalScoreTop");
  const evalScoreBottomEl = $("evalScoreBottom");
  const linesContainerEl = $("linesContainer");
  const sfStripEl = $("sfStrip");
  const movesListEl = $("movesList");
  const fenInputEl = $("fenInput");
  const guardrailToggleEl = $("guardrailToggle");
  const statusToastEl = $("statusToast");
  const reviewPanelEl = $("reviewPanel");
  const reviewSummaryEl = $("reviewSummary");
  const evalGraphEl = $("evalGraph");
  const reviewBtnEl = $("reviewBtn");
  const gameOverBannerEl = $("gameOverBanner");
  const gameOverTitleEl = $("gameOverTitle");
  const gameOverSubEl = $("gameOverSub");
  const promoOverlayEl = $("promoOverlay");
  const promoPickerEl = $("promoPicker");
  const newGameModal = $("newGameModal");

  let toastTimer = null;
  function setStatus(msg, persist = false) {
    statusToastEl.textContent = msg;
    if (toastTimer) clearTimeout(toastTimer);
    if (!persist && msg) {
      toastTimer = setTimeout(() => { statusToastEl.textContent = ""; }, 3200);
    }
  }

  function currentPos() { return state.positions[state.ply]; }
  function turnOf(fen) { return fen.split(" ")[1] || "w"; }
  function isUsersTurn() {
    if (state.mode !== "play") return true;
    const t = turnOf(currentPos().fen);
    return (t === "w" && state.playSide === "white") || (t === "b" && state.playSide === "black");
  }

  function visualRC(r, c) {
    return { vr: state.flipped ? 7 - r : r, vc: state.flipped ? 7 - c : c };
  }
  function sqCenter(sq) {
    const { r, c } = sqToRC(sq);
    const { vr, vc } = visualRC(r, c);
    return { x: vc * 100 + 50, y: vr * 100 + 50 };
  }

  function spawnCaptureRipple(sqName) {
    const { r, c } = sqToRC(sqName);
    const { vr, vc } = visualRC(r, c);
    const ring = document.createElement("div");
    ring.className = "fx-ripple";
    ring.style.left = `${(vc + 0.5) * 12.5}%`;
    ring.style.top = `${(vr + 0.5) * 12.5}%`;
    fxLayerEl.appendChild(ring);
    setTimeout(() => ring.remove(), 500);
  }

  // --- Clocks (Play Mode) ---
  function stopClock() {
    if (state.clockTimer) {
      clearInterval(state.clockTimer);
      state.clockTimer = null;
    }
  }

  function startClock() {
    stopClock();
    if (state.mode !== "play" || state.clockBase <= 0 || state.gameEnded) {
      renderClocks();
      return;
    }
    state.clockTimer = setInterval(() => {
      if (state.gameEnded || state.mode !== "play") {
        stopClock();
        return;
      }
      const turnKey = turnOf(currentPos().fen) === "w" ? "white" : "black";
      state.clocks[turnKey] = Math.max(0, state.clocks[turnKey] - 1);
      renderClocks();
      if (state.clocks[turnKey] === 0) {
        stopClock();
        const winner = turnKey === "white" ? "Black" : "White";
        showGameOver(`${winner} wins on time`, "Ready to review every move.");
        ChessAudio.playGameOver();
      }
    }, 1000);
    renderClocks();
  }

  function renderClocks() {
    const show = state.mode === "play" && state.clockBase > 0;
    const topClock = $("topClock");
    const botClock = $("bottomClock");
    topClock.hidden = !show;
    botClock.hidden = !show;
    if (!show) return;

    const topKey = state.flipped ? "white" : "black";
    const botKey = state.flipped ? "black" : "white";
    const turnKey = turnOf(currentPos().fen) === "w" ? "white" : "black";

    topClock.textContent = formatClock(state.clocks[topKey]);
    botClock.textContent = formatClock(state.clocks[botKey]);
    topClock.className = `clock-chip ${turnKey === topKey && !state.gameEnded ? "running" : ""} ${state.clocks[topKey] <= 30 ? "low" : ""}`;
    botClock.className = `clock-chip ${turnKey === botKey && !state.gameEnded ? "running" : ""} ${state.clocks[botKey] <= 30 ? "low" : ""}`;
  }

  // --- Mode Sync (CRITICAL: Zero hints/arrows/eval in Play mode!) ---
  function syncModeUI() {
    const isPlay = state.mode === "play";
    boardStageEl.classList.toggle("play-mode", isPlay);
    modeSwitchEl.classList.toggle("is-play", isPlay);
    $("tabPlay").classList.toggle("active", isPlay);
    $("tabPlay").setAttribute("aria-selected", String(isPlay));
    $("tabAnalyze").classList.toggle("active", !isPlay);
    $("tabAnalyze").setAttribute("aria-selected", String(!isPlay));

    $("matchPanel").hidden = !isPlay;
    $("analysisPanel").hidden = isPlay;
    $("fenQuickBar").hidden = isPlay;
    $("reviewBtn").hidden = isPlay;
    $("subtabImport").hidden = isPlay;
    $("openNewGameBtn").hidden = isPlay && !state.gameEnded;
    $("navGroup").hidden = isPlay;
    $("btnResign").hidden = !(isPlay && !state.gameEnded);

    if (isPlay) {
      reviewPanelEl.hidden = true;
      arrowsLayerEl.innerHTML = "";
      $("matchStyleTag").textContent = state.playStyle === "weighted" ? "Varied" : "Classical";
      updateTurnIndicator();
    } else {
      stopClock();
      $("topThinking").hidden = true;
      $("bottomThinking").hidden = true;
      if (state.reviewData) reviewPanelEl.hidden = false;
    }
    renderClocks();
  }

  function updateTurnIndicator() {
    if (state.mode !== "play") return;
    const mine = isUsersTurn();
    const dot = $("turnDot");
    const label = $("turnLabel");
    if (state.gameEnded) {
      dot.className = "turn-dot";
      label.textContent = "Match finished";
    } else if (state.busy) {
      dot.className = "turn-dot waiting";
      label.textContent = "Grandmaster AI is thinking…";
    } else if (mine) {
      dot.className = "turn-dot";
      label.textContent = "Your move";
    } else {
      dot.className = "turn-dot waiting";
      label.textContent = "Waiting for reply…";
    }

    const topIsEngine = (state.flipped && state.playSide === "black") || (!state.flipped && state.playSide === "white");
    $("topThinking").hidden = !(state.busy && topIsEngine);
    $("bottomThinking").hidden = !(state.busy && !topIsEngine);
  }

  function showGameOver(title, subtitle) {
    resetResignBtn();
    state.gameEnded = true;
    stopClock();
    gameOverTitleEl.textContent = title;
    gameOverSubEl.textContent = subtitle || "";
    gameOverBannerEl.hidden = false;
    $("btnResign").hidden = true;
    $("openNewGameBtn").hidden = false;
    updateTurnIndicator();
  }

  // --- Board Setup ---
  const squareEls = [];
  const hitBtns = [];
  function initBoardGrid() {
    boardSquaresEl.innerHTML = "";
    squareEls.length = 0;
    hitBtns.length = 0;
    for (let i = 0; i < 64; i++) {
      const sq = document.createElement("div");
      sq.className = "sq";
      boardSquaresEl.appendChild(sq);
      squareEls.push(sq);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "hit-sq";
      btn.dataset.vidx = String(i);
      btn.addEventListener("click", () => onHitSquareClick(i));
      piecesLayerEl.appendChild(btn);
      hitBtns.push(btn);
    }
  }

  function renderCoords() {
    boardCoordsEl.innerHTML = "";
    for (let i = 0; i < 8; i++) {
      const rankLabel = state.flipped ? String(i + 1) : String(8 - i);
      const fileLabel = state.flipped ? FILES[7 - i] : FILES[i];

      const rEl = document.createElement("span");
      rEl.className = `coord-rank ${i % 2 === 0 ? "coord-on-light" : "coord-on-dark"}`;
      rEl.style.top = `calc(${i * 12.5}% + 3px)`;
      rEl.textContent = rankLabel;
      boardCoordsEl.appendChild(rEl);

      const fEl = document.createElement("span");
      fEl.className = `coord-file ${i % 2 === 0 ? "coord-on-dark" : "coord-on-light"}`;
      fEl.style.right = `calc(${(7 - i) * 12.5}% + 4px)`;
      fEl.textContent = fileLabel;
      boardCoordsEl.appendChild(fEl);
    }
  }

  function renderSquaresAndPlayers() {
    const pos = currentPos();
    const grid = pos.grid;
    const turnColor = turnOf(pos.fen);
    const lastFrom = pos.lastMove ? pos.lastMove.slice(0, 2) : null;
    const lastTo = pos.lastMove ? pos.lastMove.slice(2, 4) : null;
    const checkedSq = state.inCheck ? findKing(grid, turnColor) : null;

    const legalTargets = new Set();
    if (state.selectedSq) {
      for (const m of state.legalMoves) {
        if (m.startsWith(state.selectedSq)) legalTargets.add(m.slice(2, 4));
      }
    }

    for (let vr = 0; vr < 8; vr++) {
      for (let vc = 0; vc < 8; vc++) {
        const r = state.flipped ? 7 - vr : vr;
        const c = state.flipped ? 7 - vc : vc;
        const sqName = rcToSq(r, c);
        const idx = vr * 8 + vc;
        let cls = `sq ${(r + c) % 2 === 0 ? "light" : "dark"}`;
        if (sqName === lastFrom || sqName === lastTo) cls += " last-move";
        if (sqName === state.selectedSq) cls += " selected";
        if (sqName === checkedSq) cls += " in-check";
        if (legalTargets.has(sqName)) cls += grid[r][c] ? " legal-capture" : " legal-dot";
        squareEls[idx].className = cls;

        const btn = hitBtns[idx];
        btn.style.left = `${vc * 12.5}%`;
        btn.style.top = `${vr * 12.5}%`;
        btn.dataset.sq = sqName;
        btn.setAttribute("aria-label", grid[r][c] ? `${sqName} ${grid[r][c]}` : sqName);
      }
    }

    const topIsWhite = state.flipped;
    $("topPlayerName").textContent = topIsWhite ? (state.headers.White || "White") : (state.headers.Black || "Black");
    $("bottomPlayerName").textContent = topIsWhite ? (state.headers.Black || "Black") : (state.headers.White || "White");
    $("topPlayerElo").textContent = (topIsWhite ? state.headers.WhiteElo : state.headers.BlackElo) || "";
    $("bottomPlayerElo").textContent = (topIsWhite ? state.headers.BlackElo : state.headers.WhiteElo) || "";

    const topActive = (turnColor === "w" && topIsWhite) || (turnColor === "b" && !topIsWhite);
    $("topAvatar").className = `avatar-badge ${topIsWhite ? "avatar-white" : ""} ${topActive && !state.gameEnded ? "active-turn" : ""}`;
    $("bottomAvatar").className = `avatar-badge ${topIsWhite ? "" : "avatar-white"} ${!topActive && !state.gameEnded ? "active-turn" : ""}`;

    const cap = computeCaptures(grid);
    renderCaptures("topCaptures", topIsWhite ? cap.whiteCaptured : cap.blackCaptured, topIsWhite ? cap.diff : -cap.diff);
    renderCaptures("bottomCaptures", topIsWhite ? cap.blackCaptured : cap.whiteCaptured, topIsWhite ? -cap.diff : cap.diff);

    fenInputEl.value = pos.fen;
    $("btnUndo").disabled = state.ply === 0 || state.busy || state.gameEnded;
    $("btnStart").disabled = state.ply === 0;
    $("btnPrev").disabled = state.ply === 0;
    $("btnNext").disabled = state.ply >= state.movesUci.length;
    $("btnEnd").disabled = state.ply >= state.movesUci.length;
    reviewBtnEl.disabled = state.movesUci.length < 2 || state.busy;
    updateTurnIndicator();
  }

  function renderCaptures(elId, list, diff) {
    const el = $(elId);
    el.innerHTML = "";
    for (const p of list) {
      const img = document.createElement("img");
      img.src = pieceImgSrc(p);
      img.alt = "";
      el.appendChild(img);
    }
    if (diff > 0) {
      const span = document.createElement("span");
      span.className = "mat-diff";
      span.textContent = `+${diff}`;
      el.appendChild(span);
    }
  }

  // --- Piece Layer with GPU Slide + Landing Pop ---
  function renderPieces(animate = true) {
    piecesLayerEl.querySelectorAll(".piece").forEach((el) => el.remove());
    const pos = currentPos();
    const grid = pos.grid;
    const prevGrid = animate && state.ply > 0 ? state.positions[state.ply - 1].grid : null;
    const lastMove = pos.lastMove;
    const movedFrom = lastMove ? sqToRC(lastMove.slice(0, 2)) : null;
    const movedTo = lastMove ? sqToRC(lastMove.slice(2, 4)) : null;

    if (animate && pos.captured && lastMove) {
      spawnCaptureRipple(lastMove.slice(2, 4));
    }

    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const code = grid[r][c];
        if (!code) continue;
        const sqName = rcToSq(r, c);
        const { vr, vc } = visualRC(r, c);

        const el = document.createElement("div");
        el.className = "piece";
        el.dataset.sq = sqName;
        const img = document.createElement("img");
        img.src = pieceImgSrc(code);
        img.alt = "";
        el.appendChild(img);

        const isLastMoved = prevGrid && movedTo && r === movedTo.r && c === movedTo.c && movedFrom;
        if (isLastMoved) {
          const fromVis = visualRC(movedFrom.r, movedFrom.c);
          el.classList.add("no-anim");
          el.style.transform = `translate(${fromVis.vc * 100}%, ${fromVis.vr * 100}%)`;
          piecesLayerEl.appendChild(el);
          el.getBoundingClientRect();
          el.classList.remove("no-anim");
          el.classList.add("just-landed");
          el.style.transform = `translate(${vc * 100}%, ${vr * 100}%)`;
        } else {
          el.classList.add("no-anim");
          el.style.transform = `translate(${vc * 100}%, ${vr * 100}%)`;
          piecesLayerEl.appendChild(el);
        }

        el.addEventListener("pointerdown", (e) => onPiecePointerDown(e, el, sqName));
      }
    }
  }

  // --- Drag & Drop + Click-to-Move ---
  let dragState = null;
  function onPiecePointerDown(e, el, sqName) {
    if (e.button !== 0 || state.busy || state.gameEnded || !isUsersTurn()) return;
    const hasMovesFrom = state.legalMoves.some((m) => m.startsWith(sqName));
    if (!hasMovesFrom) {
      if (state.selectedSq && state.legalMoves.some((m) => m.startsWith(state.selectedSq + sqName))) {
        tryMakeMove(state.selectedSq, sqName);
      }
      return;
    }
    e.preventDefault();
    const rect = boardFrameEl.getBoundingClientRect();
    state.selectedSq = sqName;
    renderSquaresAndPlayers();

    el.classList.add("dragging");
    el.setPointerCapture(e.pointerId);
    const startX = e.clientX;
    const startY = e.clientY;
    dragState = { el, sqName, rect, moved: false };

    const moveAt = (cx, cy) => {
      const px = cx - rect.left - rect.width / 16;
      const py = cy - rect.top - rect.height / 16;
      el.style.transform = `translate(${px}px, ${py}px)`;
    };

    const onMove = (ev) => {
      if (!dragState) return;
      if (Math.hypot(ev.clientX - startX, ev.clientY - startY) > 6) dragState.moved = true;
      if (dragState.moved) moveAt(ev.clientX, ev.clientY);
    };

    const onUp = (ev) => {
      el.removeEventListener("pointermove", onMove);
      el.removeEventListener("pointerup", onUp);
      el.removeEventListener("pointercancel", onUp);
      if (!dragState) return;
      const ds = dragState;
      dragState = null;
      el.classList.remove("dragging");

      if (!ds.moved) {
        const { r, c } = sqToRC(sqName);
        const { vr, vc } = visualRC(r, c);
        el.style.transform = `translate(${vc * 100}%, ${vr * 100}%)`;
        return;
      }

      const col = Math.floor(((ev.clientX - rect.left) / rect.width) * 8);
      const row = Math.floor(((ev.clientY - rect.top) / rect.height) * 8);
      if (row >= 0 && row < 8 && col >= 0 && col < 8) {
        const destSq = rcToSq(state.flipped ? 7 - row : row, state.flipped ? 7 - col : col);
        if (destSq !== sqName && state.legalMoves.some((m) => m.startsWith(sqName + destSq))) {
          tryMakeMove(sqName, destSq);
          return;
        }
      }
      const { r, c } = sqToRC(sqName);
      const { vr, vc } = visualRC(r, c);
      el.style.transform = `translate(${vc * 100}%, ${vr * 100}%)`;
    };

    el.addEventListener("pointermove", onMove);
    el.addEventListener("pointerup", onUp);
    el.addEventListener("pointercancel", onUp);
  }

  function onHitSquareClick(vidx) {
    if (state.busy || state.gameEnded || !isUsersTurn()) return;
    const sqName = hitBtns[vidx].dataset.sq;
    if (!state.selectedSq) {
      if (state.legalMoves.some((m) => m.startsWith(sqName))) {
        state.selectedSq = sqName;
        renderSquaresAndPlayers();
      }
      return;
    }
    if (sqName === state.selectedSq) {
      state.selectedSq = null;
      renderSquaresAndPlayers();
      return;
    }
    if (state.legalMoves.some((m) => m.startsWith(state.selectedSq + sqName))) {
      tryMakeMove(state.selectedSq, sqName);
    } else if (state.legalMoves.some((m) => m.startsWith(sqName))) {
      state.selectedSq = sqName;
      renderSquaresAndPlayers();
    } else {
      state.selectedSq = null;
      renderSquaresAndPlayers();
    }
  }

  function tryMakeMove(fromSq, toSq) {
    const matches = state.legalMoves.filter((m) => m.startsWith(fromSq + toSq));
    if (!matches.length) return;
    if (matches.some((m) => m.length === 5)) {
      openPromotionPicker(fromSq, toSq, turnOf(currentPos().fen));
      return;
    }
    commitMove(matches[0]);
  }

  function openPromotionPicker(fromSq, toSq, color) {
    promoPickerEl.innerHTML = "";
    for (const p of ["q", "r", "b", "n"]) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "promo-btn";
      btn.setAttribute("aria-label", `Promote to ${p.toUpperCase()}`);
      const img = document.createElement("img");
      img.src = pieceImgSrc(color === "w" ? p.toUpperCase() : p);
      img.alt = "";
      btn.appendChild(img);
      btn.addEventListener("click", () => {
        promoOverlayEl.hidden = true;
        commitMove(fromSq + toSq + p);
      });
      promoPickerEl.appendChild(btn);
    }
    promoOverlayEl.hidden = false;
  }

  async function commitMove(moveUci) {
    state.selectedSq = null;
    stopAutoplay();

    if (state.mode === "play") {
      await playAgainstEngine(moveUci);
      return;
    }

    const baseMoves = state.movesUci.slice(0, state.ply);
    const nextState = applyUciToState(currentPos(), moveUci);
    state.movesUci = [...baseMoves, moveUci];
    state.movesSan = [...state.movesSan.slice(0, state.ply), moveUci];
    state.positions = [...state.positions.slice(0, state.ply + 1), nextState];
    state.ply = state.movesUci.length;
    state.reviewData = null;
    reviewPanelEl.hidden = true;

    const prevTop = state.lastAnalysis?.top_moves?.find((m) => m.move_uci === moveUci);
    if (prevTop) state.movesSan[state.ply - 1] = prevTop.move_san;

    playSoundForState(nextState, false);
    renderPieces(true);
    renderSquaresAndPlayers();
    renderMovesList();
    await analyzeCurrentPosition();
  }

  function playSoundForState(pos, isCheck, isGameOver = false) {
    if (isGameOver) ChessAudio.playGameOver();
    else if (isCheck) ChessAudio.playCheck();
    else if (pos.castle) ChessAudio.playCastle();
    else if (pos.captured) ChessAudio.playCapture();
    else ChessAudio.playMove();
  }

  // --- API Calls ---
  async function analyzeCurrentPosition() {
    if (state.analyzeAbort) state.analyzeAbort.abort();
    const ctrl = new AbortController();
    state.analyzeAbort = ctrl;

    const isPlay = state.mode === "play";
    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          fen: state.initialFen,
          moves: state.movesUci.slice(0, state.ply),
          guardrail: guardrailToggleEl.checked,
          top_k: isPlay ? 1 : 3,
          line_depth: isPlay ? 0 : 5,
        }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        if (err.detail && err.detail.toLowerCase().includes("game over")) {
          if (!isPlay) {
            linesContainerEl.innerHTML = `<p class="empty-hint">Game over — no further moves.</p>`;
            arrowsLayerEl.innerHTML = "";
          }
          state.legalMoves = [];
          renderSquaresAndPlayers();
          return;
        }
        setStatus(err.detail || "Could not load position.");
        return;
      }

      const data = await res.json();
      state.legalMoves = data.legal_moves || [];
      state.inCheck = Boolean(data.in_check);
      state.whiteScore = data.white_score ?? 0.5;
      if (state.positions[state.ply]) state.positions[state.ply].fen = data.fen;

      // In Play mode, NEVER render eval bar, arrows, or top-3 hints!
      if (!isPlay) {
        state.lastAnalysis = data;
        renderEvalBar(state.whiteScore, data.stockfish_cp, data.turn);
        renderLines(data);
        renderArrows(data.top_moves || []);
      } else {
        arrowsLayerEl.innerHTML = "";
      }
      renderSquaresAndPlayers();
    } catch (err) {
      if (err.name !== "AbortError") setStatus("Unable to connect to the server.");
    }
  }

  async function playAgainstEngine(userMoveUci) {
    state.busy = true;
    const prevPos = currentPos();
    const tempUserPos = applyUciToState(prevPos, userMoveUci);

    state.movesUci = [...state.movesUci.slice(0, state.ply), userMoveUci];
    state.movesSan = [...state.movesSan.slice(0, state.ply), userMoveUci];
    state.positions = [...state.positions.slice(0, state.ply + 1), tempUserPos];
    state.ply = state.movesUci.length;
    playSoundForState(tempUserPos, false);
    renderPieces(true);
    renderSquaresAndPlayers();

    try {
      const res = await fetch("/api/play", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fen: state.initialFen,
          moves: state.movesUci.slice(0, -1),
          move_uci: userMoveUci,
          guardrail: guardrailToggleEl.checked,
          top_k: 3,
          line_depth: 0,
          sample_mode: state.playStyle,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        setStatus(err.detail || "Illegal move.");
        return;
      }

      const data = await res.json();
      state.movesSan[state.ply - 1] = data.user_move_san;

      // Brief natural human pause so the reply slide feels crisp and deliberate
      if (data.engine_move_uci) {
        await new Promise((resolve) => setTimeout(resolve, 260));
        const engPos = applyUciToState(tempUserPos, data.engine_move_uci);
        engPos.fen = data.fen;
        state.movesUci.push(data.engine_move_uci);
        state.movesSan.push(data.engine_move_san);
        state.positions.push(engPos);
        state.ply = state.movesUci.length;
        state.inCheck = Boolean(data.in_check);
        playSoundForState(engPos, data.in_check, data.game_over);
      } else {
        state.positions[state.ply].fen = data.fen;
        state.inCheck = Boolean(data.in_check);
        playSoundForState(tempUserPos, data.in_check, data.game_over);
      }

      state.legalMoves = data.legal_moves || [];
      renderPieces(true);
      renderMovesList();

      if (data.game_over) {
        showGameOver(data.game_over_label || `Game over (${data.result})`, "Click Analyze game to review every move.");
      }
    } catch {
      setStatus("Could not reach server.");
    } finally {
      state.busy = false;
      renderSquaresAndPlayers();
      renderClocks();
    }
  }

  async function requestEngineFirstMove() {
    state.busy = true;
    updateTurnIndicator();
    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fen: state.initialFen,
          moves: [],
          guardrail: guardrailToggleEl.checked,
          top_k: 3,
          line_depth: 0,
        }),
      });
      if (!res.ok) return;
      const data = await res.json();
      await new Promise((resolve) => setTimeout(resolve, 280));
      const moveUci = data.selected_move;
      const nextPos = applyUciToState(currentPos(), moveUci);
      state.movesUci = [moveUci];
      state.movesSan = [data.selected_san];
      state.positions.push(nextPos);
      state.ply = 1;
      playSoundForState(nextPos, false);
      renderPieces(true);
      renderMovesList();
      await analyzeCurrentPosition();
    } finally {
      state.busy = false;
      renderSquaresAndPlayers();
      renderClocks();
    }
  }

  // --- Eval Bar, Lines & Animated Arrows (Analyze Mode Only) ---
  function renderEvalBar(whiteScore, stockfishCp, turnStr) {
    const clamped = Math.max(0.03, Math.min(0.97, Number(whiteScore)));
    evalFillWhiteEl.style.transform = `scaleY(${clamped})`;
    evalBarEl.classList.toggle("flipped", state.flipped);

    let label;
    if (stockfishCp !== null && stockfishCp !== undefined) {
      const whiteCp = turnStr === "white" ? stockfishCp : -stockfishCp;
      if (Math.abs(whiteCp) > 90000) label = whiteCp > 0 ? "+M" : "-M";
      else {
        const pawns = (whiteCp / 100).toFixed(1);
        label = whiteCp >= 0 ? `+${pawns}` : `${pawns}`;
      }
    } else {
      const pct = Math.round(whiteScore * 100);
      label = pct >= 50 ? `${pct}%` : `${100 - pct}%`;
    }

    const whiteAhead = whiteScore >= 0.5;
    if (state.flipped) {
      evalScoreTopEl.textContent = whiteAhead ? label : "";
      evalScoreBottomEl.textContent = whiteAhead ? "" : label;
    } else {
      evalScoreTopEl.textContent = whiteAhead ? "" : label;
      evalScoreBottomEl.textContent = whiteAhead ? label : "";
    }
    evalBarEl.setAttribute("aria-label", `Position evaluation: ${Math.round(whiteScore * 100)}% White`);
  }

  function renderLines(data) {
    const moves = data?.top_moves || [];
    if (!moves.length) {
      linesContainerEl.innerHTML = `<p class="empty-hint">No moves available.</p>`;
      return;
    }

    linesContainerEl.innerHTML = "";
    moves.slice(0, 3).forEach((m, i) => {
      const pct = (m.probability * 100).toFixed(1);
      const scale = Math.max(0.03, Math.min(1, m.probability));
      const pvText = (m.pv_san && m.pv_san.length > 1) ? m.pv_san.join(" ") : m.move_san;
      const evalText = (m.white_score !== null && m.white_score !== undefined) ? `${Math.round(m.white_score * 100)}% W` : "";

      const card = document.createElement("button");
      card.type = "button";
      card.className = "line-card";
      card.dataset.rank = String(i + 1);
      card.innerHTML = `
        <div class="line-top">
          <span class="line-rank">#${i + 1}</span>
          <span class="line-san">${m.move_san}</span>
          <span class="line-prob-track"><span class="line-prob-fill" style="background:${LINE_COLORS[i]};transform:scaleX(0)"></span></span>
          <span class="line-prob">${pct}%</span>
          <span class="line-eval">${evalText}</span>
        </div>
        <div class="line-pv">${pvText}</div>
      `;

      const fill = card.querySelector(".line-prob-fill");
      requestAnimationFrame(() => { fill.style.transform = `scaleX(${scale})`; });

      card.addEventListener("mouseenter", () => {
        state.hoveredLineIdx = i;
        renderArrows(moves, false);
      });
      card.addEventListener("mouseleave", () => {
        state.hoveredLineIdx = null;
        renderArrows(moves, false);
      });
      card.addEventListener("click", () => {
        if (state.mode === "analyze" && !state.gameEnded) commitMove(m.move_uci);
      });
      linesContainerEl.appendChild(card);
    });

    // Only show comparison strip if Stockfish actually returned data — zero dev prompts!
    const parts = [];
    if (data.guardrail_triggered) {
      parts.push(`<span class="veto-note">Safety net adjusted move to ${data.selected_san}</span>`);
    }
    if (data.stockfish_best) {
      const cp = data.stockfish_cp !== null ? `${(data.stockfish_cp / 100).toFixed(2)}` : "—";
      parts.push(`Tactical check: ${data.stockfish_best} (${cp})`);
    }
    sfStripEl.innerHTML = parts.join(" · ");
    sfStripEl.hidden = parts.length === 0;
  }

  function renderArrows(topMoves, animate = true) {
    arrowsLayerEl.innerHTML = "";
    if (state.mode === "play" || !state.showArrows || !topMoves || !topMoves.length) return;

    const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
    topMoves.slice(0, 3).forEach((_, idx) => {
      const marker = document.createElementNS("http://www.w3.org/2000/svg", "marker");
      marker.setAttribute("id", `arrowHead${idx}`);
      marker.setAttribute("markerWidth", "3.4");
      marker.setAttribute("markerHeight", "3.4");
      marker.setAttribute("refX", "2.1");
      marker.setAttribute("refY", "1.7");
      marker.setAttribute("orient", "auto");
      const poly = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
      poly.setAttribute("points", "0 0, 3.4 1.7, 0 3.4");
      poly.setAttribute("fill", LINE_COLORS[idx]);
      marker.appendChild(poly);
      defs.appendChild(marker);
    });
    arrowsLayerEl.appendChild(defs);

    for (let idx = Math.min(topMoves.length, 3) - 1; idx >= 0; idx--) {
      const m = topMoves[idx];
      const from = sqCenter(m.move_uci.slice(0, 2));
      const to = sqCenter(m.move_uci.slice(2, 4));
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const len = Math.hypot(dx, dy) || 1;
      const ux = dx / len;
      const uy = dy / len;

      const activeHover = state.hoveredLineIdx === null || state.hoveredLineIdx === idx;
      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      g.setAttribute("class", "arrow-group");
      g.setAttribute("opacity", state.hoveredLineIdx === idx ? "0.96" : activeHover ? (idx === 0 ? "0.86" : idx === 1 ? "0.6" : "0.46") : "0.12");

      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      line.setAttribute("x1", String(from.x + ux * 16));
      line.setAttribute("y1", String(from.y + uy * 16));
      line.setAttribute("x2", String(to.x - ux * 26));
      line.setAttribute("y2", String(to.y - uy * 26));
      line.setAttribute("stroke", LINE_COLORS[idx]);
      line.setAttribute("stroke-width", state.hoveredLineIdx === idx ? "18" : idx === 0 ? "15" : idx === 1 ? "11" : "9");
      line.setAttribute("stroke-linecap", "round");
      line.setAttribute("marker-end", `url(#arrowHead${idx})`);
      if (animate) {
        line.setAttribute("class", "arrow-shaft");
        line.style.animationDelay = `${idx * 65}ms`;
      }
      g.appendChild(line);
      arrowsLayerEl.appendChild(g);
    }
  }

  // --- Move List & Animated Review Graph ---
  function renderMovesList() {
    if (!state.movesSan.length) {
      movesListEl.innerHTML = `<p class="empty-hint">Make a move or import a PGN to track the game.</p>`;
      return;
    }

    const reviewMoves = (state.mode === "analyze" && state.reviewData) ? state.reviewData.moves : [];
    const table = document.createElement("div");
    table.className = "move-table";

    const startTurn = turnOf(state.initialFen);
    let i = 0;
    let moveNum = Number(state.initialFen.split(" ")[5] || 1);

    if (startTurn === "b" && state.movesSan.length > 0) {
      const nEl = document.createElement("div");
      nEl.className = "move-num";
      nEl.textContent = `${moveNum}.`;
      table.appendChild(nEl);
      table.appendChild(document.createElement("div"));
      table.appendChild(makePlyBtn(0, reviewMoves[0]));
      i = 1;
      moveNum++;
    }

    while (i < state.movesSan.length) {
      const nEl = document.createElement("div");
      nEl.className = "move-num";
      nEl.textContent = `${moveNum}.`;
      table.appendChild(nEl);
      table.appendChild(makePlyBtn(i, reviewMoves[i]));
      table.appendChild(i + 1 < state.movesSan.length ? makePlyBtn(i + 1, reviewMoves[i + 1]) : document.createElement("div"));
      i += 2;
      moveNum++;
    }

    movesListEl.innerHTML = "";
    movesListEl.appendChild(table);
    const active = movesListEl.querySelector(".ply-btn.active");
    if (active) active.scrollIntoView({ block: "nearest" });
  }

  function makePlyBtn(moveIdx, rev) {
    const ply = moveIdx + 1;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `ply-btn ${state.ply === ply ? "active" : ""}`;
    const sanSpan = document.createElement("span");
    sanSpan.textContent = state.movesSan[moveIdx];
    btn.appendChild(sanSpan);

    if (rev) {
      const dot = document.createElement("span");
      dot.className = `rank-dot rank-${rev.rank}`;
      dot.title = rev.rank === 1 ? "Top GM move" : rev.rank > 1 ? `Candidate #${rev.rank}` : "Unusual choice";
      btn.appendChild(dot);
    }

    btn.addEventListener("click", () => {
      if (state.mode === "analyze") jumpToPly(ply);
    });
    return btn;
  }

  function renderEvalGraph(animate = false) {
    if (state.mode !== "analyze" || !state.reviewData) {
      reviewPanelEl.hidden = true;
      return;
    }
    reviewPanelEl.hidden = false;
    const { white_scores: scores, summary } = state.reviewData;
    reviewSummaryEl.innerHTML = `
      <span>W <strong>${summary.white_top1_pct}%</strong> / ${summary.white_top3_pct}%</span>
      <span>B <strong>${summary.black_top1_pct}%</strong> / ${summary.black_top3_pct}%</span>
    `;

    const w = 400;
    const h = 96;
    const stepX = scores.length > 1 ? w / (scores.length - 1) : w;
    const pts = scores.map((s, i) => `${(i * stepX).toFixed(1)},${((1 - s) * h).toFixed(1)}`).join(" ");
    const areaPts = `0,${h / 2} ${pts} ${w},${h / 2}`;
    const headX = (state.ply * stepX).toFixed(1);

    evalGraphEl.innerHTML = `
      <rect x="0" y="0" width="${w}" height="${h / 2}" fill="#22201c" />
      <rect x="0" y="${h / 2}" width="${w}" height="${h / 2}" fill="#151311" />
      <line x1="0" y1="${h / 2}" x2="${w}" y2="${h / 2}" stroke="#3e3931" stroke-dasharray="3 3" />
      <polygon class="${animate ? "graph-area" : ""}" points="${areaPts}" fill="rgba(242,237,228,0.18)" />
      <polyline class="${animate ? "graph-line" : ""}" points="${pts}" fill="none" stroke="#f2ede4" stroke-width="2" />
      <line x1="${headX}" y1="0" x2="${headX}" y2="${h}" stroke="#32a874" stroke-width="2" />
    `;
  }

  evalGraphEl.addEventListener("click", (e) => {
    if (!state.reviewData || state.mode !== "analyze") return;
    const rect = evalGraphEl.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    jumpToPly(Math.round(frac * (state.reviewData.white_scores.length - 1)));
  });

  async function runGameReview() {
    if (state.movesUci.length < 1) return;
    reviewBtnEl.disabled = true;
    reviewBtnEl.textContent = "Reviewing…";
    try {
      const res = await fetch("/api/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ initial_fen: state.initialFen, moves_uci: state.movesUci }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        setStatus(err.detail || "Review failed.");
        return;
      }
      state.reviewData = await res.json();
      renderEvalGraph(true);
      renderMovesList();
      setStatus("Review ready — click any move or point on the curve.");
    } finally {
      reviewBtnEl.disabled = state.movesUci.length < 2;
      reviewBtnEl.textContent = "Review game";
    }
  }

  // --- Navigation ---
  function jumpToPly(targetPly) {
    const clamped = Math.max(0, Math.min(state.movesUci.length, targetPly));
    if (clamped === state.ply) return;
    const forward = clamped === state.ply + 1;
    state.ply = clamped;
    state.selectedSq = null;
    if (forward) playSoundForState(currentPos(), false);
    renderPieces(forward);
    renderSquaresAndPlayers();
    renderMovesList();
    if (state.reviewData) renderEvalGraph(false);
    if (!gameOverBannerEl.hidden && state.ply < state.movesUci.length) gameOverBannerEl.hidden = true;
    analyzeCurrentPosition();
  }

  function undoMove() {
    if (state.ply === 0 || state.busy || state.gameEnded) return;
    stopAutoplay();
    const drop = (state.mode === "play" && state.ply >= 2 && isUsersTurn()) ? 2 : 1;
    const target = Math.max(0, state.ply - drop);
    state.ply = target;
    if (state.mode === "play") {
      state.movesUci = state.movesUci.slice(0, target);
      state.movesSan = state.movesSan.slice(0, target);
      state.positions = state.positions.slice(0, target + 1);
    }
    state.selectedSq = null;
    renderPieces(false);
    renderSquaresAndPlayers();
    renderMovesList();
    analyzeCurrentPosition();
  }

  function stopAutoplay() {
    if (state.autoplayTimer) {
      clearInterval(state.autoplayTimer);
      state.autoplayTimer = null;
      $("btnAutoplay").setAttribute("aria-pressed", "false");
      $("autoplayIcon").setAttribute("d", "M8 5v14l11-7z");
    }
  }

  function toggleAutoplay() {
    if (state.mode === "play") return;
    if (state.autoplayTimer) { stopAutoplay(); return; }
    if (state.ply >= state.movesUci.length) return;
    $("btnAutoplay").setAttribute("aria-pressed", "true");
    $("autoplayIcon").setAttribute("d", "M6 19h4V5H6v14zm8-14v14h4V5h-4z");
    state.autoplayTimer = setInterval(() => {
      if (state.ply >= state.movesUci.length) { stopAutoplay(); return; }
      jumpToPly(state.ply + 1);
    }, 850);
  }

  // --- PGN & FEN ---
  function loadParsedGame(game) {
    stopAutoplay();
    state.mode = "analyze";
    state.gameEnded = false;
    gameOverBannerEl.hidden = true;
    state.initialFen = game.initial_fen || START_FEN;
    state.headers = game.headers || { White: "White", Black: "Black" };
    state.movesUci = game.moves_uci || [];
    state.movesSan = game.moves_san || [];
    state.positions = [{ fen: state.initialFen, grid: fenToGrid(state.initialFen), lastMove: null }];
    for (const uci of state.movesUci) {
      state.positions.push(applyUciToState(state.positions[state.positions.length - 1], uci));
    }
    state.ply = 0;
    state.reviewData = null;
    state.selectedSq = null;

    syncModeUI();
    renderPieces(false);
    renderSquaresAndPlayers();
    renderMovesList();
    switchSubtab("moves");
    setStatus(`Loaded ${state.headers.White} vs ${state.headers.Black}.`);
    analyzeCurrentPosition();
  }

  async function importPgnText(pgnText) {
    try {
      const res = await fetch("/api/parse-pgn", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pgn_text: pgnText }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        setStatus(err.detail || "Could not parse PGN.");
        return;
      }
      const data = await res.json();
      state.parsedGames = data.games || [];
      const picker = $("gamePicker");
      if (state.parsedGames.length === 1) {
        picker.hidden = true;
        loadParsedGame(state.parsedGames[0]);
      } else {
        picker.hidden = false;
        picker.innerHTML = "";
        state.parsedGames.forEach((g) => {
          const b = document.createElement("button");
          b.type = "button";
          b.className = "game-option";
          b.textContent = `${g.headers.White} vs ${g.headers.Black} (${g.headers.Result})`;
          b.addEventListener("click", () => loadParsedGame(g));
          picker.appendChild(b);
        });
        setStatus(`Found ${state.parsedGames.length} games — select one to load.`);
      }
    } catch {
      setStatus("Could not reach server to parse PGN.");
    }
  }

  function loadFen(fen) {
    stopAutoplay();
    state.mode = "analyze";
    state.gameEnded = false;
    gameOverBannerEl.hidden = true;
    try {
      const grid = fenToGrid(fen);
      state.initialFen = fen;
      state.headers = { White: "White", Black: "Black", WhiteElo: "", BlackElo: "", Result: "*" };
      state.movesUci = [];
      state.movesSan = [];
      state.positions = [{ fen, grid, lastMove: null }];
      state.ply = 0;
      state.reviewData = null;
      state.selectedSq = null;
      syncModeUI();
      renderPieces(false);
      renderSquaresAndPlayers();
      renderMovesList();
      analyzeCurrentPosition();
    } catch {
      setStatus("Invalid FEN string.");
    }
  }

  function switchSubtab(name) {
    const isMoves = name === "moves";
    $("subtabMoves").classList.toggle("active", isMoves);
    $("subtabMoves").setAttribute("aria-selected", String(isMoves));
    $("subtabImport").classList.toggle("active", !isMoves);
    $("subtabImport").setAttribute("aria-selected", String(!isMoves));
    $("paneMoves").hidden = !isMoves;
    $("paneImport").hidden = isMoves;
  }

  function startNewPlayGame(sideChoice, clockSeconds, styleChoice) {
    resetResignBtn();
    stopAutoplay();
    gameOverBannerEl.hidden = true;
    state.gameEnded = false;
    const side = sideChoice === "random" ? (Math.random() < 0.5 ? "white" : "black") : sideChoice;
    state.playSide = side;
    state.playStyle = styleChoice;
    state.clockBase = Number(clockSeconds);
    state.clocks = { white: state.clockBase, black: state.clockBase };
    state.flipped = side === "black";
    state.initialFen = START_FEN;
    state.headers = side === "white"
      ? { White: "You", Black: "Grandmaster AI", WhiteElo: "", BlackElo: "", Result: "*" }
      : { White: "Grandmaster AI", Black: "You", WhiteElo: "", BlackElo: "", Result: "*" };
    state.movesUci = [];
    state.movesSan = [];
    state.positions = [{ fen: START_FEN, grid: fenToGrid(START_FEN), lastMove: null }];
    state.ply = 0;
    state.reviewData = null;
    state.selectedSq = null;
    state.inCheck = false;
    state.mode = "play";

    syncModeUI();
    switchSubtab("moves");
    renderCoords();
    renderPieces(false);
    renderSquaresAndPlayers();
    renderMovesList();
    startClock();

    if (side === "black") {
      requestEngineFirstMove();
    } else {
      analyzeCurrentPosition();
      setStatus("Good luck — your move as White.");
    }
  }

  function switchToAnalysis() {
    state.mode = "analyze";
    state.gameEnded = false;
    gameOverBannerEl.hidden = true;
    syncModeUI();
    renderMovesList();
    analyzeCurrentPosition();
  }

  // --- Events ---
  $("tabPlay").addEventListener("click", () => {
    if (state.mode === "play") return;
    newGameModal.showModal();
  });
  $("tabAnalyze").addEventListener("click", () => switchToAnalysis());
  $("subtabMoves").addEventListener("click", () => switchSubtab("moves"));
  $("subtabImport").addEventListener("click", () => switchSubtab("import"));

  $("btnStart").addEventListener("click", () => jumpToPly(0));
  $("btnPrev").addEventListener("click", () => jumpToPly(state.ply - 1));
  $("btnNext").addEventListener("click", () => jumpToPly(state.ply + 1));
  $("btnEnd").addEventListener("click", () => jumpToPly(state.movesUci.length));
  $("btnAutoplay").addEventListener("click", toggleAutoplay);
  $("btnUndo").addEventListener("click", undoMove);
  let resignConfirmTimer = null;
  const resetResignBtn = () => {
    if (resignConfirmTimer) { clearTimeout(resignConfirmTimer); resignConfirmTimer = null; }
    const btn = $("btnResign");
    btn.classList.remove("confirming");
    btn.textContent = "Resign";
  };

  $("btnResign").addEventListener("click", () => {
    if (state.mode !== "play" || state.gameEnded) return;
    const btn = $("btnResign");
    if (!btn.classList.contains("confirming")) {
      btn.classList.add("confirming");
      btn.textContent = "Confirm resign?";
      resignConfirmTimer = setTimeout(resetResignBtn, 3200);
      return;
    }
    resetResignBtn();
    const winner = state.playSide === "white" ? "Black" : "White";
    showGameOver(`${winner} wins`, "You resigned.");
    ChessAudio.playGameOver();
  });
  $("btnFlip").addEventListener("click", () => {
    state.flipped = !state.flipped;
    renderCoords();
    renderPieces(false);
    renderSquaresAndPlayers();
    renderClocks();
    if (state.mode === "analyze" && state.lastAnalysis) {
      renderArrows(state.lastAnalysis.top_moves || [], false);
      renderEvalBar(state.whiteScore, state.lastAnalysis.stockfish_cp, state.lastAnalysis.turn);
    }
  });
  $("btnCopyFen").addEventListener("click", () => {
    navigator.clipboard?.writeText(currentPos().fen).then(
      () => setStatus("FEN copied."),
      () => setStatus("Could not copy FEN.")
    );
  });

  $("toggleLinesBtn").addEventListener("click", (e) => {
    state.showArrows = !state.showArrows;
    e.currentTarget.setAttribute("aria-pressed", String(state.showArrows));
    renderArrows(state.lastAnalysis?.top_moves || [], state.showArrows);
  });
  guardrailToggleEl.addEventListener("change", () => analyzeCurrentPosition());
  $("loadFenBtn").addEventListener("click", () => loadFen(fenInputEl.value.trim() || START_FEN));
  $("reviewBtn").addEventListener("click", runGameReview);
  $("bannerReviewBtn").addEventListener("click", () => {
    switchToAnalysis();
    runGameReview();
  });
  $("bannerNewBtn").addEventListener("click", () => newGameModal.showModal());

  $("soundBtn").addEventListener("click", (e) => {
    state.soundMuted = !state.soundMuted;
    ChessAudio.setMuted(state.soundMuted);
    e.currentTarget.setAttribute("aria-pressed", String(!state.soundMuted));
    $("soundWave1").style.display = state.soundMuted ? "none" : "";
    $("soundWave2").style.display = state.soundMuted ? "none" : "";
    e.currentTarget.title = state.soundMuted ? "Sound muted" : "Sound on";
  });
  $("themeSelect").addEventListener("change", (e) => {
    document.documentElement.dataset.boardTheme = e.target.value;
  });

  $("loadPgnBtn").addEventListener("click", () => importPgnText($("pgnTextarea").value));
  $("sampleCarlsenBtn").addEventListener("click", () => { $("pgnTextarea").value = SAMPLE_PGNS.carlsen; importPgnText(SAMPLE_PGNS.carlsen); });
  $("sampleKasparovBtn").addEventListener("click", () => { $("pgnTextarea").value = SAMPLE_PGNS.kasparov; importPgnText(SAMPLE_PGNS.kasparov); });

  const dropzone = $("pgnDropzone");
  const fileInput = $("pgnFileInput");
  $("browsePgnBtn").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) file.text().then((txt) => { $("pgnTextarea").value = txt; importPgnText(txt); });
  });
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag-over"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) file.text().then((txt) => { $("pgnTextarea").value = txt; importPgnText(txt); });
  });

  // New game modal selections
  let chosenSide = "white";
  let chosenClock = 600;
  let chosenStyle = "top1";
  const bindSegGroup = (groupId, attr, setter) => {
    $(groupId).querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setter(btn.dataset[attr]);
        $(groupId).querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });
  };
  bindSegGroup("sideChoices", "side", (v) => { chosenSide = v; });
  bindSegGroup("clockChoices", "clock", (v) => { chosenClock = Number(v); });
  bindSegGroup("styleChoices", "style", (v) => { chosenStyle = v; });

  $("openNewGameBtn").addEventListener("click", () => newGameModal.showModal());
  $("closeModalBtn").addEventListener("click", () => newGameModal.close());
  $("startGameBtn").addEventListener("click", () => {
    newGameModal.close();
    startNewPlayGame(chosenSide, chosenClock, chosenStyle);
  });

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.key.toLowerCase() === "f") { $("btnFlip").click(); return; }
    if (state.mode === "play") return;
    if (e.key === "ArrowLeft") { e.preventDefault(); jumpToPly(state.ply - 1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); jumpToPly(state.ply + 1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); jumpToPly(0); }
    else if (e.key === "ArrowDown") { e.preventDefault(); jumpToPly(state.movesUci.length); }
    else if (e.key === " ") { e.preventDefault(); toggleAutoplay(); }
  });

  // Silently check optional safety-net capability (never display dev strings!)
  fetch("/api/info")
    .then((r) => (r.ok ? r.json() : null))
    .then((info) => {
      if (!info) return;
      state.stockfishAvailable = Boolean(info.stockfish_available);
      $("guardrailWrap").hidden = !state.stockfishAvailable;
    })
    .catch(() => {});

  // Boot
  initBoardGrid();
  syncModeUI();
  renderCoords();
  renderPieces(false);
  renderSquaresAndPlayers();
  renderMovesList();
  analyzeCurrentPosition();
})();
