/**
 * The Neural Gallery — LSTM Gate Simulation
 * ==========================================
 */
(function () {
  "use strict";

  const canvas = document.getElementById("lstmCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;

  const btnPlay = document.getElementById("btnPlay");
  const btnPause = document.getElementById("btnPause");
  const btnStep = document.getElementById("btnStep");
  const btnReset = document.getElementById("btnLstmReset");
  const speedRange = document.getElementById("lstmSpeed");
  const speedVal = document.getElementById("lstmSpeedVal");

  const infoStep = document.getElementById("infoStep");
  const infoCellState = document.getElementById("infoCellState");
  const infoForget = document.getElementById("infoForget");
  const infoInputGate = document.getElementById("infoInputGate");
  const infoOutputGate = document.getElementById("infoOutputGate");

  const COLORS = {
    bg: "#0f0f0f", border: "#2a2a2a", text: "#888", textBright: "#e5e5e5",
    forget: "#ef4444", input: "#10b981", output: "#8b5cf6",
    cell: "#3b82f6", cellDim: "rgba(59,130,246,0.15)",
    packet: "#f59e0b",
  };

  // ─── State ────────────────────────────────────────────────────────
  let state = {
    timeStep: 0,
    cellState: 0,
    hiddenState: 0,
    forgetGate: 0,
    inputGate: 0,
    outputGate: 0,
    candidateCell: 0,
    inputSequence: [0.8, -0.3, 0.5, -0.9, 0.2, 0.7, -0.6, 0.4, -0.1, 0.9],
    playing: false,
    speed: 5,
    packets: [],
    animPhase: 0, // 0=idle, 1=forget, 2=input, 3=output
  };

  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

  // ─── Step through one LSTM timestep ───────────────────────────────
  function step() {
    const x = state.inputSequence[state.timeStep % state.inputSequence.length];
    const h = state.hiddenState;
    const C = state.cellState;

    // Simulated weights (for visualization — not trained)
    state.forgetGate = sigmoid(0.5 * x + 0.3 * h - 0.1);
    state.inputGate = sigmoid(0.7 * x + 0.2 * h + 0.1);
    state.candidateCell = Math.tanh(0.6 * x + 0.4 * h);
    state.cellState = state.forgetGate * C + state.inputGate * state.candidateCell;
    state.outputGate = sigmoid(0.4 * x + 0.5 * h + 0.2);
    state.hiddenState = state.outputGate * Math.tanh(state.cellState);
    state.timeStep++;

    updateInfo();
  }

  function updateInfo() {
    infoStep.textContent = state.timeStep;
    infoCellState.textContent = state.cellState.toFixed(3);
    infoForget.textContent = state.forgetGate.toFixed(3);
    infoInputGate.textContent = state.inputGate.toFixed(3);
    infoOutputGate.textContent = state.outputGate.toFixed(3);
  }

  // ─── Drawing ──────────────────────────────────────────────────────
  function drawRoundedRect(x, y, w, h, r, fill, stroke) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
  }

  function drawGate(x, y, label, value, color) {
    const gw = 80, gh = 50;
    const barH = gh * Math.abs(value);
    drawRoundedRect(x, y, gw, gh, 6, "#0a0a0a", color);
    // Fill bar
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.3;
    ctx.fillRect(x + 2, y + gh - barH, gw - 4, barH);
    ctx.globalAlpha = 1;
    // Label
    ctx.font = "bold 11px 'JetBrains Mono', monospace";
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.fillText(label, x + gw / 2, y - 8);
    // Value
    ctx.font = "bold 13px 'JetBrains Mono', monospace";
    ctx.fillStyle = COLORS.textBright;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(value.toFixed(2), x + gw / 2, y + gh / 2);
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);

    const cx = W / 2, cy = H / 2;

    // ─── Cell State Highway ─────────────────────────────────────
    const cellY = cy - 80;
    const cellW = 500;
    const cellX = cx - cellW / 2;

    // Highway line
    ctx.strokeStyle = COLORS.cell;
    ctx.lineWidth = 3;
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(cellX - 40, cellY);
    ctx.lineTo(cellX + cellW + 40, cellY);
    ctx.stroke();

    // Cell state label
    ctx.font = "10px 'Inter', sans-serif";
    ctx.fillStyle = COLORS.text;
    ctx.textAlign = "center";
    ctx.fillText("Cell State (Cₜ)", cx, cellY - 20);

    // Cell state value on highway
    const csWidth = Math.min(200, Math.abs(state.cellState) * 150 + 40);
    const csColor = state.cellState >= 0 ? COLORS.cell : COLORS.forget;
    ctx.fillStyle = csColor;
    ctx.globalAlpha = 0.25;
    drawRoundedRect(cx - csWidth / 2, cellY - 14, csWidth, 28, 6, csColor, null);
    ctx.globalAlpha = 1;
    ctx.font = "bold 14px 'JetBrains Mono', monospace";
    ctx.fillStyle = COLORS.textBright;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(state.cellState.toFixed(3), cx, cellY);

    // ─── Gates ──────────────────────────────────────────────────
    const gateY = cy + 40;
    drawGate(cx - 200, gateY, "Forget (fₜ)", state.forgetGate, COLORS.forget);
    drawGate(cx - 50, gateY, "Input (iₜ)", state.inputGate, COLORS.input);
    drawGate(cx + 100, gateY, "Output (oₜ)", state.outputGate, COLORS.output);

    // ─── Connections from gates to cell state ───────────────────
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    // Forget → cell
    ctx.strokeStyle = COLORS.forget;
    ctx.beginPath(); ctx.moveTo(cx - 160, gateY); ctx.lineTo(cx - 100, cellY + 14); ctx.stroke();
    // Input → cell
    ctx.strokeStyle = COLORS.input;
    ctx.beginPath(); ctx.moveTo(cx - 10, gateY); ctx.lineTo(cx, cellY + 14); ctx.stroke();
    // Output → hidden
    ctx.strokeStyle = COLORS.output;
    ctx.beginPath(); ctx.moveTo(cx + 140, gateY); ctx.lineTo(cx + 200, cellY + 14); ctx.stroke();
    ctx.setLineDash([]);

    // ─── Input ──────────────────────────────────────────────────
    const inputX = 60, inputY = cy + 60;
    drawRoundedRect(inputX, inputY, 90, 44, 8, "#0a0a0a", COLORS.packet);
    ctx.font = "10px 'Inter', sans-serif";
    ctx.fillStyle = COLORS.text;
    ctx.textAlign = "center";
    ctx.fillText("Input (xₜ)", inputX + 45, inputY - 8);
    const xVal = state.inputSequence[state.timeStep % state.inputSequence.length];
    ctx.font = "bold 14px 'JetBrains Mono', monospace";
    ctx.fillStyle = COLORS.packet;
    ctx.fillText(xVal.toFixed(1), inputX + 45, inputY + 22);

    // Arrow from input to gates
    ctx.strokeStyle = COLORS.packet;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(inputX + 90, inputY + 22); ctx.lineTo(cx - 200, gateY + 25); ctx.stroke();
    ctx.setLineDash([]);

    // ─── Hidden State Output ────────────────────────────────────
    const outX = W - 150, outY = cy + 60;
    drawRoundedRect(outX, outY, 90, 44, 8, "#0a0a0a", COLORS.output);
    ctx.font = "10px 'Inter', sans-serif";
    ctx.fillStyle = COLORS.text;
    ctx.textAlign = "center";
    ctx.fillText("Hidden (hₜ)", outX + 45, outY - 8);
    ctx.font = "bold 14px 'JetBrains Mono', monospace";
    ctx.fillStyle = COLORS.output;
    ctx.fillText(state.hiddenState.toFixed(3), outX + 45, outY + 22);

    // ─── Time step indicator ────────────────────────────────────
    const seqY = H - 50;
    ctx.font = "10px 'Inter', sans-serif";
    ctx.fillStyle = COLORS.text;
    ctx.textAlign = "center";
    ctx.fillText("Input Sequence", cx, seqY - 16);
    const seqLen = state.inputSequence.length;
    const dotW = 28;
    const seqStartX = cx - (seqLen * dotW) / 2;
    for (let i = 0; i < seqLen; i++) {
      const dx = seqStartX + i * dotW + dotW / 2;
      const isCurrent = (state.timeStep % seqLen) === i;
      ctx.beginPath();
      ctx.arc(dx, seqY, 8, 0, Math.PI * 2);
      ctx.fillStyle = isCurrent ? COLORS.packet : "#1a1a1a";
      ctx.fill();
      ctx.strokeStyle = isCurrent ? COLORS.packet : COLORS.border;
      ctx.lineWidth = 1;
      ctx.stroke();
      if (isCurrent) {
        ctx.font = "8px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#000";
        ctx.fillText(state.inputSequence[i].toFixed(1), dx, seqY + 1);
      }
    }
  }

  // ─── Animation ────────────────────────────────────────────────────
  let interval = null;

  function play() {
    if (state.playing) return;
    state.playing = true;
    interval = setInterval(() => {
      step();
      draw();
    }, 1200 / state.speed);
  }

  function pause() {
    state.playing = false;
    if (interval) clearInterval(interval);
  }

  function reset() {
    pause();
    state.timeStep = 0;
    state.cellState = 0;
    state.hiddenState = 0;
    state.forgetGate = 0;
    state.inputGate = 0;
    state.outputGate = 0;
    updateInfo();
    draw();
  }

  // ─── Events ───────────────────────────────────────────────────────
  btnPlay.addEventListener("click", play);
  btnPause.addEventListener("click", pause);
  btnStep.addEventListener("click", () => { pause(); step(); draw(); });
  btnReset.addEventListener("click", reset);

  speedRange.addEventListener("input", function () {
    speedVal.textContent = this.value;
    state.speed = parseInt(this.value);
    if (state.playing) { pause(); play(); }
  });

  // ─── Init ─────────────────────────────────────────────────────────
  draw();
})();
