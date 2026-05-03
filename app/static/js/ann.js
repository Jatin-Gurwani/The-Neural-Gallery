/**
 * The Neural Gallery — ANN Signal Propagation Visualization
 * ==========================================================
 */
(function () {
  "use strict";

  const canvas = document.getElementById("annCanvas");
  const ctx = canvas.getContext("2d");
  const activationSelect = document.getElementById("activationSelect");
  const hiddenRange = document.getElementById("hiddenNeurons");
  const hiddenVal = document.getElementById("hiddenVal");
  const btnFire = document.getElementById("btnFire");
  const btnRandom = document.getElementById("btnRandomize");

  const COLORS = {
    bg: "#0f0f0f", node: "#1a1a1a", nodeBorder: "#2a2a2a",
    active: "#3b82f6", activeDim: "rgba(59,130,246,0.15)",
    wire: "rgba(255,255,255,0.06)", wireActive: "#3b82f6",
    text: "#888", textBright: "#e5e5e5", green: "#10b981",
  };

  let state = {
    layers: [3, 4, 4, 2],
    weights: [],
    biases: [],
    values: [],
    activation: "relu",
    firing: false,
    fireStep: -1,
    fireProgress: 0,
  };

  // ─── Activation Functions ─────────────────────────────────────────
  function activate(x, fn) {
    switch (fn) {
      case "relu": return Math.max(0, x);
      case "sigmoid": return 1 / (1 + Math.exp(-x));
      case "tanh": return Math.tanh(x);
      default: return x;
    }
  }

  function activateLabel(fn) {
    switch (fn) {
      case "relu": return "max(0, z)";
      case "sigmoid": return "1/(1+e⁻ᶻ)";
      case "tanh": return "tanh(z)";
    }
  }

  // ─── Initialize Weights ───────────────────────────────────────────
  function initWeights() {
    state.weights = [];
    state.biases = [];
    state.values = state.layers.map(n => new Array(n).fill(0));
    // Random input values
    for (let i = 0; i < state.layers[0]; i++) {
      state.values[0][i] = +(Math.random() * 2 - 1).toFixed(2);
    }
    for (let l = 1; l < state.layers.length; l++) {
      const w = [];
      const b = [];
      for (let j = 0; j < state.layers[l]; j++) {
        const wj = [];
        for (let i = 0; i < state.layers[l - 1]; i++) {
          wj.push(+(Math.random() * 2 - 1).toFixed(2));
        }
        w.push(wj);
        b.push(+(Math.random() * 0.5 - 0.25).toFixed(2));
      }
      state.weights.push(w);
      state.biases.push(b);
    }
  }

  // ─── Node Positions ──────────────────────────────────────────────
  function getNodePositions() {
    const W = canvas.width, H = canvas.height;
    const pad = 80;
    const layerCount = state.layers.length;
    const positions = [];
    for (let l = 0; l < layerCount; l++) {
      const x = pad + (l / (layerCount - 1)) * (W - 2 * pad);
      const n = state.layers[l];
      const totalH = n * 50;
      const startY = (H - totalH) / 2 + 25;
      const layer = [];
      for (let i = 0; i < n; i++) {
        layer.push({ x, y: startY + i * 50 });
      }
      positions.push(layer);
    }
    return positions;
  }

  // ─── Draw ─────────────────────────────────────────────────────────
  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const positions = getNodePositions();

    // Draw connections
    for (let l = 1; l < state.layers.length; l++) {
      for (let j = 0; j < state.layers[l]; j++) {
        for (let i = 0; i < state.layers[l - 1]; i++) {
          const from = positions[l - 1][i];
          const to = positions[l][j];
          const w = state.weights[l - 1][j][i];
          const isActive = state.firing && state.fireStep >= l;
          const alpha = Math.min(1, Math.abs(w) * 0.7 + 0.1);

          ctx.beginPath();
          ctx.moveTo(from.x, from.y);
          ctx.lineTo(to.x, to.y);

          if (isActive) {
            ctx.strokeStyle = w >= 0
              ? `rgba(59,130,246,${alpha})`
              : `rgba(239,68,68,${alpha})`;
            ctx.lineWidth = Math.abs(w) * 2 + 0.5;
          } else {
            ctx.strokeStyle = COLORS.wire;
            ctx.lineWidth = 1;
          }
          ctx.stroke();

          // Weight label on active connections
          if (isActive && state.layers[l] <= 6 && state.layers[l-1] <= 6) {
            const mx = (from.x + to.x) / 2;
            const my = (from.y + to.y) / 2;
            ctx.font = "9px 'JetBrains Mono', monospace";
            ctx.fillStyle = COLORS.text;
            ctx.textAlign = "center";
            ctx.fillText(w.toFixed(2), mx, my - 4);
          }
        }
      }
    }

    // Draw nodes
    for (let l = 0; l < state.layers.length; l++) {
      for (let i = 0; i < state.layers[l]; i++) {
        const { x, y } = positions[l][i];
        const val = state.values[l][i];
        const isActive = state.firing && state.fireStep >= l;
        const r = 20;

        // Glow
        if (isActive && val !== 0) {
          ctx.beginPath();
          ctx.arc(x, y, r + 8, 0, Math.PI * 2);
          ctx.fillStyle = COLORS.activeDim;
          ctx.fill();
        }

        // Circle
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = COLORS.node;
        ctx.strokeStyle = isActive ? COLORS.active : COLORS.nodeBorder;
        ctx.lineWidth = isActive ? 2 : 1;
        ctx.fill();
        ctx.stroke();

        // Value
        ctx.font = "bold 11px 'JetBrains Mono', monospace";
        ctx.fillStyle = isActive ? COLORS.textBright : COLORS.text;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(val.toFixed(2), x, y);

        // Math label above node (W·X+b) during firing
        if (isActive && l > 0 && state.fireStep === l) {
          const z = state._rawZ?.[l]?.[i];
          if (z !== undefined) {
            ctx.font = "9px 'JetBrains Mono', monospace";
            ctx.fillStyle = COLORS.green;
            ctx.fillText(`z=${z.toFixed(2)} → ${activateLabel(state.activation)}`, x, y - r - 14);
          }
        }
      }
    }

    // Layer labels
    const labels = ["Input", ...state.layers.slice(1, -1).map((_, i) => `Hidden ${i + 1}`), "Output"];
    ctx.font = "11px 'Inter', sans-serif";
    ctx.fillStyle = COLORS.text;
    ctx.textAlign = "center";
    for (let l = 0; l < state.layers.length; l++) {
      const x = positions[l][0].x;
      ctx.fillText(labels[l], x, canvas.height - 16);
    }
  }

  // ─── Fire Signal ──────────────────────────────────────────────────
  function fireSignal() {
    if (state.firing) return;
    state.firing = true;
    state.fireStep = 0;
    state._rawZ = [null];

    // Reset values; keep inputs
    for (let l = 1; l < state.layers.length; l++) {
      state.values[l] = new Array(state.layers[l]).fill(0);
    }

    draw();

    let step = 1;
    const interval = setInterval(() => {
      if (step >= state.layers.length) {
        clearInterval(interval);
        state.firing = true; // keep active for display
        draw();
        return;
      }
      // Forward pass for this layer
      const rawZ = [];
      for (let j = 0; j < state.layers[step]; j++) {
        let z = state.biases[step - 1][j];
        for (let i = 0; i < state.layers[step - 1]; i++) {
          z += state.values[step - 1][i] * state.weights[step - 1][j][i];
        }
        rawZ.push(z);
        state.values[step][j] = +activate(z, state.activation).toFixed(3);
      }
      state._rawZ.push(rawZ);
      state.fireStep = step;
      draw();
      step++;
    }, 700);
  }

  // ─── Events ───────────────────────────────────────────────────────
  btnFire.addEventListener("click", () => {
    state.firing = false;
    state.fireStep = -1;
    // Re-randomize inputs
    for (let i = 0; i < state.layers[0]; i++) {
      state.values[0][i] = +(Math.random() * 2 - 1).toFixed(2);
    }
    draw();
    setTimeout(fireSignal, 100);
  });

  btnRandom.addEventListener("click", () => {
    state.firing = false;
    state.fireStep = -1;
    initWeights();
    draw();
  });

  activationSelect.addEventListener("change", () => {
    state.activation = activationSelect.value;
    state.firing = false;
    state.fireStep = -1;
    draw();
  });

  hiddenRange.addEventListener("input", function () {
    hiddenVal.textContent = this.value;
    const n = parseInt(this.value);
    state.layers = [3, n, n, 2];
    state.firing = false;
    state.fireStep = -1;
    initWeights();
    draw();
  });

  // ─── Init ─────────────────────────────────────────────────────────
  initWeights();
  draw();
})();
