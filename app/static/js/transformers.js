/**
 * The Neural Gallery — Transformer Self-Attention Visualizer
 * ============================================================
 */
(function () {
  "use strict";

  const canvas = document.getElementById("attnCanvas");
  const ctx = canvas.getContext("2d");
  const sentenceInput = document.getElementById("sentenceInput");
  const btnNextStep = document.getElementById("btnNextStep");
  const tooltip = document.getElementById("attnTooltip");

  // Views
  const views = {
    1: document.getElementById("view-tokenization"),
    2: document.getElementById("view-embeddings"),
    3: document.getElementById("view-qkv"),
    4: document.getElementById("view-attention"),
  };

  // Containers
  const tokensContainer = document.getElementById("tokens-container");
  const embeddingsContainer = document.getElementById("embeddings-container");
  const qkvContainer = document.getElementById("qkv-container");

  const COLORS = {
    bg: "#0f0f0f", border: "#2a2a2a", text: "#888", textBright: "#e5e5e5",
    blue: "#3b82f6", green: "#10b981", blueGlow: "rgba(59,130,246,0.6)",
  };

  let state = {
    currentStep: 1,
    tokens: [],
    embeddings: [],
    Q: [], K: [], V: [],
    attentionMatrix: [],
    hoveredToken: -1,
  };

  function updateStepUI() {
    // Update labels
    for (let i = 1; i <= 4; i++) {
      const label = document.getElementById(`step${i}-label`);
      if (i === state.currentStep) {
        label.style.color = "var(--accent-blue)";
        label.style.fontWeight = "bold";
      } else if (i < state.currentStep) {
        label.style.color = "var(--accent-green)";
        label.style.fontWeight = "normal";
      } else {
        label.style.color = "var(--text-muted)";
        label.style.fontWeight = "normal";
      }
      
      // Update views
      if (views[i]) {
        views[i].style.display = (i === state.currentStep) ? (i===4?"flex":"block") : "none";
      }
    }

    if (state.currentStep === 4) {
      btnNextStep.textContent = "Restart ↺";
    } else {
      btnNextStep.textContent = "Next Step ➜";
    }
  }

  function embed(token, pos) {
    const dim = 8;
    const vec = [];
    for (let i = 0; i < dim; i++) {
      let v = 0;
      for (let c = 0; c < token.length; c++) {
        v += Math.sin(token.charCodeAt(c) * (i + 1) * 0.37) * 0.5;
      }
      // Add position embedding
      v += Math.sin(pos / Math.pow(10000, (2 * i) / dim));
      vec.push(v);
    }
    return vec;
  }

  function renderStep1() {
    tokensContainer.innerHTML = state.tokens.map((t, i) => `
      <div style="background:var(--bg-card); border:1px solid var(--accent-blue); padding:10px 16px; border-radius:8px; font-family:var(--font-mono); font-weight:bold; color:var(--text-primary); animation: fadeIn 0.3s ease ${i*0.1}s backwards;">
        ${t}
      </div>
    `).join("");
  }

  function renderStep2() {
    state.embeddings = state.tokens.map((t, i) => embed(t, i));
    
    embeddingsContainer.innerHTML = state.embeddings.map((emb, i) => `
      <div style="display:flex; align-items:center; background:var(--bg-card); border:1px solid var(--border); padding:8px 12px; border-radius:6px; animation: fadeIn 0.3s ease ${i*0.1}s backwards;">
        <span style="font-family:var(--font-mono); font-weight:bold; color:var(--accent-blue); width:80px;">${state.tokens[i]}</span>
        <span style="color:var(--text-muted); margin:0 12px;">→</span>
        <div style="display:flex; gap:4px; flex-wrap:wrap;">
          ${emb.map(v => `<div style="width:24px; height:24px; border-radius:4px; background:rgba(16,185,129,${Math.abs(v)*0.8+0.1}); display:flex; align-items:center; justify-content:center; font-size:0.55rem; color:#fff;" title="${v.toFixed(2)}"></div>`).join("")}
        </div>
      </div>
    `).join("");
  }

  function renderStep3() {
    // Generate mock Q, K, V
    state.Q = state.embeddings.map(e => e.map(v => v * 1.1 + Math.sin(v)));
    state.K = state.embeddings.map(e => e.map(v => v * 0.9 + Math.cos(v)));
    state.V = state.embeddings.map(e => e.map(v => v * 1.0));

    qkvContainer.innerHTML = state.tokens.map((t, i) => `
      <div style="background:var(--bg-card); border:1px solid var(--border); padding:12px; border-radius:6px; margin-bottom:8px; text-align:left; animation: fadeIn 0.3s ease ${i*0.1}s backwards;">
        <div style="font-family:var(--font-mono); font-weight:bold; color:var(--text-primary); margin-bottom:8px;">${t}</div>
        <div style="display:flex; gap:16px;">
          <div style="flex:1;">
            <div style="font-size:0.7rem; color:var(--accent-red); margin-bottom:4px;">Query (Q)</div>
            <div style="display:flex; gap:2px;">${state.Q[i].slice(0,4).map(v => `<div style="height:8px; flex:1; background:rgba(239,68,68,${Math.abs(v)*0.5+0.1});"></div>`).join("")}</div>
          </div>
          <div style="flex:1;">
            <div style="font-size:0.7rem; color:var(--accent-green); margin-bottom:4px;">Key (K)</div>
            <div style="display:flex; gap:2px;">${state.K[i].slice(0,4).map(v => `<div style="height:8px; flex:1; background:rgba(16,185,129,${Math.abs(v)*0.5+0.1});"></div>`).join("")}</div>
          </div>
          <div style="flex:1;">
            <div style="font-size:0.7rem; color:var(--accent-blue); margin-bottom:4px;">Value (V)</div>
            <div style="display:flex; gap:2px;">${state.V[i].slice(0,4).map(v => `<div style="height:8px; flex:1; background:rgba(59,130,246,${Math.abs(v)*0.5+0.1});"></div>`).join("")}</div>
          </div>
        </div>
      </div>
    `).join("");
  }

  function renderStep4() {
    const n = state.tokens.length;
    const dim = 8;
    const sqrtD = Math.sqrt(dim);

    const scores = [];
    for (let i = 0; i < n; i++) {
      const row = [];
      for (let j = 0; j < n; j++) {
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += state.Q[i][d] * state.K[j][d];
        row.push(dot / sqrtD);
      }
      scores.push(row);
    }

    const attention = [];
    for (let i = 0; i < n; i++) {
      const maxS = Math.max(...scores[i]);
      const exps = scores[i].map(s => Math.exp(s - maxS));
      const sumE = exps.reduce((a, b) => a + b, 0);
      attention.push(exps.map(e => e / sumE));
    }
    state.attentionMatrix = attention;
    drawMatrix();
  }

  function processCurrentStep() {
    updateStepUI();
    
    if (state.currentStep === 1) {
      const text = sentenceInput.value.trim();
      if (!text) return;
      state.tokens = text.split(/\s+/);
      renderStep1();
    } else if (state.currentStep === 2) {
      renderStep2();
    } else if (state.currentStep === 3) {
      renderStep3();
    } else if (state.currentStep === 4) {
      renderStep4();
    }
  }

  btnNextStep.addEventListener("click", () => {
    if (state.currentStep >= 4) {
      state.currentStep = 1; // Restart
    } else {
      state.currentStep++;
    }
    processCurrentStep();
  });
  
  sentenceInput.addEventListener("keydown", function (e) {
    if (e.key === "Enter") {
      state.currentStep = 1;
      processCurrentStep();
    }
  });

  // ─── Draw Attention Matrix ───────────────────────────────────────
  function drawMatrix() {
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const n = state.tokens.length;
    if (n === 0) return;

    const pad = 80;
    const cellSize = Math.min((W - pad * 2) / n, (H - pad * 2) / n, 60);
    const gridW = cellSize * n;
    const gridH = cellSize * n;
    const startX = (W - gridW) / 2;
    const startY = pad;

    // Column labels (Keys)
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    for (let j = 0; j < n; j++) {
      const x = startX + j * cellSize + cellSize / 2;
      const isHovered = state.hoveredToken === j;
      ctx.fillStyle = isHovered ? COLORS.blue : COLORS.text;
      ctx.save();
      ctx.translate(x, startY - 12);
      ctx.rotate(-Math.PI / 6);
      ctx.fillText(state.tokens[j], 0, 0);
      ctx.restore();
    }

    // Row labels (Queries)
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i < n; i++) {
      const y = startY + i * cellSize + cellSize / 2;
      const isHovered = state.hoveredToken === i;
      ctx.fillStyle = isHovered ? COLORS.blue : COLORS.text;
      ctx.fillText(state.tokens[i], startX - 12, y);
    }

    // Matrix cells
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const x = startX + j * cellSize;
        const y = startY + i * cellSize;
        const val = state.attentionMatrix[i][j];

        const highlight = state.hoveredToken >= 0 &&
          (i === state.hoveredToken || j === state.hoveredToken);

        const alpha = val * 0.9 + 0.05;
        if (highlight) {
          ctx.fillStyle = `rgba(59,130,246,${alpha})`;
        } else {
          ctx.fillStyle = `rgba(59,130,246,${alpha * 0.6})`;
        }
        ctx.fillRect(x + 1, y + 1, cellSize - 2, cellSize - 2);

        ctx.strokeStyle = highlight ? "rgba(59,130,246,0.4)" : "rgba(255,255,255,0.04)";
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 1, y + 1, cellSize - 2, cellSize - 2);

        if (cellSize > 30) {
          ctx.font = `${Math.min(11, cellSize * 0.22)}px 'JetBrains Mono', monospace`;
          ctx.fillStyle = val > 0.4 ? "#fff" : COLORS.text;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(val.toFixed(2), x + cellSize / 2, y + cellSize / 2);
        }
      }
    }

    ctx.font = "10px 'Inter', sans-serif";
    ctx.fillStyle = COLORS.text;
    ctx.textAlign = "center";
    ctx.fillText("← Keys (being attended to) →", startX + gridW / 2, startY + gridH + 36);

    ctx.save();
    ctx.translate(startX - 60, startY + gridH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("← Queries (attending) →", 0, 0);
    ctx.restore();
  }

  canvas.addEventListener("mousemove", function (e) {
    if(state.currentStep !== 4) return;
    const n = state.tokens.length;
    if (n === 0) return;

    const rect = canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (canvas.width / rect.width);
    const my = (e.clientY - rect.top) * (canvas.height / rect.height);

    const pad = 80;
    const cellSize = Math.min((canvas.width - pad * 2) / n, (canvas.height - pad * 2) / n, 60);
    const gridW = cellSize * n;
    const startX = (canvas.width - gridW) / 2;
    const startY = pad;

    const col = Math.floor((mx - startX) / cellSize);
    const row = Math.floor((my - startY) / cellSize);

    if (row >= 0 && row < n && col >= 0 && col < n) {
      state.hoveredToken = row;
      const scores = state.attentionMatrix[row]
        .map((v, j) => `${state.tokens[j]}: ${v.toFixed(3)}`)
        .join("  |  ");
      tooltip.textContent = `"${state.tokens[row]}" attends to → ${scores}`;
    } else {
      state.hoveredToken = -1;
      tooltip.textContent = "Hover over the matrix to see attention scores";
    }
    drawMatrix();
  });

  canvas.addEventListener("mouseleave", function () {
    if(state.currentStep !== 4) return;
    state.hoveredToken = -1;
    tooltip.textContent = "";
    drawMatrix();
  });

  // ─── Init ─────────────────────────────────────────────────────────
  processCurrentStep();
})();
