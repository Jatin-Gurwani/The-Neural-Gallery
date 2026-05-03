/**
 * The Neural Gallery — RAG Knowledge Retrieval Map
 * ==================================================
 */
(function () {
  "use strict";

  const canvas = document.getElementById("ragCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const queryInput = document.getElementById("ragQuery");
  const topKRange = document.getElementById("topKRange");
  const topKVal = document.getElementById("topKVal");
  const btnSearch = document.getElementById("btnSearch");
  const ragResult = document.getElementById("ragResult");
  const ragResponseText = document.getElementById("ragResponseText");

  // ─── Simulated Document Chunks ────────────────────────────────────
  const CHUNKS = [
    { id: 0, text: "Neural networks learn by adjusting weights through backpropagation", topic: "training" },
    { id: 1, text: "Gradient descent minimizes the loss function iteratively", topic: "optimization" },
    { id: 2, text: "CNNs use convolutional filters to detect spatial features", topic: "cnn" },
    { id: 3, text: "Transformers use self-attention for parallel sequence processing", topic: "transformers" },
    { id: 4, text: "Overfitting occurs when a model memorizes training data", topic: "training" },
    { id: 5, text: "Dropout randomly disables neurons during training for regularization", topic: "training" },
    { id: 6, text: "Batch normalization stabilizes training by normalizing layer inputs", topic: "optimization" },
    { id: 7, text: "GANs generate data by training a generator against a discriminator", topic: "generative" },
    { id: 8, text: "Diffusion models learn to reverse a noise-adding process", topic: "generative" },
    { id: 9, text: "LSTMs use gates to control information flow in sequences", topic: "rnn" },
    { id: 10, text: "Word embeddings map tokens to dense vector representations", topic: "nlp" },
    { id: 11, text: "Learning rate controls the step size of weight updates", topic: "optimization" },
    { id: 12, text: "Activation functions introduce non-linearity into networks", topic: "foundations" },
    { id: 13, text: "Transfer learning reuses pre-trained models for new tasks", topic: "training" },
    { id: 14, text: "Attention mechanisms weight the importance of input elements", topic: "transformers" },
  ];

  // Give each chunk a random 2D position in "vector space"
  const rng = (seed) => { let s = seed; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; };
  const rand = rng(42);
  const chunkPositions = CHUNKS.map(() => ({
    x: 200 + rand() * (W - 400),
    y: 80 + rand() * (H - 160),
  }));

  // ─── Simulated embedding / similarity ────────────────────────────
  function simpleEmbed(text) {
    const words = text.toLowerCase().split(/\W+/);
    const features = {};
    words.forEach(w => { features[w] = (features[w] || 0) + 1; });
    return features;
  }

  function cosineSim(a, b) {
    const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
    let dot = 0, magA = 0, magB = 0;
    keys.forEach(k => {
      const va = a[k] || 0, vb = b[k] || 0;
      dot += va * vb;
      magA += va * va;
      magB += vb * vb;
    });
    if (magA === 0 || magB === 0) return 0;
    return dot / (Math.sqrt(magA) * Math.sqrt(magB));
  }

  // ─── State ────────────────────────────────────────────────────────
  let state = {
    query: "",
    queryEmbed: {},
    topK: 3,
    results: [], // indices of top matches
    similarities: [],
    animPhase: 0, // 0=idle, 1=vectorizing, 2=searching, 3=retrieving, 4=done
    animProgress: 0,
  };

  // ─── Topic Colors ────────────────────────────────────────────────
  const TOPIC_COLORS = {
    training: "#3b82f6", optimization: "#10b981", cnn: "#f59e0b",
    transformers: "#8b5cf6", generative: "#ef4444", rnn: "#06b6d4",
    nlp: "#ec4899", foundations: "#84cc16",
  };

  // ─── Draw ────────────────────────────────────────────────────────
  function draw() {
    ctx.clearRect(0, 0, W, H);

    // Background label
    ctx.font = "11px 'Inter', sans-serif";
    ctx.fillStyle = "rgba(255,255,255,0.06)";
    ctx.textAlign = "center";
    ctx.fillText("Vector Space", W / 2, H - 16);

    // Draw all chunk dots
    for (let i = 0; i < CHUNKS.length; i++) {
      const { x, y } = chunkPositions[i];
      const isResult = state.results.includes(i);
      const color = TOPIC_COLORS[CHUNKS[i].topic] || "#888";

      // Connection line to query point if result
      if (isResult && state.animPhase >= 3) {
        const sim = state.similarities[i] || 0;
        ctx.strokeStyle = `rgba(59,130,246,${0.3 + sim * 0.5})`;
        ctx.lineWidth = 1 + sim * 2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(80, H / 2);
        ctx.lineTo(x, y);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Dot
      const r = isResult ? 10 : 5;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);

      if (isResult && state.animPhase >= 3) {
        ctx.fillStyle = color;
        ctx.shadowColor = color;
        ctx.shadowBlur = 15;
      } else {
        ctx.fillStyle = `${color}66`;
        ctx.shadowBlur = 0;
      }
      ctx.fill();
      ctx.shadowBlur = 0;

      // Label for results
      if (isResult && state.animPhase >= 3) {
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#e5e5e5";
        ctx.textAlign = "left";
        const label = CHUNKS[i].text.substring(0, 40) + "...";
        ctx.fillText(label, x + 14, y + 4);

        // Similarity badge
        const sim = state.similarities[i] || 0;
        ctx.font = "bold 9px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#10b981";
        ctx.fillText(`sim: ${sim.toFixed(3)}`, x + 14, y + 18);
      }
    }

    // ─── Query Point ────────────────────────────────────────────
    const qx = 80, qy = H / 2;

    if (state.animPhase >= 1) {
      // Query vector representation
      ctx.beginPath();
      ctx.arc(qx, qy, 14, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(59,130,246,0.2)";
      ctx.fill();
      ctx.strokeStyle = "#3b82f6";
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.font = "bold 10px 'JetBrains Mono', monospace";
      ctx.fillStyle = "#3b82f6";
      ctx.textAlign = "center";
      ctx.fillText("Q", qx, qy + 4);

      // Query label
      ctx.font = "10px 'Inter', sans-serif";
      ctx.fillStyle = "#888";
      ctx.textAlign = "left";
      ctx.fillText(`"${state.query}"`, qx - 10, qy - 24);
    }

    // ─── Pipeline stages ─────────────────────────────────────────
    const stages = ["Embed Query", "Search Vectors", "Retrieve Top-K", "Augment & Generate"];
    const stageY = 30;
    ctx.font = "10px 'Inter', sans-serif";
    for (let i = 0; i < stages.length; i++) {
      const sx = 100 + i * 200;
      const active = state.animPhase > i;
      const current = state.animPhase === i + 1;

      ctx.fillStyle = active ? "#3b82f6" : current ? "#f59e0b" : "#333";
      ctx.textAlign = "center";
      ctx.fillText(stages[i], sx, stageY);

      // Step dot
      ctx.beginPath();
      ctx.arc(sx, stageY + 12, 4, 0, Math.PI * 2);
      ctx.fillStyle = active ? "#3b82f6" : "#222";
      ctx.fill();

      // Connector
      if (i < stages.length - 1) {
        ctx.strokeStyle = active ? "#3b82f6" : "#222";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(sx + 20, stageY + 12);
        ctx.lineTo(sx + 180, stageY + 12);
        ctx.stroke();
      }
    }
  }

  // ─── Search Animation ─────────────────────────────────────────────
  function search() {
    const query = queryInput.value.trim();
    if (!query) return;

    state.query = query;
    state.queryEmbed = simpleEmbed(query);
    state.topK = parseInt(topKRange.value);
    state.results = [];
    state.similarities = [];
    state.animPhase = 0;
    ragResult.style.display = "none";

    // Animate through phases
    const phases = [
      () => { state.animPhase = 1; draw(); }, // Embed
      () => {
        state.animPhase = 2; // Search
        // Compute similarities
        const sims = CHUNKS.map((chunk, i) => ({
          index: i,
          sim: cosineSim(state.queryEmbed, simpleEmbed(chunk.text)),
        }));
        sims.sort((a, b) => b.sim - a.sim);
        state.results = sims.slice(0, state.topK).map(s => s.index);
        state.similarities = [];
        sims.forEach(s => { state.similarities[s.index] = s.sim; });
        draw();
      },
      () => { state.animPhase = 3; draw(); }, // Retrieve
      () => {
        state.animPhase = 4;
        draw();
        // Show result
        const retrieved = state.results.map(i => CHUNKS[i].text).join(" | ");
        ragResponseText.innerHTML = `
          <div style="margin-bottom:8px;"><strong style="color:var(--accent-blue);">Retrieved chunks:</strong></div>
          <div style="margin-bottom:12px;font-family:var(--font-mono);font-size:0.8rem;color:var(--text-muted);">${retrieved}</div>
          <div><strong style="color:var(--accent-green);">Generated answer:</strong> Based on the retrieved knowledge, ${state.query.toLowerCase().replace(/\?$/, '')} involves ${state.results.map(i => CHUNKS[i].text.toLowerCase()).join(', and ')}.</div>
        `;
        ragResult.style.display = "block";
      },
    ];

    let i = 0;
    const interval = setInterval(() => {
      if (i >= phases.length) { clearInterval(interval); return; }
      phases[i]();
      i++;
    }, 600);
  }

  // ─── Events ───────────────────────────────────────────────────────
  btnSearch.addEventListener("click", search);
  queryInput.addEventListener("keydown", function (e) { if (e.key === "Enter") search(); });
  topKRange.addEventListener("input", function () { topKVal.textContent = this.value; });

  // ─── Init ─────────────────────────────────────────────────────────
  draw();
})();
