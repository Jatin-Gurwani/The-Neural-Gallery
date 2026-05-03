/**
 * The Neural Gallery — CNN Interactive Kernel Explorer
 * =====================================================
 * Real-time sliding kernel convolution with Canvas API.
 */

(function () {
  "use strict";

  // ─── State ──────────────────────────────────────────────────────────
  const state = {
    inputSize: 8,
    kernelSize: 3,
    stride: 1,
    padding: 0,
    speed: 5,
    running: false,
    animFrameId: null,
    currentRow: 0,
    currentCol: 0,
    outputData: [],
    inputData: [],
    kernel: [],
    customImage: null,
  };

  // ─── Kernels ────────────────────────────────────────────────────────
  const KERNELS = {
    edge_h:   [[-1,-1,-1],[ 0, 0, 0],[ 1, 1, 1]],
    edge_v:   [[-1, 0, 1],[-1, 0, 1],[-1, 0, 1]],
    sharpen:  [[ 0,-1, 0],[-1, 5,-1],[ 0,-1, 0]],
    blur:     [[1/9,1/9,1/9],[1/9,1/9,1/9],[1/9,1/9,1/9]],
    emboss:   [[-2,-1, 0],[-1, 1, 1],[ 0, 1, 2]],
    identity: [[ 0, 0, 0],[ 0, 1, 0],[ 0, 0, 0]],
  };

  // ─── Canvas Setup ───────────────────────────────────────────────────
  const inputCanvas  = document.getElementById("inputCanvas");
  const kernelCanvas = document.getElementById("kernelCanvas");
  const outputCanvas = document.getElementById("outputCanvas");
  const inputCtx     = inputCanvas.getContext("2d", {willReadFrequently: true});
  const kernelCtx    = kernelCanvas.getContext("2d");
  const outputCtx    = outputCanvas.getContext("2d", {willReadFrequently: true});

  // ─── DOM Elements ──────────────────────────────────────────────────
  const imageSelect  = document.getElementById("imageSelect");
  const imageUpload  = document.getElementById("imageUpload");
  const kernelSelect = document.getElementById("kernelSelect");
  const strideRange  = document.getElementById("strideRange");
  const paddingRange = document.getElementById("paddingRange");
  const speedRange   = document.getElementById("speedRange");
  const strideVal    = document.getElementById("strideVal");
  const paddingVal   = document.getElementById("paddingVal");
  const speedVal     = document.getElementById("speedVal");
  const btnRun       = document.getElementById("btnRun");
  const btnReset     = document.getElementById("btnReset");
  const convMath     = document.getElementById("convMath");
  const infoInput    = document.getElementById("infoInput");
  const infoKernel   = document.getElementById("infoKernel");
  const infoOutput   = document.getElementById("infoOutput");
  const infoOps      = document.getElementById("infoOps");

  // ─── Generate Input Image ──────────────────────────────────────────
  function generateInput() {
    if (state.customImage) {
      // Use loaded custom image
      state.inputSize = 16; // Use higher resolution for real images
      const n = state.inputSize;
      
      const tempCanvas = document.createElement("canvas");
      tempCanvas.width = n;
      tempCanvas.height = n;
      const ctx = tempCanvas.getContext("2d");
      ctx.drawImage(state.customImage, 0, 0, n, n);
      const imgData = ctx.getImageData(0, 0, n, n).data;
      
      state.inputData = [];
      for (let i = 0; i < n; i++) {
        const row = [];
        for (let j = 0; j < n; j++) {
          const idx = (i * n + j) * 4;
          // Convert to grayscale
          const gray = 0.299 * imgData[idx] + 0.587 * imgData[idx+1] + 0.114 * imgData[idx+2];
          row.push(gray);
        }
        state.inputData.push(row);
      }
      return;
    }

    state.inputSize = 8;
    const n = state.inputSize;
    state.inputData = [];
    for (let i = 0; i < n; i++) {
      const row = [];
      for (let j = 0; j < n; j++) {
        // Create a pattern: gradient + diagonal stripes
        const grad = ((i + j) / (2 * n)) * 200 + 30;
        const stripe = ((i + j) % 3 === 0) ? 40 : 0;
        row.push(Math.min(255, Math.floor(grad + stripe)));
      }
      state.inputData.push(row);
    }
  }

  // ─── Pad Input ─────────────────────────────────────────────────────
  function getPaddedInput() {
    const p = state.padding;
    const n = state.inputSize;
    const padded = [];
    const pn = n + 2 * p;
    for (let i = 0; i < pn; i++) {
      const row = [];
      for (let j = 0; j < pn; j++) {
        const si = i - p, sj = j - p;
        if (si >= 0 && si < n && sj >= 0 && sj < n) {
          row.push(state.inputData[si][sj]);
        } else {
          row.push(0);
        }
      }
      padded.push(row);
    }
    return padded;
  }

  // ─── Compute Output Size ───────────────────────────────────────────
  function getOutputSize() {
    return Math.floor((state.inputSize + 2 * state.padding - state.kernelSize) / state.stride) + 1;
  }

  // ─── Draw Grid ─────────────────────────────────────────────────────
  function drawGrid(ctx, data, canvasW, canvasH, highlight) {
    const rows = data.length;
    const cols = data[0].length;
    const cellW = canvasW / cols;
    const cellH = canvasH / rows;

    ctx.clearRect(0, 0, canvasW, canvasH);

    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const v = data[i][j];
        const norm = Math.max(0, Math.min(255, Math.round(v)));

        // Check if this cell is highlighted (kernel overlay)
        let isHighlight = false;
        if (highlight) {
          const { row, col, size } = highlight;
          if (i >= row && i < row + size && j >= col && j < col + size) {
            isHighlight = true;
          }
        }

        const x = j * cellW;
        const y = i * cellH;

        if (isHighlight) {
          ctx.fillStyle = `rgba(59, 130, 246, 0.35)`;
          ctx.fillRect(x, y, cellW, cellH);
          ctx.fillStyle = `rgb(${norm},${norm},${norm})`;
          ctx.globalAlpha = 0.6;
          ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
          ctx.globalAlpha = 1;
          // Blue border for kernel position
          ctx.strokeStyle = "#3b82f6";
          ctx.lineWidth = 2;
          ctx.strokeRect(x + 1, y + 1, cellW - 2, cellH - 2);
        } else {
          ctx.fillStyle = `rgb(${norm},${norm},${norm})`;
          ctx.fillRect(x, y, cellW, cellH);
        }

        // Grid lines
        ctx.strokeStyle = "rgba(255,255,255,0.06)";
        ctx.lineWidth = 0.5;
        ctx.strokeRect(x, y, cellW, cellH);

        // Cell value text
        if (cols <= 10) {
          ctx.fillStyle = norm > 128 ? "#111" : "#ddd";
          ctx.font = `${Math.min(12, cellW * 0.3)}px 'JetBrains Mono', monospace`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(Math.round(v).toString(), x + cellW / 2, y + cellH / 2);
        }
      }
    }

    // Outer kernel highlight border
    if (highlight) {
      const { row, col, size } = highlight;
      ctx.strokeStyle = "#3b82f6";
      ctx.lineWidth = 3;
      ctx.shadowColor = "#3b82f6";
      ctx.shadowBlur = 12;
      ctx.strokeRect(col * cellW, row * cellH, size * cellW, size * cellH);
      ctx.shadowBlur = 0;
    }
  }

  // ─── Draw Kernel ───────────────────────────────────────────────────
  function drawKernel() {
    const k = state.kernel;
    const n = k.length;
    const cW = kernelCanvas.width;
    const cH = kernelCanvas.height;
    const cellW = cW / n;
    const cellH = cH / n;

    kernelCtx.clearRect(0, 0, cW, cH);

    // Find min/max for color mapping
    let min = Infinity, max = -Infinity;
    for (const row of k) for (const v of row) { min = Math.min(min, v); max = Math.max(max, v); }
    const range = max - min || 1;

    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const v = k[i][j];
        const t = (v - min) / range;
        const x = j * cellW;
        const y = i * cellH;

        // Color: negative=red, zero=dark, positive=blue
        if (v < 0) {
          const a = Math.abs(v) / Math.max(Math.abs(min), 1);
          kernelCtx.fillStyle = `rgba(239, 68, 68, ${0.3 + 0.7 * a})`;
        } else if (v > 0) {
          const a = v / Math.max(max, 1);
          kernelCtx.fillStyle = `rgba(59, 130, 246, ${0.3 + 0.7 * a})`;
        } else {
          kernelCtx.fillStyle = "#1a1a1a";
        }
        kernelCtx.fillRect(x + 2, y + 2, cellW - 4, cellH - 4);

        // Border
        kernelCtx.strokeStyle = "rgba(255,255,255,0.1)";
        kernelCtx.lineWidth = 1;
        kernelCtx.strokeRect(x + 2, y + 2, cellW - 4, cellH - 4);

        // Value
        kernelCtx.fillStyle = "#e5e5e5";
        kernelCtx.font = `bold ${Math.min(16, cellW * 0.28)}px 'JetBrains Mono', monospace`;
        kernelCtx.textAlign = "center";
        kernelCtx.textBaseline = "middle";
        kernelCtx.fillText(Number(v.toFixed(2)).toString(), x + cellW / 2, y + cellH / 2);
      }
    }
  }

  // ─── Draw Output (partial — fills in as animation runs) ─────────
  function drawOutput() {
    const outSize = getOutputSize();
    if (outSize <= 0) return;
    const outputDisplay = [];
    for (let i = 0; i < outSize; i++) {
      const row = [];
      for (let j = 0; j < outSize; j++) {
        row.push(state.outputData[i] && state.outputData[i][j] !== undefined ? state.outputData[i][j] : 0);
      }
      outputDisplay.push(row);
    }

    // Highlight current output cell
    const highlight = state.running ? { row: state.currentRow, col: state.currentCol, size: 1 } : null;
    drawGrid(outputCtx, outputDisplay, outputCanvas.width, outputCanvas.height, highlight);
  }

  // ─── Compute Single Convolution Step ───────────────────────────────
  function computeStep(padded, outRow, outCol) {
    const k = state.kernel;
    const kn = state.kernelSize;
    const s = state.stride;
    const iRow = outRow * s;
    const iCol = outCol * s;
    let sum = 0;
    let mathStr = "";

    for (let m = 0; m < kn; m++) {
      for (let n = 0; n < kn; n++) {
        const iv = padded[iRow + m][iCol + n];
        const kv = k[m][n];
        sum += iv * kv;
        if (mathStr) mathStr += " + ";
        mathStr += `${Math.round(iv)}×${Number(kv.toFixed(1))}`;
      }
    }

    return { value: sum, math: mathStr + ` = ${Math.round(sum)}` };
  }

  // ─── Update Info Tiles ─────────────────────────────────────────────
  function updateInfo() {
    const outSize = getOutputSize();
    const paddedSize = state.inputSize + 2 * state.padding;
    infoInput.textContent = `${paddedSize} × ${paddedSize}`;
    infoKernel.textContent = `${state.kernelSize} × ${state.kernelSize}`;
    infoOutput.textContent = outSize > 0 ? `${outSize} × ${outSize}` : "Invalid";
    if (outSize > 0) {
      infoOutput.style.color = "var(--accent-blue)";
    } else {
      infoOutput.style.color = "var(--accent-red)";
    }
  }

  // ─── Animation Loop ────────────────────────────────────────────────
  let lastTime = 0;
  let opCount = 0;

  function animate(timestamp) {
    if (!state.running) return;

    const delay = 800 / state.speed; // ms between steps
    if (timestamp - lastTime < delay) {
      state.animFrameId = requestAnimationFrame(animate);
      return;
    }
    lastTime = timestamp;

    const outSize = getOutputSize();
    if (outSize <= 0) { stopAnimation(); return; }

    const padded = getPaddedInput();
    const { value, math } = computeStep(padded, state.currentRow, state.currentCol);

    // Store result
    if (!state.outputData[state.currentRow]) state.outputData[state.currentRow] = [];
    // Clamp to 0-255 for display
    state.outputData[state.currentRow][state.currentCol] = Math.max(0, Math.min(255, value + 128));
    opCount++;

    // Update math display
    convMath.textContent = math;

    // Redraw input with kernel highlight
    const s = state.stride;
    const iRow = state.currentRow * s;
    const iCol = state.currentCol * s;
    drawGrid(inputCtx, padded, inputCanvas.width, inputCanvas.height, { row: iRow, col: iCol, size: state.kernelSize });

    // Redraw output
    drawOutput();
    infoOps.textContent = opCount.toString();

    // Advance position
    state.currentCol++;
    if (state.currentCol >= outSize) {
      state.currentCol = 0;
      state.currentRow++;
    }
    if (state.currentRow >= outSize) {
      // Done!
      state.running = false;
      btnRun.textContent = "✓ Complete";
      btnRun.disabled = true;
      convMath.textContent = "Convolution complete — all positions computed.";
      // Final redraw without highlight
      drawGrid(inputCtx, padded, inputCanvas.width, inputCanvas.height, null);
      return;
    }

    state.animFrameId = requestAnimationFrame(animate);
  }

  function startAnimation() {
    state.running = true;
    state.currentRow = 0;
    state.currentCol = 0;
    state.outputData = [];
    opCount = 0;
    lastTime = 0;
    btnRun.textContent = "⏸ Running...";
    btnRun.disabled = true;
    state.animFrameId = requestAnimationFrame(animate);
  }

  function stopAnimation() {
    state.running = false;
    if (state.animFrameId) cancelAnimationFrame(state.animFrameId);
  }

  function resetPlayground() {
    stopAnimation();
    state.currentRow = 0;
    state.currentCol = 0;
    state.outputData = [];
    opCount = 0;
    infoOps.textContent = "0";
    convMath.textContent = "";
    btnRun.textContent = "▶ Run Convolution";
    btnRun.disabled = false;

    state.kernel = KERNELS[kernelSelect.value];
    state.stride = parseInt(strideRange.value);
    state.padding = parseInt(paddingRange.value);
    state.speed = parseInt(speedRange.value);
    state.kernelSize = state.kernel.length;

    generateInput();
    updateInfo();

    const padded = getPaddedInput();
    drawGrid(inputCtx, padded, inputCanvas.width, inputCanvas.height, null);
    drawKernel();

    // Clear output
    const outSize = getOutputSize();
    if (outSize > 0) {
      const empty = Array.from({ length: outSize }, () => Array(outSize).fill(0));
      drawGrid(outputCtx, empty, outputCanvas.width, outputCanvas.height, null);
    }
  }

  // ─── Mouse Hover on Input — live kernel preview ────────────────────
  inputCanvas.addEventListener("mousemove", function (e) {
    if (state.running) return;
    const rect = inputCanvas.getBoundingClientRect();
    const padded = getPaddedInput();
    const n = padded.length;
    const cellW = inputCanvas.width / n;
    const cellH = inputCanvas.height / n;
    const mx = (e.clientX - rect.left) * (inputCanvas.width / rect.width);
    const my = (e.clientY - rect.top) * (inputCanvas.height / rect.height);
    const col = Math.floor(mx / cellW);
    const row = Math.floor(my / cellH);

    // Ensure kernel fits
    const kn = state.kernelSize;
    const startRow = Math.min(row, n - kn);
    const startCol = Math.min(col, n - kn);
    if (startRow < 0 || startCol < 0) return;

    drawGrid(inputCtx, padded, inputCanvas.width, inputCanvas.height, { row: startRow, col: startCol, size: kn });

    // Show live math
    const { math } = computeStep(padded, Math.floor(startRow / state.stride), Math.floor(startCol / state.stride));
    convMath.textContent = math;
  });

  inputCanvas.addEventListener("mouseleave", function () {
    if (state.running) return;
    const padded = getPaddedInput();
    drawGrid(inputCtx, padded, inputCanvas.width, inputCanvas.height, null);
    convMath.textContent = "";
  });

  // ─── Event Listeners ──────────────────────────────────────────────
  btnRun.addEventListener("click", startAnimation);
  btnReset.addEventListener("click", resetPlayground);

  imageSelect.addEventListener("change", function () {
    if (this.value === "upload") {
      imageUpload.click();
    } else if (this.value === "gradient") {
      state.customImage = null;
      resetPlayground();
    } else {
      const img = new Image();
      img.onload = () => {
        state.customImage = img;
        resetPlayground();
      };
      img.src = this.value;
    }
  });

  imageUpload.addEventListener("change", function (e) {
    if (e.target.files && e.target.files[0]) {
      const reader = new FileReader();
      reader.onload = function(event) {
        const img = new Image();
        img.onload = () => {
          state.customImage = img;
          // Change selector back to upload text
          resetPlayground();
        };
        img.src = event.target.result;
      };
      reader.readAsDataURL(e.target.files[0]);
    } else {
      imageSelect.value = "gradient";
      state.customImage = null;
      resetPlayground();
    }
  });

  kernelSelect.addEventListener("change", resetPlayground);

  strideRange.addEventListener("input", function () {
    strideVal.textContent = this.value;
    resetPlayground();
  });

  paddingRange.addEventListener("input", function () {
    paddingVal.textContent = this.value;
    resetPlayground();
  });

  speedRange.addEventListener("input", function () {
    speedVal.textContent = this.value;
    state.speed = parseInt(this.value);
  });

  // ─── Init ─────────────────────────────────────────────────────────
  resetPlayground();
})();
