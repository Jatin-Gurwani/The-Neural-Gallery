/**
 * The Neural Gallery — Diffusion Denoising Canvas
 * =================================================
 */
(function () {
  "use strict";

  const canvas = document.getElementById("diffusionCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const slider = document.getElementById("timestepSlider");
  const sliderVal = document.getElementById("timestepVal");
  const patternSelect = document.getElementById("patternSelect");
  const btnAuto = document.getElementById("btnAutoReverse");
  const btnReset = document.getElementById("btnDiffReset");

  // ─── State ────────────────────────────────────────────────────────
  let state = {
    timestep: 100,
    pattern: "circle",
    autoRunning: false,
    noiseField: null, // pre-generated noise for consistency
  };

  // ─── Generate consistent noise field ─────────────────────────────
  function generateNoise() {
    const data = new Float32Array(W * H);
    for (let i = 0; i < data.length; i++) {
      // Box-Muller for Gaussian noise
      const u1 = Math.random();
      const u2 = Math.random();
      data[i] = Math.sqrt(-2 * Math.log(u1 || 0.001)) * Math.cos(2 * Math.PI * u2);
    }
    state.noiseField = data;
  }

  // ─── Target image generation ─────────────────────────────────────
  function getTargetValue(x, y) {
    const cx = W / 2, cy = H / 2;
    const dx = x - cx, dy = y - cy;
    const dist = Math.sqrt(dx * dx + dy * dy);

    switch (state.pattern) {
      case "circle":
        return dist < 120 ? 220 : 30;
      case "square":
        return Math.abs(dx) < 100 && Math.abs(dy) < 100 ? 220 : 30;
      case "star": {
        const angle = Math.atan2(dy, dx);
        const r = 80 + 40 * Math.cos(5 * angle);
        return dist < r ? 230 : 25;
      }
      case "gradient":
        return Math.floor((x / W) * 200 + (y / H) * 55);
      default:
        return 128;
    }
  }

  // ─── Render at given timestep ────────────────────────────────────
  function render() {
    const t = state.timestep / 100; // 0=clean, 1=noise
    const imageData = ctx.createImageData(W, H);

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const target = getTargetValue(x, y);
        const noise = state.noiseField[idx] * 80; // scale noise
        const pixel = target * (1 - t) + (128 + noise) * t;
        const clamped = Math.max(0, Math.min(255, Math.round(pixel)));

        const p = idx * 4;
        // Add blue tint based on timestep
        const blueTint = t * 0.3;
        imageData.data[p]     = Math.round(clamped * (1 - blueTint * 0.5));
        imageData.data[p + 1] = Math.round(clamped * (1 - blueTint * 0.3));
        imageData.data[p + 2] = Math.min(255, Math.round(clamped * (1 + blueTint * 0.2)));
        imageData.data[p + 3] = 255;
      }
    }

    ctx.putImageData(imageData, 0, 0);

    // Overlay text
    ctx.font = "bold 13px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(59,130,246,0.8)";
    ctx.textAlign = "left";
    ctx.fillText(`T = ${state.timestep}`, 12, 24);
    const label = state.timestep === 0 ? "Clean" :
                  state.timestep >= 95 ? "Pure Noise" :
                  state.timestep > 60 ? "Heavy Noise" :
                  state.timestep > 30 ? "Denoising..." : "Emerging";
    ctx.font = "11px 'Inter', sans-serif";
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.fillText(label, 12, 42);
  }

  // ─── Slider ──────────────────────────────────────────────────────
  slider.addEventListener("input", function () {
    state.timestep = parseInt(this.value);
    const label = state.timestep === 0 ? "Clean Image" :
                  state.timestep >= 95 ? "Pure Noise" : `Step ${state.timestep}`;
    sliderVal.textContent = `${state.timestep} (${label})`;
    render();
  });

  patternSelect.addEventListener("change", function () {
    state.pattern = this.value;
    render();
  });

  // ─── Auto reverse ────────────────────────────────────────────────
  let autoInterval = null;

  btnAuto.addEventListener("click", function () {
    if (state.autoRunning) {
      clearInterval(autoInterval);
      state.autoRunning = false;
      btnAuto.textContent = "▶ Auto Denoise";
      return;
    }
    state.autoRunning = true;
    state.timestep = 100;
    btnAuto.textContent = "⏸ Pause";

    autoInterval = setInterval(() => {
      state.timestep -= 1;
      slider.value = state.timestep;
      const label = state.timestep === 0 ? "Clean Image" :
                    state.timestep >= 95 ? "Pure Noise" : `Step ${state.timestep}`;
      sliderVal.textContent = `${state.timestep} (${label})`;
      render();
      if (state.timestep <= 0) {
        clearInterval(autoInterval);
        state.autoRunning = false;
        btnAuto.textContent = "▶ Auto Denoise";
      }
    }, 60);
  });

  btnReset.addEventListener("click", function () {
    if (autoInterval) clearInterval(autoInterval);
    state.autoRunning = false;
    state.timestep = 100;
    slider.value = 100;
    sliderVal.textContent = "100 (Pure Noise)";
    btnAuto.textContent = "▶ Auto Denoise";
    generateNoise();
    render();
  });

  // ─── Init ─────────────────────────────────────────────────────────
  generateNoise();
  render();
})();
