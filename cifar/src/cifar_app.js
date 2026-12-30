import {
  CIFAR10_CLASSES,
  LATENT_ELEMS,
  computeErrorStats,
  createLinearSchedule,
  generateSeededGaussianNoise,
  makeDdimTimesteps,
  renderRgbTensorToCanvas,
  runLatentCfgDdim,
} from "./latent_ddim.js";
import { CifarOrtRunner } from "./cifar_ort_runner.js";

const runner = new CifarOrtRunner();
const schedule = createLinearSchedule();

const state = {
  classId: 6, // frog
  cfgScale: 2,
  steps: 20,
  seed: 2026,
  busy: false,
};

const els = {
  backendBanner: document.getElementById("backend-banner"),
  backendBadge: document.getElementById("backend-badge"),
  backendDetail: document.getElementById("backend-detail"),
  classButtons: document.querySelectorAll("#class-grid .digit-btn"),
  cfgButtons: document.querySelectorAll("#cfg-row .cfg-btn"),
  stepButtons: document.querySelectorAll("#step-row .ddim-step-btn"),
  seedInput: document.getElementById("seed-input"),
  randomSeedBtn: document.getElementById("random-seed-btn"),
  generateBtn: document.getElementById("generate-btn"),
  switchGridBtn: document.getElementById("switch-grid-btn"),
  preloadBtn: document.getElementById("preload-btn"),
  outputCanvas: document.getElementById("output-canvas"),
  outputTitle: document.getElementById("output-title"),
  switchGridSection: document.getElementById("switch-grid-section"),
  switchGridContainer: document.getElementById("switch-grid-container"),
  statusText: document.getElementById("status-text"),
  progressBar: document.getElementById("progress-bar"),
  progressLabel: document.getElementById("progress-label"),
  metricModelState: document.getElementById("metric-model-state"),
  metricFirstLoad: document.getElementById("metric-first-load"),
  metricDdimTime: document.getElementById("metric-ddim-time"),
  metricVaeTime: document.getElementById("metric-vae-time"),
  timestepsPreview: document.getElementById("timesteps-preview"),
  historyBody: document.getElementById("history-body"),
  runAlignBtn: document.getElementById("run-align-btn"),
  alignResultBox: document.getElementById("align-result-box"),
};

function fmtMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "—";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s (${ms.toFixed(0)} ms)`;
  return `${ms.toFixed(1)} ms`;
}

function setBusy(busy) {
  state.busy = busy;
  els.generateBtn.disabled = busy;
  els.switchGridBtn.disabled = busy;
  els.preloadBtn.disabled = busy;
  els.runAlignBtn.disabled = busy;
}

function updateTimestepsPreview() {
  const seq = makeDdimTimesteps(state.steps);
  const preview =
    seq.length <= 10
      ? seq.join(", ")
      : `${seq.slice(0, 5).join(", ")}, ..., ${seq.slice(-3).join(", ")}`;
  els.timestepsPreview.textContent = `0-indexed (${seq.length} 步): [${preview}]`;
}

function updateBackendBanner() {
  const st = runner.backendStatus;
  if (st.webgpuAvailable && st.ep === "webgpu") {
    els.backendBanner.className = "banner banner-ok";
    els.backendBadge.textContent = "WebGPU 已就绪";
    const info = st.adapterInfo;
    const hw = info
      ? [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" · ")
      : "默认 GPU 适配器";
    els.backendDetail.textContent = `浏览器内本地 GPU 推理 (${hw})`;
  } else {
    els.backendBanner.className = "banner banner-warn";
    els.backendBadge.textContent = "WASM 兼容模式";
    els.backendDetail.textContent = st.reason || "已切换至 WASM (CPU) 推理模式";
  }
}

function updateModelMetrics() {
  const u = runner.loadStats.unet;
  const v = runner.loadStats.vae;
  if (!u || !v) {
    els.metricModelState.textContent = "未加载";
    els.metricFirstLoad.textContent = "尚未加载";
  } else {
    const totalMb = (parseFloat(u.sizeMB) + parseFloat(v.sizeMB)).toFixed(2);
    const totalMs = u.totalLoadMs + v.totalLoadMs;
    els.metricModelState.textContent = `已就绪 (${totalMb} MB · ${u.ep.toUpperCase()})`;
    els.metricFirstLoad.textContent = fmtMs(totalMs);
  }
}

function appendHistoryRow({ label, cfgScale, steps, seed, totalMs }) {
  const emptyRow = els.historyBody.querySelector(".empty-row");
  if (emptyRow) emptyRow.remove();

  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td>${label}</td>
    <td>s = ${cfgScale}</td>
    <td>${steps} 步</td>
    <td><code>${seed}</code></td>
    <td>${fmtMs(totalMs)}</td>
  `;
  els.historyBody.prepend(tr);
  while (els.historyBody.children.length > 8) {
    els.historyBody.lastElementChild.remove();
  }
}

async function ensureModelsReady() {
  await runner.ensureLoaded((msg) => {
    els.statusText.textContent = msg;
  });
  updateBackendBanner();
  updateModelMetrics();
}

async function handleGenerateSingle() {
  if (state.busy) return;
  setBusy(true);
  try {
    const parsedSeed = Number.parseInt(els.seedInput.value, 10);
    state.seed = Number.isFinite(parsedSeed) ? parsedSeed : 2026;
    await ensureModelsReady();

    const cls = CIFAR10_CLASSES[state.classId];
    const clsLabel = state.cfgScale === 0 ? "无条件 (∅)" : `${cls.zh} (${cls.en})`;
    els.outputTitle.textContent = `${clsLabel} · CFG s=${state.cfgScale} · ${state.steps} 步`;
    els.progressBar.style.width = "0%";
    els.progressLabel.textContent = `0 / ${state.steps}`;
    els.statusText.textContent = `正在生成 ${clsLabel}...`;

    const xT = generateSeededGaussianNoise(LATENT_ELEMS, state.seed);
    const timesteps = makeDdimTimesteps(state.steps);

    const t0 = performance.now();
    const latent = await runLatentCfgDdim({
      runner,
      xT,
      timesteps,
      schedule,
      classId: state.classId,
      cfgScale: state.cfgScale,
      onStep: async ({ stepIndex, totalSteps, t }) => {
        const done = stepIndex + 1;
        els.progressBar.style.width = `${((done / totalSteps) * 100).toFixed(1)}%`;
        els.progressLabel.textContent = `${done} / ${totalSteps}`;
        els.statusText.textContent = `DDIM 去噪中 (t = ${t})...`;
        await new Promise((r) => setTimeout(r, 0));
      },
    });
    const t1 = performance.now();

    els.statusText.textContent = "VAE 解码中 (16×16×4 → 32×32×3)...";
    const imgTensor = await runner.decodeLatent(latent);
    const t2 = performance.now();

    renderRgbTensorToCanvas(imgTensor, els.outputCanvas);
    const ddimMs = t1 - t0;
    const vaeMs = t2 - t1;
    els.metricDdimTime.textContent = fmtMs(ddimMs);
    els.metricVaeTime.textContent = fmtMs(vaeMs);
    els.statusText.textContent = `生成完成：${clsLabel}（总耗时 ${fmtMs(ddimMs + vaeMs)}）`;

    appendHistoryRow({
      label: clsLabel,
      cfgScale: state.cfgScale,
      steps: state.steps,
      seed: state.seed,
      totalMs: ddimMs + vaeMs,
    });
  } catch (err) {
    console.error(err);
    els.statusText.textContent = `出错：${err?.message || String(err)}`;
  } finally {
    setBusy(false);
  }
}

async function handleGenerateSwitchGrid() {
  if (state.busy) return;
  setBusy(true);
  try {
    const parsedSeed = Number.parseInt(els.seedInput.value, 10);
    state.seed = Number.isFinite(parsedSeed) ? parsedSeed : 2026;
    await ensureModelsReady();

    const cfg = state.cfgScale === 0 ? 2 : state.cfgScale;
    const xT = generateSeededGaussianNoise(LATENT_ELEMS, state.seed);
    const timesteps = makeDdimTimesteps(state.steps);

    els.switchGridSection.hidden = false;
    els.switchGridContainer.innerHTML = "";

    const cells = CIFAR10_CLASSES.map((c) => {
      const div = document.createElement("div");
      div.className = "switch-cell";
      const cvs = document.createElement("canvas");
      cvs.width = 32;
      cvs.height = 32;
      const lbl = document.createElement("span");
      lbl.textContent = `${c.id} ${c.zh}`;
      div.appendChild(cvs);
      div.appendChild(lbl);
      els.switchGridContainer.appendChild(div);
      return { cls: c, canvas: cvs };
    });

    const tStart = performance.now();
    for (let idx = 0; idx < cells.length; idx++) {
      const { cls, canvas } = cells[idx];
      els.statusText.textContent = `固定噪声 10 类切换 (${idx + 1}/10): ${cls.zh} (${cls.en}), CFG s=${cfg}...`;
      els.progressBar.style.width = `${(((idx + 1) / 10) * 100).toFixed(1)}%`;
      els.progressLabel.textContent = `${idx + 1} / 10 类`;

      const latent = await runLatentCfgDdim({
        runner,
        xT,
        timesteps,
        schedule,
        classId: cls.id,
        cfgScale: cfg,
      });
      const img = await runner.decodeLatent(latent);
      renderRgbTensorToCanvas(img, canvas);
      await new Promise((r) => setTimeout(r, 0));
    }
    const totalMs = performance.now() - tStart;
    els.statusText.textContent = `10 类切换网格完成（seed=${state.seed}, CFG s=${cfg}, ${state.steps} 步, 总耗时 ${fmtMs(totalMs)}）`;
  } catch (err) {
    console.error(err);
    els.statusText.textContent = `出错：${err?.message || String(err)}`;
  } finally {
    setBusy(false);
  }
}

async function handleRunAlignment() {
  if (state.busy) return;
  setBusy(true);
  els.alignResultBox.hidden = false;
  els.alignResultBox.textContent = "正在加载模型并运行 20 步 DDIM (frog, CFG s=2) 跨端数值对齐测试...";
  try {
    await ensureModelsReady();
    const manifestResp = await fetch("./alignment/alignment_manifest.json");
    const manifest = await manifestResp.json();
    const [xTBuf, refBuf] = await Promise.all([
      fetch(`./${manifest.x_T.file}`).then((r) => r.arrayBuffer()),
      fetch(`./${manifest.ref_cfg2_y6_ddim20.file}`).then((r) => r.arrayBuffer()),
    ]);
    const xT = new Float32Array(xTBuf);
    const refImg = new Float32Array(refBuf);
    const timesteps = makeDdimTimesteps(20);

    const t0 = performance.now();
    const latent = await runLatentCfgDdim({
      runner,
      xT,
      timesteps,
      schedule,
      classId: 6,
      cfgScale: 2.0,
    });
    const actualImg = await runner.decodeLatent(latent);
    const elapsed = performance.now() - t0;

    renderRgbTensorToCanvas(actualImg, els.outputCanvas);
    els.outputTitle.textContent = "对齐基准：青蛙 (frog) · CFG s=2 · 20 步";

    const stats = computeErrorStats(actualImg, refImg);
    els.alignResultBox.innerHTML = `
      <strong>PyTorch vs 浏览器 (${runner.backendStatus.ep.toUpperCase()}) 端到端对齐结果（20 步 DDIM + CFG s=2 + VAE 解码）：</strong><br/>
      MAE = <code>${stats.mae.toExponential(3)}</code> ·
      MaxAE = <code>${stats.maxAe.toExponential(3)}</code> ·
      RMSE = <code>${stats.rmse.toExponential(3)}</code> ·
      耗时 = ${fmtMs(elapsed)}
    `;
    els.statusText.textContent = "跨端对齐校验完成。";
  } catch (err) {
    console.error(err);
    els.alignResultBox.textContent = `对齐测试失败：${err?.message || String(err)}`;
  } finally {
    setBusy(false);
  }
}

function bindEvents() {
  els.classButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = Number.parseInt(btn.dataset.classId, 10);
      if (!Number.isFinite(id)) return;
      els.classButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.classId = id;
    });
  });

  els.cfgButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const cfg = Number.parseFloat(btn.dataset.cfg);
      if (!Number.isFinite(cfg)) return;
      els.cfgButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.cfgScale = cfg;
    });
  });

  els.stepButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const steps = Number.parseInt(btn.dataset.steps, 10);
      if (!Number.isFinite(steps)) return;
      els.stepButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.steps = steps;
      updateTimestepsPreview();
    });
  });

  els.randomSeedBtn.addEventListener("click", () => {
    const s = Math.floor(Math.random() * 1_000_000);
    els.seedInput.value = String(s);
    state.seed = s;
  });

  els.preloadBtn.addEventListener("click", async () => {
    if (state.busy) return;
    setBusy(true);
    try {
      await ensureModelsReady();
      els.statusText.textContent = "模型已下载并初始化完成，可以开始生成。";
    } catch (err) {
      els.statusText.textContent = `加载失败：${err?.message || String(err)}`;
    } finally {
      setBusy(false);
    }
  });

  els.generateBtn.addEventListener("click", handleGenerateSingle);
  els.switchGridBtn.addEventListener("click", handleGenerateSwitchGrid);
  els.runAlignBtn.addEventListener("click", handleRunAlignment);
}

async function init() {
  bindEvents();
  updateTimestepsPreview();
  updateModelMetrics();
  await runner.detectBackend();
  updateBackendBanner();
}

init();
