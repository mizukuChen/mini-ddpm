import {
  IMAGE_PIXELS,
  createLinearSchedule,
  generateSeededGaussianNoise,
  makeDdimTimesteps,
  renderDiffHeatmapToCanvas,
  renderTensorToCanvas,
  runDdimSampling,
} from "./ddim.js";
import { WebGpuOrtRunner } from "./ort_runner.js";
import { runCrossPlatformAlignment } from "./alignment.js";

const runner = new WebGpuOrtRunner();
const schedule = createLinearSchedule();

const state = {
  mode: "conditional",
  digit: 7,
  steps: 20,
  seed: 2026,
  busy: false,
  lastAlignmentReport: null,
};

const els = {
  webgpuBanner: document.getElementById("webgpu-banner"),
  webgpuBadge: document.getElementById("webgpu-badge"),
  webgpuDetail: document.getElementById("webgpu-detail"),
  modeRadios: document.querySelectorAll('input[name="mode"]'),
  digitSection: document.getElementById("digit-section"),
  digitButtons: document.querySelectorAll(".digit-btn"),
  stepButtons: document.querySelectorAll(".step-btn"),
  seedInput: document.getElementById("seed-input"),
  randomSeedBtn: document.getElementById("random-seed-btn"),
  generateBtn: document.getElementById("generate-btn"),
  preloadBtn: document.getElementById("preload-btn"),
  outputCanvas: document.getElementById("output-canvas"),
  previewX0Canvas: document.getElementById("preview-x0-canvas"),
  statusText: document.getElementById("status-text"),
  progressBar: document.getElementById("progress-bar"),
  progressLabel: document.getElementById("progress-label"),
  metricModelState: document.getElementById("metric-model-state"),
  metricFirstLoad: document.getElementById("metric-first-load"),
  metricGenTime: document.getElementById("metric-gen-time"),
  metricStepTime: document.getElementById("metric-step-time"),
  timestepsPreview: document.getElementById("timesteps-preview"),
  historyBody: document.getElementById("history-body"),
  runAlignBtn: document.getElementById("run-align-btn"),
  exportAlignBtn: document.getElementById("export-align-btn"),
  alignStatus: document.getElementById("align-status"),
  alignSingleBody: document.getElementById("align-single-body"),
  alignFullBody: document.getElementById("align-full-body"),
  alignVisualGrid: document.getElementById("align-visual-grid"),
};

function fmtMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "—";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s (${ms.toFixed(0)} ms)`;
  return `${ms.toFixed(1)} ms`;
}

function fmtSci(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return val.toExponential(3);
}

function setBusy(busy) {
  state.busy = busy;
  const disable = busy || !runner.webgpuStatus.available;
  els.generateBtn.disabled = disable;
  els.preloadBtn.disabled = disable;
  els.runAlignBtn.disabled = disable;
}

function updateTimestepsPreview() {
  const seq = makeDdimTimesteps(state.steps);
  const preview =
    seq.length <= 12
      ? seq.join(", ")
      : `${seq.slice(0, 6).join(", ")}, ..., ${seq.slice(-4).join(", ")}`;
  els.timestepsPreview.textContent = `0-indexed (${seq.length} 步): [${preview}]`;
}

function updateModelMetrics(mode) {
  const stats = runner.loadStats[mode];
  const label = mode === "conditional" ? "条件 U-Net (EMA)" : "无条件 U-Net (EMA)";
  if (!stats) {
    els.metricModelState.textContent = `${label} · 未加载`;
    els.metricFirstLoad.textContent = "尚未加载";
  } else {
    els.metricModelState.textContent = `${label} · 已就绪 (${stats.sizeMB} MB)`;
    els.metricFirstLoad.textContent = `${fmtMs(stats.totalLoadMs)} (下载 ${stats.fetchMs.toFixed(0)} ms + 编译 ${stats.initMs.toFixed(0)} ms)`;
  }
}

function appendHistoryRow(entry) {
  const emptyRow = els.historyBody.querySelector(".empty-row");
  if (emptyRow) emptyRow.remove();

  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td>${entry.mode === "conditional" ? `条件 (数字 ${entry.digit})` : "无条件"}</td>
    <td>${entry.steps}</td>
    <td><code>${entry.seed}</code></td>
    <td>${entry.fromCache ? "已缓存" : fmtMs(entry.loadMs)}</td>
    <td><strong>${fmtMs(entry.genMs)}</strong></td>
    <td>${(entry.genMs / entry.steps).toFixed(1)} ms</td>
  `;
  els.historyBody.prepend(tr);
}

async function handlePreload() {
  if (state.busy || !runner.webgpuStatus.available) return;
  setBusy(true);
  try {
    const res = await runner.ensureSession(state.mode, (msg) => {
      els.statusText.textContent = msg;
    });
    updateModelMetrics(state.mode);
    els.statusText.textContent = res.fromCache
      ? "模型已缓存在 WebGPU 会话中。"
      : `首次加载完成，耗时 ${fmtMs(res.stats.totalLoadMs)}。`;
  } catch (err) {
    els.statusText.textContent = `加载失败：${err?.message || String(err)}`;
    console.error(err);
  } finally {
    setBusy(false);
  }
}

async function handleGenerate() {
  if (state.busy || !runner.webgpuStatus.available) return;
  const parsedSeed = Number.parseInt(els.seedInput.value, 10);
  state.seed = Number.isFinite(parsedSeed) ? parsedSeed : 2026;
  els.seedInput.value = String(state.seed);

  setBusy(true);
  els.progressBar.style.width = "0%";
  els.progressLabel.textContent = `0 / ${state.steps}`;

  try {
    const loadRes = await runner.ensureSession(state.mode, (msg) => {
      els.statusText.textContent = msg;
    });
    updateModelMetrics(state.mode);

    const timesteps = makeDdimTimesteps(state.steps);
    const xT = generateSeededGaussianNoise(IMAGE_PIXELS, state.seed);
    renderTensorToCanvas(els.outputCanvas, xT);
    renderTensorToCanvas(els.previewX0Canvas, xT);

    els.statusText.textContent = `正在使用 WebGPU 执行 DDIM 采样（${state.steps} 步, η=0）...`;

    const clipX0 = state.mode === "unconditional";
    const { x0, totalMs } = await runDdimSampling({
      predictNoise: (x, tCurr, label, batchSize) =>
        runner.runStep(state.mode, x, tCurr, label, batchSize),
      xT,
      batchSize: 1,
      timesteps,
      schedule,
      label: state.mode === "conditional" ? state.digit : null,
      clipX0,
      onProgress: ({ step, totalSteps, tCurr, currentX, predX0 }) => {
        const pct = Math.round((step / totalSteps) * 100);
        els.progressBar.style.width = `${pct}%`;
        els.progressLabel.textContent = `${step} / ${totalSteps} (t=${tCurr})`;
        renderTensorToCanvas(els.outputCanvas, currentX);
        renderTensorToCanvas(els.previewX0Canvas, predX0);
      },
    });

    renderTensorToCanvas(els.outputCanvas, x0);
    renderTensorToCanvas(els.previewX0Canvas, x0);

    els.metricGenTime.textContent = fmtMs(totalMs);
    els.metricStepTime.textContent = `${(totalMs / state.steps).toFixed(1)} ms / 步`;
    els.statusText.textContent = `生成完成！模式：${
      state.mode === "conditional" ? `条件 (数字 ${state.digit})` : "无条件"
    }，${state.steps} 步，种子 ${state.seed}，生成耗时 ${fmtMs(totalMs)}。`;

    appendHistoryRow({
      mode: state.mode,
      digit: state.digit,
      steps: state.steps,
      seed: state.seed,
      fromCache: loadRes.fromCache,
      loadMs: loadRes.stats.totalLoadMs,
      genMs: totalMs,
    });
  } catch (err) {
    els.statusText.textContent = `生成失败：${err?.message || String(err)}`;
    console.error(err);
  } finally {
    setBusy(false);
  }
}

function renderAlignmentResults(report) {
  // Single-step table
  els.alignSingleBody.innerHTML = "";
  for (const mode of ["unconditional", "conditional"]) {
    const item = report.singleStep[mode];
    const m = item.webgpuVsPytorch;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${mode === "conditional" ? `条件 U-Net (y=${item.label})` : "无条件 U-Net"}</td>
      <td>${item.t}</td>
      <td><code>${fmtSci(m.mae)}</code></td>
      <td><code>${fmtSci(m.maxAbsErr)}</code></td>
      <td><code>${fmtSci(m.rmse)}</code></td>
      <td>${item.elapsedMs.toFixed(1)} ms</td>
    `;
    els.alignSingleBody.appendChild(tr);
  }

  // Full DDIM table + visual cards
  els.alignFullBody.innerHTML = "";
  els.alignVisualGrid.innerHTML = "";

  for (const [key, item] of Object.entries(report.fullDdim)) {
    const m = item.webgpuVsPytorch;
    const title =
      item.mode === "conditional"
        ? `条件 (y=${item.label}) · ${item.steps} 步`
        : `无条件 · ${item.steps} 步`;

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${title}</td>
      <td><code>${fmtSci(m.mae)}</code></td>
      <td><code>${fmtSci(m.maxAbsErr)}</code></td>
      <td>${m.maxPixelDiffU8} / 255 (${m.exactMatchPixels}/${m.totalPixels} 完全一致)</td>
      <td>${fmtMs(item.elapsedMs)} (${item.msPerStep.toFixed(1)} ms/步)</td>
    `;
    els.alignFullBody.appendChild(tr);

    const card = document.createElement("div");
    card.className = "align-card";
    card.innerHTML = `
      <div class="align-card-title">${title}</div>
      <div class="align-canvas-row">
        <div class="align-canvas-box">
          <canvas class="pixel-canvas small-canvas" data-role="ref"></canvas>
          <span>Python (PyTorch)</span>
        </div>
        <div class="align-canvas-box">
          <canvas class="pixel-canvas small-canvas" data-role="web"></canvas>
          <span>WebGPU (JS)</span>
        </div>
        <div class="align-canvas-box">
          <canvas class="pixel-canvas small-canvas" data-role="diff"></canvas>
          <span>|差值| ×2000</span>
        </div>
      </div>
      <div class="align-card-meta">
        MAE: <code>${fmtSci(m.mae)}</code> · MaxAE: <code>${fmtSci(m.maxAbsErr)}</code> · 最大像素差: <strong>${m.maxPixelDiffU8}</strong>
      </div>
    `;
    els.alignVisualGrid.appendChild(card);

    renderTensorToCanvas(card.querySelector('[data-role="ref"]'), item.refTensor);
    renderTensorToCanvas(card.querySelector('[data-role="web"]'), item.webTensor);
    renderDiffHeatmapToCanvas(
      card.querySelector('[data-role="diff"]'),
      item.refTensor,
      item.webTensor,
      2000
    );
  }
}

async function handleRunAlignment() {
  if (state.busy || !runner.webgpuStatus.available) return;
  setBusy(true);
  els.exportAlignBtn.disabled = true;
  try {
    const report = await runCrossPlatformAlignment(runner, (msg) => {
      els.alignStatus.textContent = msg;
    });
    updateModelMetrics(state.mode);
    renderAlignmentResults(report);

    // Strip large raw Float32Arrays when saving serializable JSON copy
    const serializable = {
      ...report,
      fullDdim: Object.fromEntries(
        Object.entries(report.fullDdim).map(([k, v]) => {
          const { refTensor, webTensor, ...rest } = v;
          return [k, rest];
        })
      ),
    };
    state.lastAlignmentReport = serializable;
    els.exportAlignBtn.disabled = false;
  } catch (err) {
    els.alignStatus.textContent = `对齐测试失败：${err?.message || String(err)}`;
    console.error(err);
  } finally {
    setBusy(false);
  }
}

function handleExportAlignmentJson() {
  if (!state.lastAlignmentReport) return;
  const blob = new Blob([JSON.stringify(state.lastAlignmentReport, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "webgpu_alignment_report.json";
  a.click();
  URL.revokeObjectURL(url);
}

function bindEvents() {
  els.modeRadios.forEach((radio) => {
    radio.addEventListener("change", () => {
      if (!radio.checked) return;
      state.mode = radio.value;
      els.digitSection.classList.toggle("disabled-section", state.mode !== "conditional");
      updateModelMetrics(state.mode);
    });
  });

  els.digitButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.digit = Number.parseInt(btn.dataset.digit, 10);
      els.digitButtons.forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  els.stepButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.steps = Number.parseInt(btn.dataset.steps, 10);
      els.stepButtons.forEach((b) => b.classList.toggle("active", b === btn));
      updateTimestepsPreview();
    });
  });

  els.randomSeedBtn.addEventListener("click", () => {
    const nextSeed = Math.floor(Math.random() * 1000000);
    state.seed = nextSeed;
    els.seedInput.value = String(nextSeed);
  });

  els.preloadBtn.addEventListener("click", handlePreload);
  els.generateBtn.addEventListener("click", handleGenerate);
  els.runAlignBtn.addEventListener("click", handleRunAlignment);
  els.exportAlignBtn.addEventListener("click", handleExportAlignmentJson);
}

async function init() {
  bindEvents();
  updateTimestepsPreview();
  updateModelMetrics(state.mode);

  // Render initial seeded noise preview on canvas
  const initNoise = generateSeededGaussianNoise(IMAGE_PIXELS, state.seed);
  renderTensorToCanvas(els.outputCanvas, initNoise);
  renderTensorToCanvas(els.previewX0Canvas, initNoise);

  const status = await runner.checkWebGpu();
  if (status.available) {
    els.webgpuBanner.classList.remove("banner-error");
    els.webgpuBanner.classList.add("banner-ok");
    els.webgpuBadge.textContent = "WebGPU 可用";
    const info = status.adapterInfo;
    const desc = [info?.vendor, info?.architecture, info?.device, info?.description]
      .filter(Boolean)
      .join(" · ");
    els.webgpuDetail.textContent = desc
      ? `已检测到 WebGPU 适配器：${desc}`
      : "已检测到 WebGPU 适配器，可直接执行浏览器内 GPU 推理。";
    setBusy(false);
  } else {
    els.webgpuBanner.classList.remove("banner-ok");
    els.webgpuBanner.classList.add("banner-error");
    els.webgpuBadge.textContent = "WebGPU 不可用";
    els.webgpuDetail.textContent = status.reason;
    els.statusText.textContent = "WebGPU 未启用，已禁用推理按钮。请按上方提示检查浏览器与环境。";
    setBusy(true);
  }
}

init();

