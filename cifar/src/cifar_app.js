import {
  CIFAR10_CLASSES,
  IMG_SIZE,
  LATENT_ELEMS,
  computeErrorStats,
  createCosineSchedule,
  generateSeededGaussianNoise,
  makeDdimTimesteps,
  renderRgbTensorToCanvas,
  runLatentCfgDdim,
} from "./latent_ddim.js";
import { CifarOrtRunner } from "./cifar_ort_runner.js";

const runner = new CifarOrtRunner();
const schedule = createCosineSchedule();
const IMG_ELEMS = 3 * IMG_SIZE * IMG_SIZE;

const state = {
  classId: 7, // horse
  cfgScale: 2.5,
  steps: 50,
  seed: 1024,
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

function parseStrictSeed(rawValue) {
  const trimmed = String(rawValue ?? "").trim();
  if (!/^-?\d+$/.test(trimmed)) {
    throw new Error(`种子格式无效：请输入整数（例如 2026），当前输入 "${trimmed}" 无法解析。`);
  }
  const num = Number(trimmed);
  if (!Number.isSafeInteger(num)) {
    throw new Error(`种子超出安全整数范围：${trimmed}`);
  }
  return num;
}

function setBusy(busy) {
  state.busy = busy;
  els.generateBtn.disabled = busy;
  els.switchGridBtn.disabled = busy;
  els.preloadBtn.disabled = busy;
  els.runAlignBtn.disabled = busy;
  els.randomSeedBtn.disabled = busy;
  els.seedInput.disabled = busy;
  els.classButtons.forEach((b) => {
    b.disabled = busy;
  });
  els.cfgButtons.forEach((b) => {
    b.disabled = busy;
  });
  els.stepButtons.forEach((b) => {
    b.disabled = busy;
  });
}

function syncIdleProgress() {
  if (state.busy) return;
  els.progressBar.style.width = "0%";
  els.progressLabel.textContent = `0 / ${state.steps}`;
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
  await runner.ensureLoaded((info) => {
    const text = typeof info === "string" ? info : info.text;
    els.statusText.textContent = text;
    if (info && typeof info.ratio === "number") {
      const clamped = Math.min(1, Math.max(0, info.ratio));
      els.progressBar.style.width = `${(clamped * 100).toFixed(1)}%`;
      els.progressLabel.textContent = `${Math.round(clamped * 100)}%`;
    }
  });
  updateBackendBanner();
  updateModelMetrics();
}

async function handleGenerateSingle() {
  if (state.busy) return;

  let seed;
  try {
    seed = parseStrictSeed(els.seedInput.value);
  } catch (err) {
    els.statusText.textContent = err.message;
    return;
  }

  // Snapshot all parameters before locking controls
  const snap = {
    classId: state.classId,
    cfgScale: state.cfgScale,
    steps: state.steps,
    seed,
  };
  state.seed = snap.seed;

  setBusy(true);
  try {
    await ensureModelsReady();

    const cls = CIFAR10_CLASSES[snap.classId];
    const clsLabel = snap.cfgScale === 0 ? "无条件 (∅)" : `${cls.zh} (${cls.en})`;
    els.progressBar.style.width = "0%";
    els.progressLabel.textContent = `0 / ${snap.steps}`;
    els.statusText.textContent = `正在生成 ${clsLabel}...`;

    const xT = generateSeededGaussianNoise(LATENT_ELEMS, snap.seed);
    const timesteps = makeDdimTimesteps(snap.steps);

    const t0 = performance.now();
    const latent = await runLatentCfgDdim({
      runner,
      xT,
      timesteps,
      schedule,
      classId: snap.classId,
      cfgScale: snap.cfgScale,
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
    els.outputTitle.textContent = `${clsLabel} · CFG s=${snap.cfgScale} · ${snap.steps} 步`;
    const ddimMs = t1 - t0;
    const vaeMs = t2 - t1;
    els.metricDdimTime.textContent = fmtMs(ddimMs);
    els.metricVaeTime.textContent = fmtMs(vaeMs);
    els.statusText.textContent = `生成完成：${clsLabel}（总耗时 ${fmtMs(ddimMs + vaeMs)}）`;

    appendHistoryRow({
      label: clsLabel,
      cfgScale: snap.cfgScale,
      steps: snap.steps,
      seed: snap.seed,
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

  let seed;
  try {
    seed = parseStrictSeed(els.seedInput.value);
  } catch (err) {
    els.statusText.textContent = err.message;
    return;
  }

  // Snapshot all parameters and preserve cfgScale=0 (unconditional) if chosen
  const snap = {
    cfgScale: state.cfgScale,
    steps: state.steps,
    seed,
  };
  state.seed = snap.seed;

  setBusy(true);
  try {
    await ensureModelsReady();

    const xT = generateSeededGaussianNoise(LATENT_ELEMS, snap.seed);
    const timesteps = makeDdimTimesteps(snap.steps);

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
      els.statusText.textContent = `固定噪声 10 类切换 (${idx + 1}/10): ${cls.zh} (${cls.en}), CFG s=${snap.cfgScale}...`;
      els.progressBar.style.width = `${(((idx + 1) / 10) * 100).toFixed(1)}%`;
      els.progressLabel.textContent = `${idx + 1} / 10 类`;

      const latent = await runLatentCfgDdim({
        runner,
        xT,
        timesteps,
        schedule,
        classId: cls.id,
        cfgScale: snap.cfgScale,
      });
      const img = await runner.decodeLatent(latent);
      renderRgbTensorToCanvas(img, canvas);
      await new Promise((r) => setTimeout(r, 0));
    }
    const totalMs = performance.now() - tStart;
    els.statusText.textContent = `10 类切换网格完成（seed=${snap.seed}, CFG s=${snap.cfgScale}, ${snap.steps} 步, 总耗时 ${fmtMs(totalMs)}）`;
  } catch (err) {
    console.error(err);
    els.statusText.textContent = `出错：${err?.message || String(err)}`;
  } finally {
    setBusy(false);
  }
}

async function fetchFloat32Binary(url, expectedLen) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`参考文件加载失败 (HTTP ${resp.status}): ${url}`);
  }
  const buf = await resp.arrayBuffer();
  if (buf.byteLength !== expectedLen * 4) {
    throw new Error(
      `参考文件字节长度不匹配 (${url}): 期望 ${expectedLen * 4} 字节，实际 ${buf.byteLength} 字节`
    );
  }
  return new Float32Array(buf);
}

async function handleRunAlignment() {
  if (state.busy) return;
  setBusy(true);
  els.alignResultBox.hidden = false;
  els.alignResultBox.textContent = "正在加载模型并运行 20 步 Cosine DDIM (frog, CFG s=2.5) 跨端数值对齐测试...";
  try {
    await ensureModelsReady();
    const manifestResp = await fetch("./alignment/alignment_manifest.json");
    if (!manifestResp.ok) {
      throw new Error(`对齐清单加载失败 (HTTP ${manifestResp.status})`);
    }
    const manifest = await manifestResp.json();
    const [xT, refImg] = await Promise.all([
      fetchFloat32Binary(`./${manifest.x_T.file}`, LATENT_ELEMS),
      fetchFloat32Binary(`./${manifest.ref_cfg25_y6_ddim20.file}`, IMG_ELEMS),
    ]);
    const timesteps = makeDdimTimesteps(20);

    const t0 = performance.now();
    const latent = await runLatentCfgDdim({
      runner,
      xT,
      timesteps,
      schedule,
      classId: 6,
      cfgScale: 2.5,
    });
    const actualImg = await runner.decodeLatent(latent);
    const elapsed = performance.now() - t0;

    if (actualImg.length !== refImg.length) {
      throw new Error(`输出张量长度不匹配: ${actualImg.length} vs ${refImg.length}`);
    }
    const stats = computeErrorStats(actualImg, refImg);
    if (!Number.isFinite(stats.mae) || !Number.isFinite(stats.maxAe) || !Number.isFinite(stats.rmse)) {
      throw new Error("数值对齐计算出现非有限值 (NaN/Infinity)");
    }

    renderRgbTensorToCanvas(actualImg, els.outputCanvas);
    els.outputTitle.textContent = "对齐基准：青蛙 (frog) · CFG s=2.5 · 20 步";
    els.progressBar.style.width = "100%";
    els.progressLabel.textContent = "20 / 20";

    els.alignResultBox.innerHTML = `
      <strong>PyTorch/ORT vs 浏览器 (${runner.backendStatus.ep.toUpperCase()}) 端到端对齐结果（20 步 Cosine DDIM + CFG s=2.5 + VAE 解码）：</strong><br/>
      MAE = <code>${stats.mae.toExponential(3)}</code> ·
      MaxAE = <code>${stats.maxAe.toExponential(3)}</code> ·
      RMSE = <code>${stats.rmse.toExponential(3)}</code> ·
      耗时 = ${fmtMs(elapsed)}
    `;
    els.statusText.textContent = "跨端对齐校验完成。";
  } catch (err) {
    console.error(err);
    els.alignResultBox.textContent = `跨端对齐校验失败：${err?.message || String(err)}`;
    els.statusText.textContent = `对齐校验失败：${err?.message || String(err)}`;
  } finally {
    setBusy(false);
  }
}

function bindEvents() {
  els.classButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.busy) return;
      const id = Number.parseInt(btn.dataset.classId, 10);
      if (!Number.isFinite(id)) return;
      els.classButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.classId = id;
    });
  });

  els.cfgButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.busy) return;
      const cfg = Number.parseFloat(btn.dataset.cfg);
      if (!Number.isFinite(cfg)) return;
      els.cfgButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.cfgScale = cfg;
    });
  });

  els.stepButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.busy) return;
      const steps = Number.parseInt(btn.dataset.steps, 10);
      if (!Number.isFinite(steps)) return;
      els.stepButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.steps = steps;
      updateTimestepsPreview();
      syncIdleProgress();
    });
  });

  els.randomSeedBtn.addEventListener("click", () => {
    if (state.busy) return;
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
  syncIdleProgress();
  updateModelMetrics();
  await runner.detectBackend();
  updateBackendBanner();
}

init();
