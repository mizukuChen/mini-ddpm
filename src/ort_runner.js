/**
 * ONNX Runtime Web (WebGPU) session manager for Mini-DDPM models.
 * Handles WebGPU capability detection, model downloading + session creation
 * timing, and single-step U-Net inference.
 */

const MODEL_PATHS = {
  unconditional: "./models/unet_uncond.onnx",
  conditional: "./models/unet_cond.onnx",
};

const ORT_WASM_CDN =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

export class WebGpuOrtRunner {
  constructor() {
    this.sessions = {
      unconditional: null,
      conditional: null,
    };
    this.loadStats = {
      unconditional: null,
      conditional: null,
    };
    this.webgpuStatus = {
      available: false,
      reason: "尚未检测",
      adapterInfo: null,
    };
  }

  /**
   * Check whether WebGPU is available and can acquire a GPU adapter.
   */
  async checkWebGpu() {
    if (typeof window === "undefined") {
      this.webgpuStatus = {
        available: false,
        reason: "非浏览器运行环境。",
        adapterInfo: null,
      };
      return this.webgpuStatus;
    }

    if (!window.isSecureContext) {
      this.webgpuStatus = {
        available: false,
        reason:
          "当前页面不处于安全上下文（非 HTTPS 或 localhost），浏览器已禁用 WebGPU API。请通过 GitHub Pages (HTTPS) 或本地 http://localhost 访问。",
        adapterInfo: null,
      };
      return this.webgpuStatus;
    }

    if (!("gpu" in navigator) || !navigator.gpu) {
      this.webgpuStatus = {
        available: false,
        reason:
          "当前浏览器不支持 navigator.gpu（WebGPU）。请使用 Chrome 113+ / Edge 113+ 等现代浏览器，并确认未禁用 WebGPU。",
        adapterInfo: null,
      };
      return this.webgpuStatus;
    }

    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) {
        this.webgpuStatus = {
          available: false,
          reason:
            "navigator.gpu 存在，但 requestAdapter() 返回空（可能未开启硬件加速、显卡驱动过旧，或在无 GPU 的虚拟机/远程桌面环境中运行）。",
          adapterInfo: null,
        };
        return this.webgpuStatus;
      }

      let info = null;
      if (adapter.info) {
        info = {
          vendor: adapter.info.vendor || "",
          architecture: adapter.info.architecture || "",
          device: adapter.info.device || "",
          description: adapter.info.description || "",
        };
      } else if (typeof adapter.requestAdapterInfo === "function") {
        const raw = await adapter.requestAdapterInfo();
        info = {
          vendor: raw.vendor || "",
          architecture: raw.architecture || "",
          device: raw.device || "",
          description: raw.description || "",
        };
      }

      this.webgpuStatus = {
        available: true,
        reason: "WebGPU 已就绪",
        adapterInfo: info,
      };
      return this.webgpuStatus;
    } catch (err) {
      this.webgpuStatus = {
        available: false,
        reason: `WebGPU 初始化异常：${err?.message || String(err)}`,
        adapterInfo: null,
      };
      return this.webgpuStatus;
    }
  }

  /**
   * Ensure the ONNX Runtime Web global `ort` is loaded and configured.
   */
  _ensureOrtGlobal() {
    if (typeof window.ort === "undefined") {
      throw new Error(
        "未加载 ONNX Runtime Web (ort.webgpu.min.js)。请检查网络连接或 CDN 是否可访问。"
      );
    }
    window.ort.env.wasm.wasmPaths = ORT_WASM_CDN;
    return window.ort;
  }

  /**
   * Load (or return cached) WebGPU InferenceSession for the requested mode.
   * Records separate fetch time and WebGPU session compile time on first load.
   */
  async ensureSession(mode, onStatus = null) {
    if (this.sessions[mode]) {
      return {
        session: this.sessions[mode],
        fromCache: true,
        stats: this.loadStats[mode],
      };
    }

    if (!this.webgpuStatus.available) {
      throw new Error(`无法创建 WebGPU 会话：${this.webgpuStatus.reason}`);
    }

    const ort = this._ensureOrtGlobal();
    const modelUrl = MODEL_PATHS[mode];
    if (!modelUrl) {
      throw new Error(`未知模型模式：${mode}`);
    }

    const t0 = performance.now();
    if (onStatus) onStatus(`正在下载 ${mode === "conditional" ? "条件" : "无条件"} ONNX 模型...`);

    const resp = await fetch(modelUrl);
    if (!resp.ok) {
      throw new Error(`模型下载失败 (${resp.status} ${resp.statusText}): ${modelUrl}`);
    }
    const buffer = await resp.arrayBuffer();
    const tFetchDone = performance.now();

    if (onStatus) onStatus("正在初始化 ONNX Runtime WebGPU 会话与着色器...");
    const session = await ort.InferenceSession.create(buffer, {
      executionProviders: ["webgpu"],
      graphOptimizationLevel: "all",
    });
    const tSessionDone = performance.now();

    const stats = {
      mode,
      modelUrl,
      sizeBytes: buffer.byteLength,
      sizeMB: Number((buffer.byteLength / (1024 * 1024)).toFixed(2)),
      fetchMs: tFetchDone - t0,
      initMs: tSessionDone - tFetchDone,
      totalLoadMs: tSessionDone - t0,
    };

    this.sessions[mode] = session;
    this.loadStats[mode] = stats;

    return {
      session,
      fromCache: false,
      stats,
    };
  }

  /**
   * Execute a single U-Net forward pass on WebGPU.
   *
   * @param {"unconditional"|"conditional"} mode
   * @param {Float32Array} xT - shape [batchSize, 1, 28, 28]
   * @param {number} timestep - 0-indexed integer in [0, 999]
   * @param {number|null} label - 0..9 for conditional mode
   * @param {number} batchSize
   * @returns {Promise<Float32Array>}
   */
  async runStep(mode, xT, timestep, label = null, batchSize = 1) {
    const ort = this._ensureOrtGlobal();
    const session = this.sessions[mode];
    if (!session) {
      throw new Error(`模型 ${mode} 尚未加载`);
    }

    const xTensor = new ort.Tensor("float32", xT, [batchSize, 1, 28, 28]);
    const tArr = new BigInt64Array(batchSize);
    tArr.fill(BigInt(timestep));
    const tTensor = new ort.Tensor("int64", tArr, [batchSize]);

    const feeds = {
      x_t: xTensor,
      t: tTensor,
    };

    if (mode === "conditional") {
      if (label === null || label === undefined) {
        throw new Error("条件模式必须提供数字标签 y (0-9)");
      }
      const yArr = new BigInt64Array(batchSize);
      yArr.fill(BigInt(label));
      feeds.y = new ort.Tensor("int64", yArr, [batchSize]);
    }

    const outputs = await session.run(feeds);
    const outTensor = outputs.pred_noise;
    const rawData =
      typeof outTensor.getData === "function"
        ? await outTensor.getData()
        : outTensor.data;

    // Copy out into a detached Float32Array before disposing GPU/WASM buffers
    const result = new Float32Array(rawData);

    if (typeof xTensor.dispose === "function") xTensor.dispose();
    if (typeof tTensor.dispose === "function") tTensor.dispose();
    if (feeds.y && typeof feeds.y.dispose === "function") feeds.y.dispose();
    if (typeof outTensor.dispose === "function") outTensor.dispose();

    return result;
  }
}

