/**
 * ONNX Runtime Web session manager for CIFAR-10 CFG U-Net + VAE Decoder.
 * Prefers WebGPU and automatically falls back to WASM (CPU) if WebGPU is unavailable
 * or session creation fails, ensuring reliable execution across browsers.
 */

import { LATENT_C, LATENT_ELEMS, LATENT_H, LATENT_W } from "./latent_ddim.js";

const MODEL_PATHS = {
  unet: "./models/unet_cifar_cfg.onnx",
  vae: "./models/vae_decoder_f2.onnx",
};

const ORT_WASM_CDN =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

export class CifarOrtRunner {
  constructor() {
    this.sessions = { unet: null, vae: null };
    this.loadStats = { unet: null, vae: null };
    this.backendStatus = {
      ep: "unknown",
      webgpuAvailable: false,
      reason: "尚未检测",
      adapterInfo: null,
    };
  }

  async detectBackend() {
    if (typeof window === "undefined") {
      this.backendStatus = {
        ep: "wasm",
        webgpuAvailable: false,
        reason: "非浏览器环境",
        adapterInfo: null,
      };
      return this.backendStatus;
    }

    if (!window.isSecureContext || !("gpu" in navigator) || !navigator.gpu) {
      this.backendStatus = {
        ep: "wasm",
        webgpuAvailable: false,
        reason: "当前浏览器未启用 WebGPU，已自动切换至 WASM (CPU) 兼容模式",
        adapterInfo: null,
      };
      return this.backendStatus;
    }

    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) {
        this.backendStatus = {
          ep: "wasm",
          webgpuAvailable: false,
          reason: "未检测到可用 WebGPU 适配器，已自动切换至 WASM (CPU) 兼容模式",
          adapterInfo: null,
        };
        return this.backendStatus;
      }

      let info = null;
      if (adapter.info) {
        info = {
          vendor: adapter.info.vendor || "",
          architecture: adapter.info.architecture || "",
          device: adapter.info.device || "",
          description: adapter.info.description || "",
        };
      }
      this.backendStatus = {
        ep: "webgpu",
        webgpuAvailable: true,
        reason: "WebGPU 已就绪",
        adapterInfo: info,
      };
      return this.backendStatus;
    } catch (err) {
      this.backendStatus = {
        ep: "wasm",
        webgpuAvailable: false,
        reason: `WebGPU 初始化异常（${err?.message || String(err)}），已自动切换至 WASM (CPU) 兼容模式`,
        adapterInfo: null,
      };
      return this.backendStatus;
    }
  }

  _ensureOrt() {
    if (typeof window.ort === "undefined") {
      throw new Error("未加载 ONNX Runtime Web (ort.webgpu.min.js)，请检查网络或 CDN。");
    }
    window.ort.env.wasm.wasmPaths = ORT_WASM_CDN;
    window.ort.env.wasm.numThreads = 1;
  }

  async _loadOneModel(key, onProgress) {
    if (this.sessions[key]) {
      return { session: this.sessions[key], stats: this.loadStats[key], cached: true };
    }
    this._ensureOrt();
    if (this.backendStatus.ep === "unknown") {
      await this.detectBackend();
    }

    const url = MODEL_PATHS[key];
    if (onProgress) onProgress(`正在下载 ${url} ...`);
    const t0 = performance.now();
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`下载模型失败 (${resp.status}): ${url}`);
    }
    const buf = await resp.arrayBuffer();
    const t1 = performance.now();

    const sizeMB = (buf.byteLength / (1024 * 1024)).toFixed(2);
    if (onProgress) {
      onProgress(`正在初始化 ${key === "unet" ? "U-Net" : "VAE Decoder"} (${sizeMB} MB, ${this.backendStatus.ep.toUpperCase()})...`);
    }

    let session;
    let usedEp = this.backendStatus.ep;
    const t2 = performance.now();
    try {
      session = await window.ort.InferenceSession.create(buf, {
        executionProviders: [usedEp],
      });
    } catch (err) {
      if (usedEp === "webgpu") {
        usedEp = "wasm";
        this.backendStatus.ep = "wasm";
        this.backendStatus.webgpuAvailable = false;
        this.backendStatus.reason = `WebGPU 会话创建失败，已回退至 WASM (CPU) 模式`;
        session = await window.ort.InferenceSession.create(buf, {
          executionProviders: ["wasm"],
        });
      } else {
        throw err;
      }
    }
    const t3 = performance.now();

    const stats = {
      url,
      ep: usedEp,
      sizeMB,
      fetchMs: t1 - t0,
      initMs: t3 - t2,
      totalLoadMs: t3 - t0,
    };
    this.sessions[key] = session;
    this.loadStats[key] = stats;
    return { session, stats, cached: false };
  }

  async ensureLoaded(onProgress) {
    const u = await this._loadOneModel("unet", onProgress);
    const v = await this._loadOneModel("vae", onProgress);
    return { unet: u, vae: v };
  }

  async predictNoiseSingle(xFloat32, tInt, yInt) {
    const session = this.sessions.unet;
    const ort = window.ort;
    const feeds = {
      x_t: new ort.Tensor("float32", xFloat32, [1, LATENT_C, LATENT_H, LATENT_W]),
      t: new ort.Tensor("int64", BigInt64Array.from([BigInt(tInt)]), [1]),
      y: new ort.Tensor("int64", BigInt64Array.from([BigInt(yInt)]), [1]),
    };
    const out = await session.run(feeds);
    const outTensor = out[session.outputNames[0]];
    const data = await outTensor.getData();
    const copy = new Float32Array(data);
    if (typeof outTensor.dispose === "function") outTensor.dispose();
    return copy;
  }

  async predictNoiseCfgPair(xFloat32, tInt, classId, nullClassId = 10) {
    const session = this.sessions.unet;
    const ort = window.ort;
    const xPair = new Float32Array(LATENT_ELEMS * 2);
    xPair.set(xFloat32, 0);
    xPair.set(xFloat32, LATENT_ELEMS);

    const feeds = {
      x_t: new ort.Tensor("float32", xPair, [2, LATENT_C, LATENT_H, LATENT_W]),
      t: new ort.Tensor("int64", BigInt64Array.from([BigInt(tInt), BigInt(tInt)]), [2]),
      y: new ort.Tensor("int64", BigInt64Array.from([BigInt(classId), BigInt(nullClassId)]), [2]),
    };
    const out = await session.run(feeds);
    const outTensor = out[session.outputNames[0]];
    const data = await outTensor.getData();
    const arr = new Float32Array(data);
    if (typeof outTensor.dispose === "function") outTensor.dispose();
    return {
      epsCond: arr.subarray(0, LATENT_ELEMS),
      epsUncond: arr.subarray(LATENT_ELEMS, LATENT_ELEMS * 2),
    };
  }

  async decodeLatent(zScaledFloat32) {
    const session = this.sessions.vae;
    const ort = window.ort;
    const feeds = {
      z_scaled: new ort.Tensor("float32", zScaledFloat32, [1, LATENT_C, LATENT_H, LATENT_W]),
    };
    const out = await session.run(feeds);
    const outTensor = out[session.outputNames[0]];
    const data = await outTensor.getData();
    const copy = new Float32Array(data);
    if (typeof outTensor.dispose === "function") outTensor.dispose();
    return copy;
  }
}
