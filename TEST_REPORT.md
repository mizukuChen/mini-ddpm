# Mini-DDPM WebGPU 部署与跨端对齐测试记录

- **在线地址**：`https://mizukuChen.github.io/mini-ddpm/`
- **测试日期**：2026-11-30
- **原始归档数据**：`models/model_manifest.json`、`alignment/alignment_manifest.json`、`alignment/webgpu_test_result.json`

---

## 1. ONNX 模型导出与 Python 端一致性验证

将题目 1 的无条件 `MiniUNet`（4.13M 参数，`ema_model`）与题目 2 的类别条件 `MiniUNet`（4.20M 参数，`ema_model`）导出为单文件 ONNX（opset 17，无外部 `.data` 分片）。导出时将 7×7 瓶颈层中的 `F.scaled_dot_product_attention` 等价展开为标准 `MatMul + Mul + Softmax + MatMul`（不修改任何权重），两个模型均仅包含 21 种 ONNX Runtime WebGPU 原生支持的基础算子。

| 模型 | 导出文件与体积 | 输入（名称 / 类型 / 形状） | 输出（名称 / 类型 / 形状） | Python PyTorch vs ORT-CPU (`batch=1`) | Python PyTorch vs ORT-CPU (`batch=4`) |
|---|---|---|---|---|---|
| 无条件 U-Net (`ema_model`) | `models/unet_uncond.onnx`<br>(15.80 MB) | `x_t`: `float32 [batch, 1, 28, 28]`<br>`t`: `int64 [batch]` | `pred_noise`: `float32 [batch, 1, 28, 28]` | MAE `2.96e-7`<br>MaxAE `2.15e-6` | MAE `4.15e-7`<br>MaxAE `6.68e-6` |
| 条件 U-Net (`ema_model`) | `models/unet_cond.onnx`<br>(16.06 MB) | `x_t`: `float32 [batch, 1, 28, 28]`<br>`t`: `int64 [batch]`<br>`y`: `int64 [batch]` | `pred_noise`: `float32 [batch, 1, 28, 28]` | MAE `2.76e-7`<br>MaxAE `3.34e-6` | MAE `4.38e-7`<br>MaxAE `4.77e-6` |

两个导出模型在 Python 端 `onnxruntime 1.32.0`（对比 `PyTorch 2.15.0`）的误差均在 FP32 浮点舍入精度量级（$10^{-7}\sim 10^{-6}$）。

---

## 2. 实际测试环境与 WebGPU 启用情况

| 项目            | 实测信息                                                                                                |
| ------------- | --------------------------------------------------------------------------------------------------- |
| **操作系统**      | Windows x64                                                                                         |
| **浏览器版本**     | Microsoft Edge `158.0.0.0`（Chromium `158.0.0.0`）                                                    |
| **推理运行时**     | `onnxruntime-web 1.20.1`（`ort.webgpu.min.js`，`executionProviders: ["webgpu"]`）                      |
| **WebGPU 状态** | **已启用**，成功获取 GPU 适配器：`intel · xe-lpg`（Intel 集成显卡）                                                   |
| **采样约定**      | 线性调度 $T=1000,\ \beta \in [10^{-4}, 0.02]$；0-indexed 时间步；数据范围 $[-1, 1]$；DDIM $\eta=0$（无条件 `clip_x0=true`，条件 `clip_x0=false`） |

**WebGPU 不可用提示机制**：页面启动时依次检测 `window.isSecureContext`、`navigator.gpu` 及 `await navigator.gpu.requestAdapter()`。若任一条件不满足（例如非 HTTPS/localhost 访问、旧版浏览器、禁用硬件加速或无可用 GPU 适配器），顶部状态栏切换为红色警告并输出具体原因与排查建议，同时禁用推理按钮，避免静默回退造成误判。

---

## 3. 模型加载耗时与 DDIM 生成耗时实测

测试中严格区分**首次模型加载耗时**（网络下载 + WebGPU 会话初始化/着色器编译）与**加载后的推理生成耗时**：

### 3.1 模型加载耗时

| 模型              |     文件大小 |    下载耗时 |    会话初始化与编译 |        总加载耗时 | 说明                                 |
| --------------- | -------: | ------: | ----------: | -----------: | ---------------------------------- |
| 条件 U-Net（首次冷启动） | 16.06 MB | 92.2 ms | 27,408.0 ms |  **27.50 s** | 包含首次初始化 ORT WebGPU 运行时与 WGSL 着色器编译 |
| 无条件 U-Net（后续加载） | 15.80 MB | 90.7 ms |     83.6 ms | **174.3 ms** | 运行时与缓存已就绪，加载几乎瞬时完成                 |

### 3.2 加载后生成耗时（batch = 1，固定种子 `2026`）

| 生成模式 | 目标数字 | DDIM 步数 | 加载状态 | 生成总耗时 | 平均单步耗时 | 备注 |
|---|---|---:|---|---:|---:|---|
| 条件生成 | `3` | 10 | 首次冷启动后第 1 次推理 | 2.18 s (2181 ms) | 218.1 ms | 含首个 WebGPU 计算管线预热 |
| 条件生成 | `8` | 20 | 已缓存（预热后） | **412.8 ms** | 20.6 ms | 稳态推理 |
| 条件生成 | `2` | 50 | 已缓存（预热后） | **990.2 ms** | 19.8 ms | 稳态推理 |
| 条件生成 | `9` | 200 | 已缓存（预热后） | **3.82 s (3817 ms)** | 19.1 ms | 稳态推理，耗时与步数线性正比 |
| 无条件生成 | — | 20 | 预热后首次加载 | **425.7 ms** | 21.3 ms | 稳态推理 |

**观察结论**：在 Intel Xe-LPG 核显上，经过首次冷启动着色器编译与预热后，单步 U-Net WebGPU 推理稳定在 **18–21 ms/步**，20 步生成仅需约 **0.4 s**，50 步约 **1.0 s**，200 步约 **3.8 s**，交互体验流畅。

---

## 4. 跨端数值对齐测试（Python PyTorch vs 浏览器 WebGPU）

### 4.1 种子入口与跨端对齐的区分设计

- **网页种子入口**：JavaScript 端使用 `Mulberry32 + Box-Muller` 生成标准高斯噪声，在浏览器内保证同一种子严格可复现；由于 PyTorch 与 JS 的随机数算法实现不同，同一种子不会产生相同的初始噪声张量。
- **跨端对齐测试**：由 Python 脚本 `scripts/generate_alignment_fixtures.py` 导出小端 `float32` 二进制初始噪声 `alignment/x_T.bin`（形状 `(1, 1, 28, 28)`），Python 与网页端读取**逐比特完全相同**的 `x_T`，固定权重、标签 `y=7`、$\eta=0$ 与完全一致的 0-indexed 时间步序列。

### 4.2 单步 U-Net 预测误差（`t = 999`）

| 模型                     | 输入配置                  | WebGPU vs PyTorch MAE | WebGPU vs PyTorch MaxAE | WebGPU vs PyTorch RMSE | WebGPU 单步耗时 |
| ---------------------- | --------------------- | --------------------: | ----------------------: | ---------------------: | ----------: |
| 无条件 U-Net (`ema_model`) | `x_T`, `t=999`        |            `3.763e-7` |              `2.861e-6` |             `5.333e-7` |  1313.8 ms (首步预热) |
| 条件 U-Net (`ema_model`) | `x_T`, `t=999`, `y=7` |            `3.496e-7` |              `2.861e-6` |             `4.923e-7` |     54.2 ms |

### 4.3 完整 DDIM 采样最终张量与图像误差（$\eta=0$）

| 测试配置 | WebGPU vs PyTorch MAE | WebGPU vs PyTorch MaxAE | WebGPU vs PyTorch RMSE | 8-bit 像素最大差值 | 完全一致像素数 | WebGPU 采样耗时 |
|---|---:|---:|---:|---:|---:|---:|
| 无条件 · 20 步 | `4.460e-6` | `2.231e-4` | `1.855e-5` | **1 / 255** | **783 / 784 (99.87%)** | 366.4 ms (18.3 ms/步) |
| 条件 (`y=7`) · 20 步 | `1.237e-6` | `7.202e-5` | `5.060e-6` | **0 / 255** | **784 / 784 (100%)** | 363.5 ms (18.2 ms/步) |
| 无条件 · 50 步 | `3.024e-6` | `2.354e-4` | `1.664e-5` | **0 / 255** | **784 / 784 (100%)** | 851.2 ms (17.0 ms/步) |
| 条件 (`y=7`) · 50 步 | `5.152e-7` | `2.751e-5` | `2.141e-6` | **0 / 255** | **784 / 784 (100%)** | 822.6 ms (16.5 ms/步) |

### 4.4 对齐结论

1. **单步预测对齐**：浏览器 WebGPU 与 PyTorch 的 MAE 约 $3.5\times 10^{-7}\sim 3.8\times 10^{-7}$、MaxAE 约 $2.9\times 10^{-6}$，与 Python 端 ORT-CPU 基线误差（MAE $\approx 2.8\times 10^{-7}\sim 3.0\times 10^{-7}$）处于同一精度量级。
2. **多步累积对齐**：经过 20 步与 50 步完整确定性 DDIM 迭代后，最终 `[-1, 1]` 张量的 MAE 仍保持在 $10^{-7}\sim 10^{-6}$ 量级，最大绝对误差不超过 $2.35\times 10^{-4}$；量化为 8-bit 灰度图后，**4 组测试的最大像素差不超过 1 / 255（其中 3 组 784/784 像素 0 误差完全一致，无条件 20 步 783/784 完全一致）**，证明 JavaScript 端噪声调度、时间步序列、DDIM 更新公式与 WebGPU 推理均与 PyTorch 实现严格对齐。

