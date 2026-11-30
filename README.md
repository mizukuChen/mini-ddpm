# Mini-DDPM WebGPU

将从零训练的 MNIST 无条件 DDPM（题目 1）与类别条件 DDPM（题目 2）导出为 ONNX，并通过 **JavaScript + ONNX Runtime Web (WebGPU)** 部署为纯静态网页应用，全部推理均在用户浏览器本地 GPU 内执行。

- **GitHub Pages 地址**：`https://mizukuChen.github.io/mini-ddpm/`
- **详细测试记录**：见 [TEST_REPORT.md](./TEST_REPORT.md)

---

## 功能特性

- **双模式生成**：支持**无条件生成**与**条件指定数字 0–9 生成**（加载训练好的 `ema_model` 权重）。
- **纯 JS DDIM（$\eta=0$）采样器**：严格保留训练时的线性噪声调度（$T=1000,\ \beta_1=10^{-4},\ \beta_T=0.02$）、$[-1, 1]$ 数据范围、0-indexed 时间步约定与 `clip_x0=True`，支持 **10 / 20 / 50 / 200 步**切换。
- **固定种子与实时预览**：内置 Mulberry32 + Box-Muller 可复现高斯噪声生成器，实时显示每步去噪状态 $x_t$ 与反推干净图 $\hat{x}_0$。
- **性能与环境诊断**：分别统计首次模型加载耗时（下载 + WebGPU 初始化编译）与加载后的生成耗时；浏览器不支持或未启用 WebGPU 时展示具体诊断提示。
- **内置跨端数值对齐面板**：读取与 Python 共享的二进制初始噪声 `alignment/x_T.bin`，在网页内一键校验单步 U-Net 预测及完整 20/50 步 DDIM 采样与 PyTorch 参考输出的误差，并支持导出测试 JSON。

---

## 目录结构

```text
mini-ddpm-web/
├── index.html                           # 网页入口（可直接作为 GitHub Pages 根目录）
├── style.css                            # 页面样式
├── .nojekyll                            # 禁用 GitHub Pages Jekyll 处理
├── src/
│   ├── ddim.js                          # JS 线性噪声调度、DDIM(η=0)采样循环、RNG、Canvas 渲染与误差统计
│   ├── ort_runner.js                    # WebGPU 检测、ONNX Runtime Web 会话管理与计时
│   ├── alignment.js                     # 跨端对齐测试逻辑（读取 alignment/ 基准包）
│   └── app.js                           # 页面状态管理与交互
├── models/
│   ├── unet_uncond.onnx                 # 无条件 MiniUNet (15.80 MB, opset 17)
│   ├── unet_cond.onnx                   # 类别条件 MiniUNet EMA (16.06 MB, opset 17)
│   └── model_manifest.json              # 模型输入输出规范与 Python 端校验记录
├── alignment/
│   ├── x_T.bin                          # Python 与网页共享的初始噪声 (1,1,28,28) float32 LE
│   ├── ref_*.bin / ref_*.png            # PyTorch 单步与完整 DDIM (20/50 步) 参考张量与图像
│   ├── alignment_manifest.json          # 对齐测试配置与 Python ORT-CPU 基线误差
│   └── webgpu_test_result.json          # Edge WebGPU 实测对齐与耗时归档
├── scripts/
│   ├── export_onnx.py                   # PyTorch -> ONNX 导出与 Python 端一致性验证脚本
│   ├── generate_alignment_fixtures.py   # 跨端对齐基准包生成脚本
│   └── serve.mjs                        # 本地静态测试服务器（正确设置 ES Module MIME 类型）
├── README.md                            # 项目与部署说明
└── TEST_REPORT.md                       # 1–2 页测试记录报告
```

---

## 模型输入输出规范

| 模型文件 | 大小 | 输入名称、类型与形状 | 输出名称、类型与形状 |
|---|---:|---|---|
| `models/unet_uncond.onnx` | 15.80 MB | `x_t`: `float32 [batch, 1, 28, 28]`<br>`t`: `int64 [batch]` | `pred_noise`: `float32 [batch, 1, 28, 28]` |
| `models/unet_cond.onnx` | 16.06 MB | `x_t`: `float32 [batch, 1, 28, 28]`<br>`t`: `int64 [batch]`<br>`y`: `int64 [batch]` | `pred_noise`: `float32 [batch, 1, 28, 28]` |

---

## 本地运行与复现

### 1. 重新导出 ONNX 与跨端对齐基准（可选）

仓库已包含导出好的 `.onnx` 模型和 `alignment/` 基准文件。如需从题目 1/2 权重重新导出：

```bash
conda activate mini-ddpm
pip install onnx onnxruntime
python scripts/export_onnx.py
python scripts/generate_alignment_fixtures.py
```

### 2. 本地启动静态服务

使用 Node.js 启动本地静态服务器（WebGPU 仅在 `localhost` 或 `HTTPS` 安全上下文可用）：

```bash
node scripts/serve.mjs
```

在支持 WebGPU 的 Chrome / Edge（113+）中打开 `http://127.0.0.1:8765/` 即可使用。

---

## 部署到 GitHub Pages（`mizukuChen.github.io/mini-ddpm/`）

本项目采用**零构建纯静态结构**，所有静态资源均使用相对路径（`./models/...`、`./alignment/...`、`./src/...`），可直接发布到仓库子路径 `/mini-ddpm/`：

1. 在 GitHub 上新建公开仓库，仓库名严格设为 **`mini-ddpm`**（对应 `https://github.com/mizukuChen/mini-ddpm`）。
2. 在本目录初始化并推送代码：
   ```bash
   git init -b main
   git add .
   git commit -m "Deploy Mini-DDPM WebGPU app"
   git remote add origin https://github.com/mizukuChen/mini-ddpm.git
   git push -u origin main
   ```
   > 说明：`models/unet_uncond.onnx`（15.80 MB）与 `models/unet_cond.onnx`（16.06 MB）均远小于 GitHub 单文件 100 MB 限制，无需 Git LFS 即可直接托管。
3. 打开 GitHub 仓库页面，进入 **Settings → Pages**：
   - **Source**：选择 `Deploy from a branch`
   - **Branch**：选择 `main`，目录选择 `/ (root)`，点击 **Save**。
4. 等待约 1–2 分钟部署完成，即可在 **`https://mizukuChen.github.io/mini-ddpm/`** 打开网页运行 WebGPU 推理。

