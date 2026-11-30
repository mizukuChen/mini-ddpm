// mini-ddpm-web 测试记录报告 (Typst 0.15+)
// 排版风格与 mini-ddpm-mnist 实验报告保持一致

#set page(
  paper: "a4",
  margin: (x: 1.65cm, y: 1.35cm),
  numbering: "1 / 1",
  number-align: center,
  footer: context [
    #set text(size: 8.5pt, fill: luma(120))
    #h(1fr)
    #counter(page).display("1 / 1", both: true)
    #h(1fr)
  ],
)

#set text(
  font: ("Microsoft YaHei", "SimSun"),
  size: 9.2pt,
  fill: rgb("#1e293b"),
  lang: "zh",
)

#set par(
  justify: true,
  leading: 0.60em,
  spacing: 0.58em,
)

#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 15pt, weight: "bold", fill: rgb("#0f172a"))
  block(below: 0.55em)[#it.body]
  line(length: 100%, stroke: 1.2pt + rgb("#0f172a"))
  v(0.22em)
}

#show heading.where(level: 2): it => {
  set text(size: 11.2pt, weight: "bold", fill: rgb("#0f172a"))
  block(above: 1.05em, below: 0.5em)[
    #it.body
    #v(-0.32em)
    #line(length: 100%, stroke: 0.5pt + rgb("#cbd5e1"))
  ]
}

#show heading.where(level: 3): it => {
  set text(size: 9.8pt, weight: "bold", fill: rgb("#0f172a"))
  block(above: 0.95em, below: 0.45em)[#it.body]
}

#show raw.where(block: false): it => text(
  font: ("Consolas", "Microsoft YaHei"),
  size: 8.3pt,
  fill: rgb("#0f172a"),
  it,
)

#show figure.caption: it => {
  set text(size: 8.2pt, fill: rgb("#475569"), style: "italic")
  it
}

#show figure: set block(above: 0.45em, below: 0.5em)

// 统一三线表样式辅助函数
#let booktable(columns: auto, align: center, size: 8.1pt, inset: (x: 5pt, y: 3.8pt), ..cells) = {
  set text(size: size)
  table(
    columns: columns,
    align: align,
    inset: inset,
    stroke: (x, y) => (
      top: if y == 0 { 1.1pt + rgb("#1e293b") } else if y == 1 { 0.7pt + rgb("#475569") } else { none },
      bottom: 0.4pt + rgb("#e2e8f0"),
    ),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else { none },
    ..cells
  )
}

#let nowrap(body) = box(body)

= mini-ddpm-web 部署与跨端对齐测试记录

#align(center)[
  #set text(size: 8.5pt, fill: rgb("#475569"))
  在线演示：#link("https://mizukuChen.github.io/mini-ddpm/")[`https://mizukuChen.github.io/mini-ddpm/`] #h(1.2em) | #h(1.2em) 测试日期：2026-11-30 #h(1.2em) | #h(1.2em) 后端：ONNX Runtime Web (WebGPU)
]

== 一、ONNX 模型导出与 Python 端一致性验证

本项目将前两题训练好的无条件 `MiniUNet`（4.13M 参数，`ema_model`）与类别条件 `MiniUNet`（4.20M 参数，`ema_model`）通过 `scripts/export_onnx.py` 导出为单文件 ONNX（opset 17，无外部 `.data` 分片）。为保证 ONNX Runtime WebGPU 的算子兼容性，导出时将 7×7 瓶颈层的 `F.scaled_dot_product_attention` 等价展开为标准 `MatMul + Mul + Softmax + MatMul`（不修改任何权重参数），两个导出模型均仅包含 21 种基础 ONNX 算子。

导出后在 Python 端（`PyTorch 2.15.0` vs `onnxruntime 1.32.0` CPU）使用固定输入检验单步预测一致性，接口规范与误差结果见表 1：

#figure(
  booktable(
    columns: (auto, auto, 1.35fr, 1.05fr, auto, auto),
    align: (left, left, left, left, left, left),
    size: 7.9pt,
    inset: (x: 4.5pt, y: 3.6pt),
    [*#nowrap[模型]*], [*#nowrap[文件与大小]*], [*#nowrap[输入（名称 / 类型 / 形状）]*], [*#nowrap[输出（名称 / 类型 / 形状）]*], [*#nowrap[校验误差 (B=1)]*], [*#nowrap[校验误差 (B=4)]*],
    [#nowrap[无条件 U-Net]\ (`ema_model`)], [`unet_uncond.onnx`\ 15.80 MB], [`x_t`: `float32 [B,1,28,28]`\ `t`: `int64 [B]`], [`pred_noise`:\ `float32 [B,1,28,28]`], [MAE `2.96e-7`\ Max `2.15e-6`], [MAE `4.15e-7`\ Max `6.68e-6`],
    [#nowrap[条件 U-Net]\ (`ema_model`)], [`unet_cond.onnx`\ 16.06 MB], [`x_t`: `float32 [B,1,28,28]`\ `t`: `int64 [B]`, `y`: `int64 [B]`], [`pred_noise`:\ `float32 [B,1,28,28]`], [MAE `2.76e-7`\ Max `3.34e-6`], [MAE `4.38e-7`\ Max `4.77e-6`],
  ),
  caption: [表 1：导出 ONNX 模型的输入输出规范、体积与 Python 端 PyTorch vs ONNX Runtime 数值校验误差],
  supplement: none,
  numbering: none,
)

两个模型的单步误差均处于 FP32 浮点舍入精度极限（$10^(-7) tilde 10^(-6)$），且文件体积均远小于 GitHub 单文件 100 MB 限制，适合直接由 GitHub Pages 静态托管。

== 二、实际测试环境与 WebGPU 启用情况

网页端采用零构建纯静态架构（`index.html` + 原生 ES Module），通过 CDN 加载 `onnxruntime-web 1.20.1`（`ort.webgpu.min.js`），指定 `executionProviders: ["webgpu"]` 执行 U-Net 推理，由 `src/ddim.js` 严格复现训练时的线性调度（$T=1000, beta_1=10^(-4), beta_T=0.02$）、$[-1, 1]$ 数据范围、0-indexed 时间步与确定性 DDIM（$eta=0$，无条件 `clip_x0=true`、条件 `clip_x0=false`）更新公式。实测环境如下（表 2）：

#figure(
  booktable(
    columns: (auto, 1fr, auto, 1.1fr),
    align: (left, left, left, left),
    size: 8.0pt,
    inset: (x: 5pt, y: 3.6pt),
    [*#nowrap[测试项]*], [*#nowrap[实测环境信息]*], [*#nowrap[测试项]*], [*#nowrap[实测环境信息]*],
    [*#nowrap[操作系统]*], [Windows x64], [*#nowrap[推理运行时]*], [`onnxruntime-web 1.20.1` (`webgpu` EP)],
    [*#nowrap[浏览器版本]*], [Microsoft Edge `158.0.0.0` (Chromium 158)], [*#nowrap[WebGPU 状态]*], [*已启用*，适配器：`intel · xe-lpg`],
  ),
  caption: [表 2：实际测试设备、浏览器版本与 WebGPU 启用情况],
  supplement: none,
  numbering: none,
)

*WebGPU 不可用提示机制*：页面启动时依次检测安全上下文（`isSecureContext`）、`navigator.gpu` 接口以及 `requestAdapter()` 返回值。若处于非 HTTPS/localhost 环境、浏览器不支持 WebGPU 或未获取到可用 GPU 适配器，顶部横幅会切换为红色诊断提示并输出具体原因与排查建议，同时禁用推理按钮，避免静默回退造成误判。

== 三、模型首次加载耗时与 DDIM 生成耗时实测

页面分别统计*首次模型加载耗时*（网络下载 + WebGPU 会话初始化与着色器编译）与*加载后的生成耗时*，在 `batch_size = 1`、固定种子 `2026` 下实测结果见表 3 与表 4：

#figure(
  booktable(
    columns: (1.1fr, auto, auto, auto, auto, 1.4fr),
    align: (left, right, right, right, right, left),
    size: 8.0pt,
    inset: (x: 4.8pt, y: 3.6pt),
    [*#nowrap[模型]*], [*#nowrap[大小]*], [*#nowrap[下载耗时]*], [*#nowrap[初始化/编译]*], [*#nowrap[总加载耗时]*], [*#nowrap[说明]*],
    [#nowrap[条件 U-Net（首次冷启动）]], [16.06 MB], [92.2 ms], [27,408.0 ms], [*27.50 s*], [首次初始化 WebGPU 运行时与 WGSL 编译],
    [#nowrap[无条件 U-Net（后续加载）]], [15.80 MB], [90.7 ms], [83.6 ms], [*174.3 ms*], [运行时与着色器缓存已就绪，瞬时加载],
  ),
  caption: [表 3：模型首次加载耗时拆分记录（本地静态服务）],
  supplement: none,
  numbering: none,
)

#figure(
  booktable(
    columns: (auto, auto, auto, auto, auto, auto, 1.2fr),
    align: (left, center, right, left, right, right, left),
    size: 8.0pt,
    inset: (x: 4.8pt, y: 3.6pt),
    [*#nowrap[生成模式]*], [*#nowrap[目标数字]*], [*#nowrap[DDIM 步数]*], [*#nowrap[缓存状态]*], [*#nowrap[生成总耗时]*], [*#nowrap[单步均值]*], [*#nowrap[备注]*],
    [#nowrap[条件生成]], [3], [10], [#nowrap[首次冷启动]], [2.18 s (2181 ms)], [218.1 ms], [含首个 GPU 计算管线预热],
    [#nowrap[条件生成]], [8], [20], [#nowrap[已缓存]], [*412.8 ms*], [20.6 ms], [稳态推理],
    [#nowrap[条件生成]], [2], [50], [#nowrap[已缓存]], [*990.2 ms*], [19.8 ms], [稳态推理],
    [#nowrap[条件生成]], [9], [200], [#nowrap[已缓存]], [*3.82 s (3817 ms)*], [19.1 ms], [耗时与步数线性正比],
    [#nowrap[无条件生成]], [—], [20], [#nowrap[预热后首载]], [*425.7 ms*], [21.3 ms], [稳态推理],
  ),
  caption: [表 4：加载后不同 DDIM 步数与模式下的浏览器 WebGPU 生成耗时（Intel Xe-LPG）],
  supplement: none,
  numbering: none,
)

*耗时分析*：在 Intel Xe-LPG 核显上，首次冷启动需要编译 WebGPU 着色器管线（加载约 27.5 s，首次推理约 2.18 s）；完成预热后，第二个模型仅需 174.3 ms 即可就绪，稳态单步 U-Net 推理稳定在 *18–21 ms/步*，20 步生成约 0.4 s、50 步约 1.0 s、200 步约 3.8 s，完全满足浏览器实时交互需求。

#pagebreak()

== 四、跨端数值对齐测试（Python PyTorch vs 浏览器 WebGPU）

=== 4.1 种子入口与跨端对齐的区分验证
网页交互面板的“固定种子”入口使用 JS 端 `Mulberry32 + Box-Muller` 生成标准高斯噪声，保证同一种子在浏览器内严格可复现；由于 PyTorch 与 JS 的底层随机数实现不同，跨端对齐测试由 `scripts/generate_alignment_fixtures.py` 导出小端 `float32` 原始二进制文件 `alignment/x_T.bin`（形状 `(1,1,28,28)`），供 Python 与浏览器端逐 bit 读取完全相同的初始噪声，并固定权重、目标标签 `y=7`、$eta=0$ 及相同的 0-indexed 时间步序列。

=== 4.2 单步 U-Net 预测误差与完整 DDIM 采样误差

#figure(
  booktable(
    columns: (1.1fr, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right),
    size: 8.0pt,
    inset: (x: 5pt, y: 3.6pt),
    [*#nowrap[模型]*], [*#nowrap[固定输入]*], [*#nowrap[WebGPU MAE]*], [*#nowrap[WebGPU MaxAE]*], [*#nowrap[WebGPU RMSE]*], [*#nowrap[单步耗时]*],
    [#nowrap[无条件 U-Net (`ema_model`)]], [`x_T, t=999`], [`3.763e-7`], [`2.861e-6`], [`5.333e-7`], [1313.8 ms (首步预热)],
    [#nowrap[条件 U-Net (`ema_model`)]], [`x_T, t=999, y=7`], [`3.496e-7`], [`2.861e-6`], [`4.923e-7`], [54.2 ms],
  ),
  caption: [表 5：相同初始噪声 `x_T` 下，单步 U-Net 预测误差（浏览器 WebGPU vs Python PyTorch）],
  supplement: none,
  numbering: none,
)

#figure(
  booktable(
    columns: (1.15fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, center, right),
    size: 8.0pt,
    inset: (x: 4.8pt, y: 3.6pt),
    [*#nowrap[完整 DDIM 配置 ($eta=0$)]*], [*#nowrap[MAE]*], [*#nowrap[MaxAE]*], [*#nowrap[RMSE]*], [*#nowrap[8-bit 最大像素差]*], [*#nowrap[WebGPU 耗时]*],
    [#nowrap[无条件 · 20 步]], [`4.460e-6`], [`2.231e-4`], [`1.855e-5`], [*1 / 255* (783/784 一致)], [366.4 ms (18.3 ms/步)],
    [#nowrap[条件 (`y=7`) · 20 步]], [`1.237e-6`], [`7.202e-5`], [`5.060e-6`], [*0 / 255* (784/784 一致)], [363.5 ms (18.2 ms/步)],
    [#nowrap[无条件 · 50 步]], [`3.024e-6`], [`2.354e-4`], [`1.664e-5`], [*0 / 255* (784/784 一致)], [851.2 ms (17.0 ms/步)],
    [#nowrap[条件 (`y=7`) · 50 步]], [`5.152e-7`], [`2.751e-5`], [`2.141e-6`], [*0 / 255* (784/784 一致)], [822.6 ms (16.5 ms/步)],
  ),
  caption: [表 6：相同 `x_T` 与时间步序列下，完整 DDIM 采样最终张量与图像误差（浏览器 WebGPU vs Python PyTorch）],
  supplement: none,
  numbering: none,
)

#figure(
  grid(
    columns: (1fr, 1fr, 1fr, 1fr),
    gutter: 1.0em,
    align: center,
    [#box(stroke: 0.5pt + rgb("#cbd5e1"))[#image("alignment/ref_uncond_ddim20.png", width: 2.3cm, scaling: "pixelated")] \ #v(0.2em) #text(size: 7.9pt)[无条件 · 20 步 \ (像素差 1/255)]],
    [#box(stroke: 0.5pt + rgb("#cbd5e1"))[#image("alignment/ref_cond_y7_ddim20.png", width: 2.3cm, scaling: "pixelated")] \ #v(0.2em) #text(size: 7.9pt)[条件 `y=7` · 20 步 \ (像素差 0/255)]],
    [#box(stroke: 0.5pt + rgb("#cbd5e1"))[#image("alignment/ref_uncond_ddim50.png", width: 2.3cm, scaling: "pixelated")] \ #v(0.2em) #text(size: 7.9pt)[无条件 · 50 步 \ (像素差 0/255)]],
    [#box(stroke: 0.5pt + rgb("#cbd5e1"))[#image("alignment/ref_cond_y7_ddim50.png", width: 2.3cm, scaling: "pixelated")] \ #v(0.2em) #text(size: 7.9pt)[条件 `y=7` · 50 步 \ (像素差 0/255)]],
  ),
  caption: [图 1：跨端对齐测试的 4 组完整 DDIM 生成样本（Python 参考图与 WebGPU 渲染图最大像素差不超过 1/255）],
  supplement: none,
  numbering: none,
)

*对齐结论*：单步预测阶段，浏览器 WebGPU 与 PyTorch 的 MAE 约 $3.5 times 10^(-7) tilde 3.8 times 10^(-7)$、MaxAE 约 $2.9 times 10^(-6)$，与 Python ORT-CPU 基线误差（约 $2.8 times 10^(-7) tilde 3.0 times 10^(-7)$）处于同一精度量级；经过 20 步与 50 步完整迭代后，最终张量 MAE 仍维持在 $10^(-7) tilde 10^(-6)$，量化至 8-bit 灰度图后 *4 组测试的最大像素差不超过 1/255（其中 3 组 784/784 像素 0 误差完全一致，无条件 20 步 783/784 完全一致）*，充分验证了 JS 调度器、时间步序列与 WebGPU 推理链路的端到端正确性。

== 五、GitHub Pages 部署与本地复现说明

本项目采用零构建纯静态目录结构，所有资源（`./models/`、`./alignment/`、`./src/`）均通过相对路径引用，并附带 `.nojekyll` 文件；两个 ONNX 模型合计约 31.86 MB，单文件均小于 GitHub 100 MB 限制，无需 Git LFS 即可直接托管于 GitHub Pages（`Deploy from a branch -> main -> / (root)`），访问入口为 `https://mizukuChen.github.io/mini-ddpm/`。本地复现时运行 `node scripts/serve.mjs` 并在支持 WebGPU 的浏览器中打开 `http://127.0.0.1:8765/`，即可体验全部生成模式并一键复现跨端对齐测试。
