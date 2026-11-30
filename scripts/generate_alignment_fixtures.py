"""
Generate cross-platform alignment fixtures shared by Python (PyTorch / ORT-CPU)
and the browser (JavaScript + ONNX Runtime Web WebGPU).

Outputs under alignment/:
  - x_T.bin                        : shared initial Gaussian noise (1, 1, 28, 28) float32 LE
  - ref_uncond_step_t999.bin       : single-step PyTorch pred_noise (uncond, t=999)
  - ref_cond_step_t999_y7.bin      : single-step PyTorch pred_noise (cond, t=999, y=7)
  - ref_uncond_ddim{20,50}.{bin,png}: full DDIM (eta=0) final x_0 tensor & PNG (uncond)
  - ref_cond_y7_ddim{20,50}.{bin,png}: full DDIM (eta=0) final x_0 tensor & PNG (cond, y=7)
  - alignment_manifest.json        : metadata, exact timestep sequences, and PyTorch vs ORT-CPU baseline metrics

Usage:
    python scripts/generate_alignment_fixtures.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from export_onnx import (
    COND_PROJECT_DIR,
    OUT_MODELS_DIR,
    ROOT_DIR,
    UNCOND_PROJECT_DIR,
    compute_error_metrics,
    load_cond_model,
    load_module_from_path,
    load_uncond_model,
)


ALIGN_DIR = ROOT_DIR / "alignment"
SEED = 2026
SINGLE_STEP_T = 999
COND_LABEL = 7
DDIM_STEP_LIST = [20, 50]


def save_f32_bin(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(arr, dtype="<f4").tofile(path)


def to_uint8_image(x_0: np.ndarray) -> np.ndarray:
    """Map [-1, 1] float32 (1, 1, 28, 28) to uint8 (28, 28) matching canvas rendering."""
    img = np.clip(x_0[0, 0], -1.0, 1.0)
    img = (img + 1.0) * 0.5 * 255.0
    return np.round(img).astype(np.uint8)


def save_png(x_0: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8_image(x_0), mode="L").save(path)


def make_schedule(timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return alphas_cumprod.numpy()


def make_ddim_timesteps(num_steps: int, timesteps: int = 1000) -> list[int]:
    if num_steps == timesteps:
        seq_asc = list(range(timesteps))
    else:
        seq_asc = torch.linspace(0, timesteps - 1, num_steps).round().long().tolist()
    return list(reversed(seq_asc))


def run_ort_ddim(
    sess: ort.InferenceSession,
    x_T: np.ndarray,
    alphas_cumprod: np.ndarray,
    seq_desc: list[int],
    label: int | None = None,
    clip_x0: bool = True,
) -> np.ndarray:
    """Deterministic DDIM (eta=0) using ONNX Runtime CPU as Python-side reference baseline."""
    x = x_T.astype(np.float32).copy()
    prev_desc = seq_desc[1:] + [-1]

    for t_curr, t_prev in zip(seq_desc, prev_desc):
        feeds = {
            "x_t": x,
            "t": np.array([t_curr], dtype=np.int64),
        }
        if label is not None:
            feeds["y"] = np.array([label], dtype=np.int64)

        pred_noise = sess.run(["pred_noise"], feeds)[0]

        ab_curr = float(alphas_cumprod[t_curr])
        ab_prev = float(alphas_cumprod[t_prev]) if t_prev >= 0 else 1.0

        pred_x0 = (x - np.sqrt(1.0 - ab_curr) * pred_noise) / np.sqrt(ab_curr)
        if clip_x0:
            pred_x0 = np.clip(pred_x0, -1.0, 1.0)

        if t_prev < 0:
            x = pred_x0.astype(np.float32)
            continue

        dir_xt = np.sqrt(max(1.0 - ab_prev, 0.0)) * pred_noise
        x = (np.sqrt(ab_prev) * pred_x0 + dir_xt).astype(np.float32)

    return x


def pixel_diff_metrics(ref_x0: np.ndarray, pred_x0: np.ndarray) -> dict:
    ref_u8 = to_uint8_image(ref_x0).astype(np.int32)
    pred_u8 = to_uint8_image(pred_x0).astype(np.int32)
    diff = np.abs(ref_u8 - pred_u8)
    return {
        "max_pixel_diff_u8": int(diff.max()),
        "mean_pixel_diff_u8": float(diff.mean()),
        "exact_match_pixels": int((diff == 0).sum()),
        "total_pixels": int(diff.size),
    }


def main() -> None:
    ALIGN_DIR.mkdir(parents=True, exist_ok=True)

    # Load PyTorch models & diffusion modules directly from Task 1 and Task 2
    uncond_model, uncond_cfg, uncond_weight_tag = load_uncond_model(UNCOND_PROJECT_DIR / "model" / "ddpm_mnist.pt")
    cond_model, _, cond_weight_tag = load_cond_model(COND_PROJECT_DIR / "model" / "ddpm_cond_mnist.pt")

    uncond_diff_mod = load_module_from_path("uncond_diffusion", UNCOND_PROJECT_DIR / "core" / "diffusion.py")
    cond_diff_mod = load_module_from_path("cond_diffusion", COND_PROJECT_DIR / "core" / "diffusion.py")

    uncond_diffusion = uncond_diff_mod.GaussianDiffusion(
        timesteps=int(uncond_cfg.get("timesteps", 1000)),
        beta_start=float(uncond_cfg.get("beta_start", 1e-4)),
        beta_end=float(uncond_cfg.get("beta_end", 0.02)),
    )
    cond_diffusion = cond_diff_mod.GaussianDiffusion(timesteps=1000, beta_start=1e-4, beta_end=0.02)

    uncond_sess = ort.InferenceSession(str(OUT_MODELS_DIR / "unet_uncond.onnx"), providers=["CPUExecutionProvider"])
    cond_sess = ort.InferenceSession(str(OUT_MODELS_DIR / "unet_cond.onnx"), providers=["CPUExecutionProvider"])

    alphas_cumprod = make_schedule(1000, 1e-4, 0.02)

    # 1. Shared initial noise x_T
    gen = torch.Generator().manual_seed(SEED)
    x_T_torch = torch.randn((1, 1, 28, 28), generator=gen, dtype=torch.float32)
    x_T_np = x_T_torch.numpy()
    save_f32_bin(x_T_np, ALIGN_DIR / "x_T.bin")

    # 2. Single-step U-Net reference outputs
    t_tensor = torch.tensor([SINGLE_STEP_T], dtype=torch.int64)
    y_tensor = torch.tensor([COND_LABEL], dtype=torch.int64)

    with torch.no_grad():
        pt_uncond_step = uncond_model(x_T_torch, t_tensor).numpy()
        pt_cond_step = cond_model(x_T_torch, t_tensor, y_tensor).numpy()

    ort_uncond_step = uncond_sess.run(
        ["pred_noise"],
        {"x_t": x_T_np, "t": np.array([SINGLE_STEP_T], dtype=np.int64)},
    )[0]
    ort_cond_step = cond_sess.run(
        ["pred_noise"],
        {
            "x_t": x_T_np,
            "t": np.array([SINGLE_STEP_T], dtype=np.int64),
            "y": np.array([COND_LABEL], dtype=np.int64),
        },
    )[0]

    save_f32_bin(pt_uncond_step, ALIGN_DIR / f"ref_uncond_step_t{SINGLE_STEP_T}.bin")
    save_f32_bin(pt_cond_step, ALIGN_DIR / f"ref_cond_step_t{SINGLE_STEP_T}_y{COND_LABEL}.bin")

    uncond_step_err = compute_error_metrics(pt_uncond_step, ort_uncond_step)
    cond_step_err = compute_error_metrics(pt_cond_step, ort_cond_step)
    print(f"[Single-step uncond t={SINGLE_STEP_T}] PyTorch vs ORT-CPU: MAE={uncond_step_err['mae']:.3e}, MaxAE={uncond_step_err['max_abs_err']:.3e}")
    print(f"[Single-step cond   t={SINGLE_STEP_T}, y={COND_LABEL}] PyTorch vs ORT-CPU: MAE={cond_step_err['mae']:.3e}, MaxAE={cond_step_err['max_abs_err']:.3e}")

    # 3. Full DDIM trajectories (eta=0, clip_x0=True)
    ddim_cases = {}
    for steps in DDIM_STEP_LIST:
        seq_desc = make_ddim_timesteps(steps, 1000)

        # Unconditional
        pt_uncond_x0 = uncond_diffusion.sample_ddim(
            model=uncond_model,
            shape=(1, 1, 28, 28),
            device=torch.device("cpu"),
            num_steps=steps,
            eta=0.0,
            x_T=x_T_torch,
            clip_x0=True,
            show_progress=False,
        ).numpy()
        ort_uncond_x0 = run_ort_ddim(uncond_sess, x_T_np, alphas_cumprod, seq_desc, label=None, clip_x0=True)

        u_bin = f"alignment/ref_uncond_ddim{steps}.bin"
        u_png = f"alignment/ref_uncond_ddim{steps}.png"
        save_f32_bin(pt_uncond_x0, ROOT_DIR / u_bin)
        save_png(pt_uncond_x0, ROOT_DIR / u_png)
        u_err = {**compute_error_metrics(pt_uncond_x0, ort_uncond_x0), **pixel_diff_metrics(pt_uncond_x0, ort_uncond_x0)}
        print(f"[DDIM uncond {steps:2d} steps] PyTorch vs ORT-CPU: MAE={u_err['mae']:.3e}, MaxAE={u_err['max_abs_err']:.3e}, MaxU8Diff={u_err['max_pixel_diff_u8']}")

        ddim_cases[f"uncond_ddim_{steps}"] = {
            "mode": "unconditional",
            "steps": steps,
            "eta": 0.0,
            "clip_x0": True,
            "label": None,
            "timesteps": seq_desc,
            "ref_tensor_path": u_bin,
            "ref_image_path": u_png,
            "pytorch_vs_ort_cpu": u_err,
        }

        # Conditional (matches latest mini-ddpm-conditional default: clip_x0=False)
        pt_cond_x0 = cond_diffusion.sample_ddim(
            model=cond_model,
            y=y_tensor,
            device=torch.device("cpu"),
            num_steps=steps,
            eta=0.0,
            x_T=x_T_torch,
            clip_x0=False,
            show_progress=False,
        ).numpy()
        ort_cond_x0 = run_ort_ddim(cond_sess, x_T_np, alphas_cumprod, seq_desc, label=COND_LABEL, clip_x0=False)

        c_bin = f"alignment/ref_cond_y{COND_LABEL}_ddim{steps}.bin"
        c_png = f"alignment/ref_cond_y{COND_LABEL}_ddim{steps}.png"
        save_f32_bin(pt_cond_x0, ROOT_DIR / c_bin)
        save_png(pt_cond_x0, ROOT_DIR / c_png)
        c_err = {**compute_error_metrics(pt_cond_x0, ort_cond_x0), **pixel_diff_metrics(pt_cond_x0, ort_cond_x0)}
        print(f"[DDIM cond y={COND_LABEL} {steps:2d} steps] PyTorch vs ORT-CPU: MAE={c_err['mae']:.3e}, MaxAE={c_err['max_abs_err']:.3e}, MaxU8Diff={c_err['max_pixel_diff_u8']}")

        ddim_cases[f"cond_y{COND_LABEL}_ddim_{steps}"] = {
            "mode": "conditional",
            "steps": steps,
            "eta": 0.0,
            "clip_x0": False,
            "label": COND_LABEL,
            "timesteps": seq_desc,
            "ref_tensor_path": c_bin,
            "ref_image_path": c_png,
            "pytorch_vs_ort_cpu": c_err,
        }

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "shape": [1, 1, 28, 28],
        "dtype": "float32_le",
        "x_T_path": "alignment/x_T.bin",
        "schedule": {
            "timesteps": 1000,
            "beta_start": 1e-4,
            "beta_end": 0.02,
            "data_range": [-1.0, 1.0],
        },
        "uncond_weight_tag": uncond_weight_tag,
        "cond_weight_tag": cond_weight_tag,
        "single_step": {
            "unconditional": {
                "t": SINGLE_STEP_T,
                "label": None,
                "ref_tensor_path": f"alignment/ref_uncond_step_t{SINGLE_STEP_T}.bin",
                "pytorch_vs_ort_cpu": uncond_step_err,
            },
            "conditional": {
                "t": SINGLE_STEP_T,
                "label": COND_LABEL,
                "ref_tensor_path": f"alignment/ref_cond_step_t{SINGLE_STEP_T}_y{COND_LABEL}.bin",
                "pytorch_vs_ort_cpu": cond_step_err,
            },
        },
        "full_ddim": ddim_cases,
    }

    manifest_path = ALIGN_DIR / "alignment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved alignment manifest -> {manifest_path}")


if __name__ == "__main__":
    main()

