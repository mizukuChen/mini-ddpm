"""
Export Task 8 CIFAR-10 class-conditional CFG UNet (EMA) and frozen VAE Decoder
(16x16x4, f=2) to self-contained single-file ONNX (opset 17) for WebGPU/WASM,
verify numerical equivalence with ONNX Runtime, and generate alignment fixtures.

Usage:
    python scripts/export_cifar_onnx.py
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path
from types import MethodType

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
CIFAR_PROJECT_DIR = ROOT_DIR.parent / "mini-ddpm-cifar"
OUT_MODELS_DIR = ROOT_DIR / "cifar" / "models"
OUT_ALIGN_DIR = ROOT_DIR / "cifar" / "alignment"

if str(CIFAR_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(CIFAR_PROJECT_DIR))

from src.diffusion import GaussianDiffusion  # noqa: E402
from src.models import ConvVAE, UNet  # noqa: E402


def _explicit_attention_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Standard MatMul + Scale + Softmax + MatMul replacement for SelfAttention2d."""
    b, c, h, w = x.shape
    qkv = self.qkv(self.norm(x))
    q, k, v = qkv.chunk(3, dim=1)

    q = q.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
    k = k.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
    v = v.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)

    scale = 1.0 / math.sqrt(self.head_dim)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    weights = F.softmax(scores, dim=-1)
    attn = torch.matmul(weights, v)

    attn = attn.transpose(2, 3).contiguous().view(b, c, h, w)
    return x + self.proj(attn)


def patch_all_attention_for_onnx(model: nn.Module) -> int:
    count = 0
    for m in model.modules():
        if m.__class__.__name__ == "SelfAttention2d":
            m.forward = MethodType(_explicit_attention_forward, m)
            count += 1
    return count


class ScaledVaeDecoder(nn.Module):
    """Wraps ConvVAE.decoder with inverse latent scaling (z = z_scaled / scale_factor)."""

    def __init__(self, decoder: nn.Module, scale_factor: float) -> None:
        super().__init__()
        self.decoder = decoder
        self.register_buffer(
            "inv_scale",
            torch.tensor(1.0 / float(scale_factor), dtype=torch.float32),
        )

    def forward(self, z_scaled: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_scaled * self.inv_scale)


def export_single_file_onnx(
    model: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
) -> tuple[list[str], int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_inputs,
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    onnx_model = onnx.load(str(out_path), load_external_data=True)
    onnx.checker.check_model(onnx_model)
    # Ensure self-contained single file (no external .data sidecar)
    onnx.save_model(onnx_model, str(out_path), save_as_external_data=False)
    data_sidecar = Path(str(out_path) + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    ops = sorted({node.op_type for node in onnx_model.graph.node})
    return ops, len(onnx_model.graph.node)


def verify_ort(
    pt_fn,
    onnx_path: Path,
    feeds_list: list[dict[str, np.ndarray]],
) -> list[dict[str, float]]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    metrics: list[dict[str, float]] = []
    for feed in feeds_list:
        with torch.no_grad():
            pt_out = pt_fn(feed).cpu().numpy()
        ort_out = sess.run(None, feed)[0]
        diff = np.abs(pt_out - ort_out)
        metrics.append(
            {
                "batch_size": int(next(iter(feed.values())).shape[0]),
                "mae": float(diff.mean()),
                "max_ae": float(diff.max()),
                "rmse": float(np.sqrt((diff**2).mean())),
            }
        )
    return metrics


def main() -> None:
    unet_ckpt_path = CIFAR_PROJECT_DIR / "runs" / "ldm_f2_16x16x4_cfg" / "ema.pt"
    vae_ckpt_path = CIFAR_PROJECT_DIR / "runs" / "vae_f2_16x16x4" / "best.pt"

    print(f"Loading U-Net EMA checkpoint: {unet_ckpt_path}")
    unet_ckpt = torch.load(unet_ckpt_path, map_location="cpu", weights_only=False)
    unet_cfg = unet_ckpt["config"]
    scale_factor = float(unet_ckpt["scale_factor"])

    unet = UNet.from_config(unet_cfg["model"])
    unet.load_state_dict(unet_ckpt["ema_state_dict"]["ema_model"])
    unet.eval()
    patched_attn = patch_all_attention_for_onnx(unet)
    print(f"  UNet params={sum(p.numel() for p in unet.parameters()):,} | patched SelfAttention2d={patched_attn} | scale_factor={scale_factor}")

    print(f"Loading VAE checkpoint: {vae_ckpt_path}")
    vae_ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    vae = ConvVAE.from_config(vae_ckpt["config"]["model"])
    vae.load_state_dict(vae_ckpt["model_state_dict"])
    vae.eval()
    vae_dec = ScaledVaeDecoder(vae.decoder, scale_factor=scale_factor).eval()
    print(f"  VAE Decoder params={sum(p.numel() for p in vae_dec.parameters()):,}")

    # 1. Export UNet CFG
    unet_onnx_path = OUT_MODELS_DIR / "unet_cifar_cfg.onnx"
    dummy_x = torch.randn(2, 4, 16, 16, dtype=torch.float32)
    dummy_t = torch.tensor([999, 999], dtype=torch.int64)
    dummy_y = torch.tensor([6, 10], dtype=torch.int64)
    unet_ops, unet_nodes = export_single_file_onnx(
        unet,
        (dummy_x, dummy_t, dummy_y),
        unet_onnx_path,
        input_names=["x_t", "t", "y"],
        output_names=["pred_noise"],
        dynamic_axes={
            "x_t": {0: "batch"},
            "t": {0: "batch"},
            "y": {0: "batch"},
            "pred_noise": {0: "batch"},
        },
    )

    rng = np.random.default_rng(2026)
    unet_feeds = [
        {
            "x_t": rng.standard_normal((1, 4, 16, 16)).astype(np.float32),
            "t": np.array([999], dtype=np.int64),
            "y": np.array([6], dtype=np.int64),
        },
        {
            "x_t": rng.standard_normal((2, 4, 16, 16)).astype(np.float32),
            "t": np.array([500, 500], dtype=np.int64),
            "y": np.array([6, 10], dtype=np.int64),
        },
    ]
    unet_err = verify_ort(
        lambda fd: unet(
            torch.from_numpy(fd["x_t"]),
            torch.from_numpy(fd["t"]),
            torch.from_numpy(fd["y"]),
        ),
        unet_onnx_path,
        unet_feeds,
    )
    unet_mb = unet_onnx_path.stat().st_size / (1024 * 1024)
    print(f"  Exported {unet_onnx_path.name}: {unet_mb:.2f} MB, {unet_nodes} nodes, ops={len(unet_ops)}")
    for m in unet_err:
        print(f"    ORT verify batch={m['batch_size']}: MAE={m['mae']:.3e}, MaxAE={m['max_ae']:.3e}")

    # 2. Export VAE Decoder
    vae_onnx_path = OUT_MODELS_DIR / "vae_decoder_f2.onnx"
    dummy_z = torch.randn(1, 4, 16, 16, dtype=torch.float32)
    vae_ops, vae_nodes = export_single_file_onnx(
        vae_dec,
        (dummy_z,),
        vae_onnx_path,
        input_names=["z_scaled"],
        output_names=["img"],
        dynamic_axes={"z_scaled": {0: "batch"}, "img": {0: "batch"}},
    )
    vae_feeds = [
        {"z_scaled": rng.standard_normal((1, 4, 16, 16)).astype(np.float32)},
        {"z_scaled": rng.standard_normal((2, 4, 16, 16)).astype(np.float32)},
    ]
    vae_err = verify_ort(
        lambda fd: vae_dec(torch.from_numpy(fd["z_scaled"])),
        vae_onnx_path,
        vae_feeds,
    )
    vae_mb = vae_onnx_path.stat().st_size / (1024 * 1024)
    print(f"  Exported {vae_onnx_path.name}: {vae_mb:.2f} MB, {vae_nodes} nodes, ops={len(vae_ops)}")
    for m in vae_err:
        print(f"    ORT verify batch={m['batch_size']}: MAE={m['mae']:.3e}, MaxAE={m['max_ae']:.3e}")

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "task": "Task 8: CIFAR-10 Class-Conditional LDM + CFG",
        "scale_factor": scale_factor,
        "null_class_id": 10,
        "classes": [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ],
        "diffusion": unet_cfg["diffusion"],
        "models": {
            "unet": {
                "file": "models/unet_cifar_cfg.onnx",
                "size_mb": round(unet_mb, 3),
                "nodes": unet_nodes,
                "op_types": unet_ops,
                "ort_verify": unet_err,
            },
            "vae_decoder": {
                "file": "models/vae_decoder_f2.onnx",
                "size_mb": round(vae_mb, 3),
                "nodes": vae_nodes,
                "op_types": vae_ops,
                "ort_verify": vae_err,
            },
        },
    }
    OUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_MODELS_DIR / "model_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # 3. Generate alignment fixture for end-to-end JS verification
    OUT_ALIGN_DIR.mkdir(parents=True, exist_ok=True)
    diff_cfg = unet_cfg["diffusion"]
    diffusion = GaussianDiffusion(
        timesteps=int(diff_cfg["timesteps"]),
        beta_start=float(diff_cfg["beta_start"]),
        beta_end=float(diff_cfg["beta_end"]),
        schedule=str(diff_cfg.get("schedule", "linear")),
    )
    gen = torch.Generator(device="cpu").manual_seed(2026)
    x_T = torch.randn((1, 4, 16, 16), generator=gen, dtype=torch.float32)
    with torch.no_grad():
        y_t = torch.tensor([6], dtype=torch.int64)
        latent_20 = diffusion.sample_ddim(
            model=unet,
            device=torch.device("cpu"),
            x_T=x_T,
            num_steps=20,
            eta=0.0,
            y=y_t,
            cfg_scale=2.0,
            null_class_id=10,
            clip_x0=False,
            amp=False,
            show_progress=False,
        )
        ref_img = vae_dec(latent_20)

    x_T.numpy().astype("<f4").tofile(OUT_ALIGN_DIR / "x_T.bin")
    ref_img.numpy().astype("<f4").tofile(OUT_ALIGN_DIR / "ref_cfg2_y6_ddim20.bin")
    align_manifest = {
        "x_T": {"file": "alignment/x_T.bin", "shape": [1, 4, 16, 16], "dtype": "float32"},
        "ref_cfg2_y6_ddim20": {
            "file": "alignment/ref_cfg2_y6_ddim20.bin",
            "shape": [1, 3, 32, 32],
            "dtype": "float32",
            "class_id": 6,
            "class_name": "frog",
            "cfg_scale": 2.0,
            "steps": 20,
        },
    }
    with (OUT_ALIGN_DIR / "alignment_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(align_manifest, f, indent=2)
    print(f"Saved manifest and alignment fixtures to {OUT_MODELS_DIR} and {OUT_ALIGN_DIR}")


if __name__ == "__main__":
    main()
