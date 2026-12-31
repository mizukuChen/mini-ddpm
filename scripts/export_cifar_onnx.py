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


def compress_weights_to_fp16(
    onnx_model: onnx.ModelProto, min_elems: int = 1024
) -> tuple[onnx.ModelProto, int]:
    """Convert large FP32 initializers to FP16 and prepend Cast(to=FLOAT) nodes."""
    cast_nodes: list[onnx.NodeProto] = []
    new_initializers: list[onnx.TensorProto] = []
    converted_names: set[str] = set()

    for idx, init in enumerate(onnx_model.graph.initializer):
        num_elems = int(np.prod(init.dims)) if len(init.dims) > 0 else 1
        if init.data_type == onnx.TensorProto.FLOAT and num_elems >= min_elems:
            arr = onnx.numpy_helper.to_array(init)
            fp16_name = f"{init.name}_fp16"
            fp16_init = onnx.numpy_helper.from_array(arr.astype(np.float16), name=fp16_name)
            new_initializers.append(fp16_init)
            cast_nodes.append(
                onnx.helper.make_node(
                    "Cast",
                    inputs=[fp16_name],
                    outputs=[init.name],
                    to=onnx.TensorProto.FLOAT,
                    name=f"cast_fp16_{idx}",
                )
            )
            converted_names.add(init.name)
        else:
            new_initializers.append(init)

    if converted_names:
        del onnx_model.graph.initializer[:]
        onnx_model.graph.initializer.extend(new_initializers)

        # Ensure converted names are not also listed in graph.input
        kept_inputs = [inp for inp in onnx_model.graph.input if inp.name not in converted_names]
        del onnx_model.graph.input[:]
        onnx_model.graph.input.extend(kept_inputs)

        existing_nodes = list(onnx_model.graph.node)
        del onnx_model.graph.node[:]
        onnx_model.graph.node.extend(cast_nodes + existing_nodes)

    return onnx_model, len(converted_names)


def export_single_file_onnx(
    model: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    fp16_weights: bool = False,
) -> tuple[list[str], int, int]:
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
    fp16_converted = 0
    if fp16_weights:
        onnx_model, fp16_converted = compress_weights_to_fp16(onnx_model, min_elems=1024)
    onnx.checker.check_model(onnx_model)
    # Ensure self-contained single file (no external .data sidecar)
    onnx.save_model(onnx_model, str(out_path), save_as_external_data=False)
    data_sidecar = Path(str(out_path) + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    ops = sorted({node.op_type for node in onnx_model.graph.node})
    return ops, len(onnx_model.graph.node), fp16_converted


def split_file_into_chunks(src_path: Path, chunk_size: int = 15 * 1024 * 1024) -> tuple[list[str], int]:
    """Split a large binary file into <=15 MiB chunks for CDN/GitHub compatibility."""
    data = src_path.read_bytes()
    chunks: list[str] = []
    for idx, offset in enumerate(range(0, len(data), chunk_size)):
        part_path = src_path.parent / f"{src_path.name}.part{idx}"
        part_path.write_bytes(data[offset : offset + chunk_size])
        chunks.append(f"models/{part_path.name}")
    return chunks, len(data)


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


def make_safe_ddim_timesteps(num_steps: int, t_max: int = 979) -> list[int]:
    if num_steps == 1:
        return [t_max]
    asc = [int(np.rint(t_max * i / (num_steps - 1))) for i in range(num_steps)]
    return list(reversed(asc))


def run_safe_cosine_ddim_ort(
    unet_sess: ort.InferenceSession,
    vae_sess: ort.InferenceSession,
    diffusion: GaussianDiffusion,
    x_T: np.ndarray,
    class_id: int,
    cfg_scale: float,
    num_steps: int,
    t_max: int = 979,
    x0_clamp: float = 5.0,
) -> np.ndarray:
    alphas_cumprod = diffusion.alphas_cumprod.cpu().numpy().astype(np.float64)
    timesteps = make_safe_ddim_timesteps(num_steps, t_max=t_max)
    x = x_T.astype(np.float32, copy=True)

    for idx, t in enumerate(timesteps):
        prev_t = timesteps[idx + 1] if idx + 1 < len(timesteps) else -1
        if cfg_scale == 0.0:
            eps = unet_sess.run(
                None,
                {"x_t": x, "t": np.array([t], dtype=np.int64), "y": np.array([10], dtype=np.int64)},
            )[0]
        elif cfg_scale == 1.0:
            eps = unet_sess.run(
                None,
                {"x_t": x, "t": np.array([t], dtype=np.int64), "y": np.array([class_id], dtype=np.int64)},
            )[0]
        else:
            x_pair = np.concatenate([x, x], axis=0)
            t_pair = np.array([t, t], dtype=np.int64)
            y_pair = np.array([class_id, 10], dtype=np.int64)
            out_pair = unet_sess.run(None, {"x_t": x_pair, "t": t_pair, "y": y_pair})[0]
            eps_cond, eps_uncond = out_pair[0:1], out_pair[1:2]
            eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

        alpha_bar_t = float(alphas_cumprod[t])
        sqrt_alpha_bar_t = math.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = math.sqrt(1.0 - alpha_bar_t)

        alpha_bar_prev = float(alphas_cumprod[prev_t]) if prev_t >= 0 else 1.0
        sqrt_alpha_bar_prev = math.sqrt(alpha_bar_prev)
        dir_coef = math.sqrt(max(1.0 - alpha_bar_prev, 0.0))

        x0_pred = (x - sqrt_one_minus_alpha_bar_t * eps) / sqrt_alpha_bar_t
        if x0_clamp is not None:
            x0_pred = np.clip(x0_pred, -x0_clamp, x0_clamp)
        x = (sqrt_alpha_bar_prev * x0_pred + dir_coef * eps).astype(np.float32)

    img = vae_sess.run(None, {"z_scaled": x})[0]
    return img.astype(np.float32)


def run_safe_cosine_ddim_pt(
    unet: nn.Module,
    vae_dec: nn.Module,
    diffusion: GaussianDiffusion,
    x_T: torch.Tensor,
    class_id: int,
    cfg_scale: float,
    num_steps: int,
    t_max: int = 979,
    x0_clamp: float = 5.0,
) -> np.ndarray:
    alphas_cumprod = diffusion.alphas_cumprod.cpu().numpy().astype(np.float64)
    timesteps = make_safe_ddim_timesteps(num_steps, t_max=t_max)
    x = x_T.clone()

    with torch.no_grad():
        for idx, t in enumerate(timesteps):
            prev_t = timesteps[idx + 1] if idx + 1 < len(timesteps) else -1
            t_pair = torch.tensor([t, t], dtype=torch.int64)
            y_pair = torch.tensor([class_id, 10], dtype=torch.int64)
            out_pair = unet(torch.cat([x, x], dim=0), t_pair, y_pair)
            eps_cond, eps_uncond = out_pair[0:1], out_pair[1:2]
            eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

            alpha_bar_t = float(alphas_cumprod[t])
            sqrt_alpha_bar_t = math.sqrt(alpha_bar_t)
            sqrt_one_minus_alpha_bar_t = math.sqrt(1.0 - alpha_bar_t)

            alpha_bar_prev = float(alphas_cumprod[prev_t]) if prev_t >= 0 else 1.0
            sqrt_alpha_bar_prev = math.sqrt(alpha_bar_prev)
            dir_coef = math.sqrt(max(1.0 - alpha_bar_prev, 0.0))

            x0_pred = (x - sqrt_one_minus_alpha_bar_t * eps) / sqrt_alpha_bar_t
            if x0_clamp is not None:
                x0_pred = torch.clamp(x0_pred, -x0_clamp, x0_clamp)
            x = sqrt_alpha_bar_prev * x0_pred + dir_coef * eps

        img = vae_dec(x)
    return img.cpu().numpy().astype(np.float32)


def main() -> None:
    unet_ckpt_path = (
        CIFAR_PROJECT_DIR
        / "runs"
        / "ldm_f2_cfg_c128_adagn_minsnr5_cosine_120k"
        / "last.pt"
    )
    vae_ckpt_path = CIFAR_PROJECT_DIR / "runs" / "vae_f2_16x16x4" / "best.pt"

    print(f"Loading U-Net EMA checkpoint: {unet_ckpt_path}")
    unet_ckpt = torch.load(unet_ckpt_path, map_location="cpu", weights_only=False)
    unet_cfg = unet_ckpt["config"]
    scale_factor = float(unet_ckpt["scale_factor"])

    unet = UNet.from_config(unet_cfg["model"])
    unet.load_state_dict(unet_ckpt["ema_state_dict"]["ema_model"])
    unet.eval()
    patched_attn = patch_all_attention_for_onnx(unet)
    unet_params = sum(p.numel() for p in unet.parameters())
    print(f"  UNet params={unet_params:,} | patched SelfAttention2d={patched_attn} | scale_factor={scale_factor}")

    print(f"Loading VAE checkpoint: {vae_ckpt_path}")
    vae_ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    vae = ConvVAE.from_config(vae_ckpt["config"]["model"])
    vae.load_state_dict(vae_ckpt["model_state_dict"])
    vae.eval()
    vae_dec = ScaledVaeDecoder(vae.decoder, scale_factor=scale_factor).eval()
    print(f"  VAE Decoder params={sum(p.numel() for p in vae_dec.parameters()):,}")

    # 1. Export UNet CFG (FP16-weight storage + FP32 compute)
    unet_onnx_path = OUT_MODELS_DIR / "unet_cifar_cfg.onnx"
    dummy_x = torch.randn(2, 4, 16, 16, dtype=torch.float32)
    dummy_t = torch.tensor([979, 979], dtype=torch.int64)
    dummy_y = torch.tensor([6, 10], dtype=torch.int64)
    unet_ops, unet_nodes, fp16_tensors = export_single_file_onnx(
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
        fp16_weights=True,
    )

    rng = np.random.default_rng(2026)
    unet_feeds = [
        {
            "x_t": rng.standard_normal((1, 4, 16, 16)).astype(np.float32),
            "t": np.array([979], dtype=np.int64),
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
    print(f"  Exported {unet_onnx_path.name}: {unet_mb:.2f} MB, {unet_nodes} nodes, fp16_weights={fp16_tensors}, ops={len(unet_ops)}")
    for m in unet_err:
        print(f"    ORT verify batch={m['batch_size']}: MAE={m['mae']:.3e}, MaxAE={m['max_ae']:.3e}")

    # 2. Export VAE Decoder (FP32)
    vae_onnx_path = OUT_MODELS_DIR / "vae_decoder_f2.onnx"
    dummy_z = torch.randn(1, 4, 16, 16, dtype=torch.float32)
    vae_ops, vae_nodes, _ = export_single_file_onnx(
        vae_dec,
        (dummy_z,),
        vae_onnx_path,
        input_names=["z_scaled"],
        output_names=["img"],
        dynamic_axes={"z_scaled": {0: "batch"}, "img": {0: "batch"}},
        fp16_weights=False,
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
        "model_stage": "Stage 6: c128 + AdaGN + Min-SNR-5 + Cosine 120k",
        "unet_params": unet_params,
        "weight_precision": "fp16_storage_fp32_compute",
        "t_max": 979,
        "x0_clamp": [-5.0, 5.0],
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
                "fp16_weight_tensors": fp16_tensors,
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

    # 3. Generate alignment fixture for end-to-end JS verification (Safe Cosine DDIM, t_max=979, x0_clamp=5.0)
    OUT_ALIGN_DIR.mkdir(parents=True, exist_ok=True)
    stale_ref = OUT_ALIGN_DIR / "ref_cfg2_y6_ddim20.bin"
    if stale_ref.exists():
        stale_ref.unlink()

    diff_cfg = unet_cfg["diffusion"]
    diffusion = GaussianDiffusion(
        timesteps=int(diff_cfg["timesteps"]),
        beta_start=float(diff_cfg["beta_start"]),
        beta_end=float(diff_cfg["beta_end"]),
        schedule=str(diff_cfg.get("schedule", "cosine")),
    )
    gen = torch.Generator(device="cpu").manual_seed(2026)
    x_T = torch.randn((1, 4, 16, 16), generator=gen, dtype=torch.float32)

    unet_sess = ort.InferenceSession(str(unet_onnx_path), providers=["CPUExecutionProvider"])
    vae_sess = ort.InferenceSession(str(vae_onnx_path), providers=["CPUExecutionProvider"])

    ref_img_ort = run_safe_cosine_ddim_ort(
        unet_sess, vae_sess, diffusion, x_T.numpy(), class_id=6, cfg_scale=2.5, num_steps=20, t_max=979, x0_clamp=5.0
    )
    ref_img_pt = run_safe_cosine_ddim_pt(
        unet, vae_dec, diffusion, x_T, class_id=6, cfg_scale=2.5, num_steps=20, t_max=979, x0_clamp=5.0
    )
    e2e_diff = np.abs(ref_img_pt - ref_img_ort)
    print(
        f"  End-to-end PyTorch FP32 vs ORT FP16-weight (20 steps, CFG s=2.5): "
        f"MAE={e2e_diff.mean():.3e}, MaxAE={e2e_diff.max():.3e}"
    )

    x_T.numpy().astype("<f4").tofile(OUT_ALIGN_DIR / "x_T.bin")
    ref_img_ort.astype("<f4").tofile(OUT_ALIGN_DIR / "ref_cfg25_y6_ddim20.bin")
    align_manifest = {
        "x_T": {"file": "alignment/x_T.bin", "shape": [1, 4, 16, 16], "dtype": "float32"},
        "ref_cfg25_y6_ddim20": {
            "file": "alignment/ref_cfg25_y6_ddim20.bin",
            "shape": [1, 3, 32, 32],
            "dtype": "float32",
            "class_id": 6,
            "class_name": "frog",
            "cfg_scale": 2.5,
            "steps": 20,
            "schedule": "cosine",
            "t_max": 979,
            "x0_clamp": [-5.0, 5.0],
        },
    }
    with (OUT_ALIGN_DIR / "alignment_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(align_manifest, f, indent=2)

    # 4. Split large UNet ONNX into <=15 MiB chunks for fast CDN download & GitHub <50MB compliance
    chunk_size = 15 * 1024 * 1024
    chunks, unet_total_bytes = split_file_into_chunks(unet_onnx_path, chunk_size=chunk_size)
    manifest["models"]["unet"]["chunks"] = chunks
    manifest["models"]["unet"]["total_bytes"] = unet_total_bytes
    manifest["models"]["unet"]["chunk_bytes"] = chunk_size
    manifest["models"]["vae_decoder"]["total_bytes"] = vae_onnx_path.stat().st_size
    with (OUT_MODELS_DIR / "model_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    unet_onnx_path.unlink()
    print(f"Split {unet_onnx_path.name} into {len(chunks)} chunks ({unet_total_bytes:,} bytes) and removed unsplit file.")
    print(f"Saved manifest and alignment fixtures to {OUT_MODELS_DIR} and {OUT_ALIGN_DIR}")


if __name__ == "__main__":
    main()
