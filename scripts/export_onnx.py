"""
Export the unconditional (Task 1) and class-conditional (Task 2) MiniUNet
checkpoints to ONNX and verify numerical equivalence against PyTorch using
ONNX Runtime.

Usage:
    python scripts/export_onnx.py
"""

from __future__ import annotations

import importlib.util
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
import torch.nn.functional as F


ROOT_DIR = Path(__file__).resolve().parent.parent
UNCOND_PROJECT_DIR = ROOT_DIR.parent / "mini-ddpm-mnist"
COND_PROJECT_DIR = ROOT_DIR.parent / "mini-ddpm-conditional"
OUT_MODELS_DIR = ROOT_DIR / "models"


def load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _explicit_attention_forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Mathematically equivalent replacement for SelfAttention2d.forward that uses
    explicit MatMul + Scale + Softmax + MatMul instead of
    F.scaled_dot_product_attention so ONNX exports only standard operators
    supported by ONNX Runtime Web (WebGPU).
    """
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


def patch_attention_for_onnx(model: torch.nn.Module) -> None:
    if hasattr(model, "mid_attn"):
        model.mid_attn.forward = MethodType(_explicit_attention_forward, model.mid_attn)


def load_uncond_model(ckpt_path: Path) -> tuple[torch.nn.Module, dict, str]:
    unet_mod = load_module_from_path("uncond_unet", UNCOND_PROJECT_DIR / "core" / "unet.py")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = unet_mod.MiniUNet(
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        base_channels=cfg["base_channels"],
        time_dim=cfg["time_dim"],
    )
    if "ema_state_dict" in ckpt and isinstance(ckpt["ema_state_dict"], dict) and "ema_model" in ckpt["ema_state_dict"]:
        model.load_state_dict(ckpt["ema_state_dict"]["ema_model"])
        weight_tag = "ema_state_dict.ema_model"
    else:
        model.load_state_dict(ckpt["model_state_dict"])
        weight_tag = "model_state_dict"
    model.eval()
    return model, cfg, weight_tag


def load_cond_model(ckpt_path: Path) -> tuple[torch.nn.Module, dict, str]:
    unet_mod = load_module_from_path("cond_unet", COND_PROJECT_DIR / "core" / "unet.py")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("model_config", {})
    model = unet_mod.MiniUNet(**model_cfg)
    if "ema" in ckpt and isinstance(ckpt["ema"], dict) and "ema_model" in ckpt["ema"]:
        model.load_state_dict(ckpt["ema"]["ema_model"])
        weight_tag = "ema_model"
    elif "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        weight_tag = "raw_model"
    else:
        model.load_state_dict(ckpt)
        weight_tag = "state_dict"
    model.eval()
    return model, model_cfg, weight_tag


def export_single_file_onnx(
    model: torch.nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset_version: int = 17,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove stale external data if present from previous runs
    ext_data = Path(str(out_path) + ".data")
    if ext_data.exists():
        ext_data.unlink()

    export_kwargs = dict(
        f=str(out_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
    )
    # PyTorch 2.5+ accepts dynamo=False to guarantee legacy TorchScript export
    # with inline weights and clean standard ops.
    try:
        torch.onnx.export(model, dummy_inputs, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_inputs, **export_kwargs)

    # Ensure everything is packed into a single .onnx file (no external .data)
    if ext_data.exists():
        proto = onnx.load(str(out_path), load_external_data=True)
        onnx.save_model(proto, str(out_path), save_as_external_data=False)
        ext_data.unlink()

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)


def inspect_onnx_io(onnx_path: Path) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = [
        {"name": inp.name, "shape": list(inp.shape), "type": inp.type}
        for inp in sess.get_inputs()
    ]
    outputs = [
        {"name": out.name, "shape": list(out.shape), "type": out.type}
        for out in sess.get_outputs()
    ]
    proto = onnx.load(str(onnx_path))
    op_types = sorted({node.op_type for node in proto.graph.node})
    return {
        "inputs": inputs,
        "outputs": outputs,
        "opset_version": proto.opset_import[0].version if proto.opset_import else None,
        "op_types": op_types,
        "file_size_bytes": onnx_path.stat().st_size,
        "file_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
    }


def compute_error_metrics(ref: np.ndarray, pred: np.ndarray) -> dict:
    diff = np.abs(ref.astype(np.float64) - pred.astype(np.float64))
    return {
        "mae": float(diff.mean()),
        "max_abs_err": float(diff.max()),
        "rmse": float(np.sqrt(np.mean((ref.astype(np.float64) - pred.astype(np.float64)) ** 2))),
    }


def verify_uncond(orig_model: torch.nn.Module, onnx_path: Path) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    results = {}
    for batch_size, seed, t_vals in [
        (1, 2026, [999]),
        (4, 2026, [0, 250, 750, 999]),
    ]:
        gen = torch.Generator().manual_seed(seed)
        x_t = torch.randn((batch_size, 1, 28, 28), generator=gen, dtype=torch.float32)
        t = torch.tensor(t_vals, dtype=torch.int64)

        with torch.no_grad():
            pt_out = orig_model(x_t, t).cpu().numpy()

        ort_out = sess.run(
            ["pred_noise"],
            {"x_t": x_t.numpy(), "t": t.numpy()},
        )[0]
        results[f"batch_{batch_size}"] = {
            "timesteps": t_vals,
            **compute_error_metrics(pt_out, ort_out),
        }
    return results


def verify_cond(orig_model: torch.nn.Module, onnx_path: Path) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    results = {}
    for batch_size, seed, t_vals, y_vals in [
        (1, 2026, [999], [7]),
        (4, 2026, [0, 250, 750, 999], [0, 3, 7, 9]),
    ]:
        gen = torch.Generator().manual_seed(seed)
        x_t = torch.randn((batch_size, 1, 28, 28), generator=gen, dtype=torch.float32)
        t = torch.tensor(t_vals, dtype=torch.int64)
        y = torch.tensor(y_vals, dtype=torch.int64)

        with torch.no_grad():
            pt_out = orig_model(x_t, t, y).cpu().numpy()

        ort_out = sess.run(
            ["pred_noise"],
            {"x_t": x_t.numpy(), "t": t.numpy(), "y": y.numpy()},
        )[0]
        results[f"batch_{batch_size}"] = {
            "timesteps": t_vals,
            "labels": y_vals,
            **compute_error_metrics(pt_out, ort_out),
        }
    return results


def main() -> None:
    uncond_ckpt = UNCOND_PROJECT_DIR / "model" / "ddpm_mnist.pt"
    cond_ckpt = COND_PROJECT_DIR / "model" / "ddpm_cond_mnist.pt"
    uncond_onnx = OUT_MODELS_DIR / "unet_uncond.onnx"
    cond_onnx = OUT_MODELS_DIR / "unet_cond.onnx"

    print(f"[1/4] Loading unconditional checkpoint: {uncond_ckpt}")
    uncond_ref, uncond_cfg, uncond_weight_tag = load_uncond_model(uncond_ckpt)
    uncond_export, _, _ = load_uncond_model(uncond_ckpt)
    patch_attention_for_onnx(uncond_export)

    print(f"[2/4] Exporting unconditional ONNX ({uncond_weight_tag}) -> {uncond_onnx}")
    export_single_file_onnx(
        model=uncond_export,
        dummy_inputs=(
            torch.randn(1, 1, 28, 28, dtype=torch.float32),
            torch.tensor([999], dtype=torch.int64),
        ),
        out_path=uncond_onnx,
        input_names=["x_t", "t"],
        output_names=["pred_noise"],
        dynamic_axes={
            "x_t": {0: "batch"},
            "t": {0: "batch"},
            "pred_noise": {0: "batch"},
        },
        opset_version=17,
    )
    uncond_io = inspect_onnx_io(uncond_onnx)
    uncond_verify = verify_uncond(uncond_ref, uncond_onnx)
    print(f"      Size: {uncond_io['file_size_mb']} MB | Op types: {len(uncond_io['op_types'])}")
    print(f"      Verify (batch=1): MAE={uncond_verify['batch_1']['mae']:.3e}, MaxAE={uncond_verify['batch_1']['max_abs_err']:.3e}")
    print(f"      Verify (batch=4): MAE={uncond_verify['batch_4']['mae']:.3e}, MaxAE={uncond_verify['batch_4']['max_abs_err']:.3e}")

    print(f"[3/4] Loading conditional checkpoint: {cond_ckpt}")
    cond_ref, cond_cfg, cond_weight_tag = load_cond_model(cond_ckpt)
    cond_export, _, _ = load_cond_model(cond_ckpt)
    patch_attention_for_onnx(cond_export)

    print(f"[4/4] Exporting conditional ONNX ({cond_weight_tag}) -> {cond_onnx}")
    export_single_file_onnx(
        model=cond_export,
        dummy_inputs=(
            torch.randn(1, 1, 28, 28, dtype=torch.float32),
            torch.tensor([999], dtype=torch.int64),
            torch.tensor([7], dtype=torch.int64),
        ),
        out_path=cond_onnx,
        input_names=["x_t", "t", "y"],
        output_names=["pred_noise"],
        dynamic_axes={
            "x_t": {0: "batch"},
            "t": {0: "batch"},
            "y": {0: "batch"},
            "pred_noise": {0: "batch"},
        },
        opset_version=17,
    )
    cond_io = inspect_onnx_io(cond_onnx)
    cond_verify = verify_cond(cond_ref, cond_onnx)
    print(f"      Size: {cond_io['file_size_mb']} MB | Op types: {len(cond_io['op_types'])}")
    print(f"      Verify (batch=1): MAE={cond_verify['batch_1']['mae']:.3e}, MaxAE={cond_verify['batch_1']['max_abs_err']:.3e}")
    print(f"      Verify (batch=4): MAE={cond_verify['batch_4']['mae']:.3e}, MaxAE={cond_verify['batch_4']['max_abs_err']:.3e}")

    manifest = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "versions": {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "diffusion_schedule": {
            "timesteps": int(uncond_cfg.get("timesteps", 1000)),
            "beta_start": float(uncond_cfg.get("beta_start", 1e-4)),
            "beta_end": float(uncond_cfg.get("beta_end", 0.02)),
            "data_range": [-1.0, 1.0],
            "timestep_indexing": "0-indexed [0, T-1]",
            "ddim_clip_x0": {
                "unconditional": True,
                "conditional": False,
            },
        },
        "models": {
            "unconditional": {
                "path": "models/unet_uncond.onnx",
                "source_checkpoint": "../mini-ddpm-mnist/model/ddpm_mnist.pt",
                "weight_key": uncond_weight_tag,
                "num_params": sum(p.numel() for p in uncond_ref.parameters()),
                "config": uncond_cfg,
                **uncond_io,
                "python_ort_verification": uncond_verify,
            },
            "conditional": {
                "path": "models/unet_cond.onnx",
                "source_checkpoint": "../mini-ddpm-conditional/model/ddpm_cond_mnist.pt",
                "weight_key": cond_weight_tag,
                "num_params": sum(p.numel() for p in cond_ref.parameters()),
                "config": cond_cfg,
                **cond_io,
                "python_ort_verification": cond_verify,
            },
        },
    }

    manifest_path = OUT_MODELS_DIR / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved manifest -> {manifest_path}")


if __name__ == "__main__":
    main()

