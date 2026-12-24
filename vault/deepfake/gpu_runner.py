"""GPU runner: CUDA preprocessing kernel + pretrained deepfake classifier on an NVIDIA GPU.

Run on Google Colab (T4), an NVIDIA lab machine, or a CUDA cloud VM:

    python -m vault.deepfake.gpu_runner --manifest gpu_manifest.json --out results/gpu_evidence.json

Manifest format:
    {"model": "dima806/deepfake_vs_real_image_detection", "threshold": 50,
     "images": [{"sha256": "<hex>", "path": "<local image path>"}, ...]}

The output evidence JSON is loaded by the vault app (vault/deepfake/adapter.py):
   evidence["images"][sha256] -> {"score": 0-100, "label": ..., "timings_ms": {...}, "cpu_ms": {...}}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
KERNEL_BLOCK = 256


def _ensure_ninja() -> None:
    """torch.utils.cpp_extension needs the `ninja` build tool to compile the CUDA kernel."""
    import importlib.util
    import subprocess

    if importlib.util.find_spec("ninja") is None:
        print("Installing ninja (needed to compile the CUDA kernel)...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=True)


def build_extension():
    """Compile preprocess.cu with torch.utils.cpp_extension.load_inline (requires nvcc + CUDA)."""
    _ensure_ninja()
    from torch.utils.cpp_extension import load_inline

    cuda_source = (HERE / "preprocess.cu").read_text(encoding="utf-8")
    cpp_source = (
        "torch::Tensor resize_normalize(torch::Tensor images, int64_t out_h, int64_t out_w, "
        "double mean0, double mean1, double mean2, double std0, double std1, double std2);"
    )
    return load_inline(
        name="vault_preprocess_cuda",
        cpp_sources=[cpp_source],
        cuda_sources=[cuda_source],
        functions=["resize_normalize"],
        extra_cuda_cflags=["-O2"],
        verbose=False,
    )


def load_processor(model_name: str):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    model.eval()
    return processor, model


def _normalization(processor):
    size = getattr(processor, "size", {}) or {}
    out_h = int(size.get("height") or 224)
    out_w = int(size.get("width") or 224)
    mean = list(getattr(processor, "image_mean", [0.5, 0.5, 0.5]))
    std = list(getattr(processor, "image_std", [0.5, 0.5, 0.5]))
    return out_h, out_w, mean, std


def _fake_score(logits, id2label):
    probs = torch.softmax(logits.float(), dim=-1)[0]
    fake_index = None
    for index, name in id2label.items():
        lowered = str(name).lower()
        if any(token in lowered for token in ("fake", "manipulat", "artificial", "synthetic", "ai_generated", "ai-generated")):
            fake_index = int(index)
            break
    if fake_index is None:
        fake_index = max(int(k) for k in id2label)
    return float(probs[fake_index].item()) * 100.0


def _label_for(score: float, threshold: float, band: float) -> str:
    if score >= threshold + band:
        return "likely manipulated (deepfake)"
    if score <= threshold - band:
        return "likely genuine"
    return "uncertain (human review needed)"


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA deepfake runner")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", default="gpu_evidence.json")
    parser.add_argument("--model", default=None)
    parser.add_argument("--threshold", type=float, default=50.0)
    parser.add_argument("--band", type=float, default=10.0)
    parser.add_argument("--no-cpu-baseline", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA GPU is not available in this environment. Run this script on Google Colab (T4), "
              "an NVIDIA lab machine, or a CUDA cloud VM. CPU-only inference does not satisfy the "
              "CUDA requirement.", file=sys.stderr)
        return 2

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    model_name = args.model or manifest.get("model") or "dima806/deepfake_vs_real_image_detection"
    threshold = float(manifest.get("threshold", args.threshold))
    band = float(manifest.get("band", args.band))
    images = manifest.get("images", [])

    device = torch.device("cuda")
    processor, model = load_processor(model_name)
    model.to(device)
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    out_h, out_w, mean, std = _normalization(processor)

    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Model : {model_name} (labels: {id2label})")
    print("Compiling CUDA kernel (resize_normalize_kernel)...")
    extension = build_extension()
    out_pixels = out_h * out_w
    # The runner launches one image at a time: batch N = 1 -> grid.y = 1, grid.x = ceil(out_pixels / 256).
    # In preprocess.cu, grid.y = N also supports batched calls with one launch for N images.
    grid_x = (out_pixels + KERNEL_BLOCK - 1) // KERNEL_BLOCK
    kernel_info = {
        "kernel": "resize_normalize_kernel",
        "source": "vault/deepfake/preprocess.cu",
        "block": [KERNEL_BLOCK, 1, 1],
        "grid_per_image": [grid_x, 1, 1],
        "launches": len(images),
        "output_size": [out_h, out_w],
        "threads_per_pixel": 1,
        "ops_per_thread": "bilinear sampling, x/255, (x-mean)/std for 3 channels",
    }
    print(f"Kernel launch (per image): grid=({grid_x}, 1), block={KERNEL_BLOCK} threads, output={out_h}x{out_w}")

    cpu_model = None
    if not args.no_cpu_baseline:
        cpu_model = load_processor(model_name)[1]
        cpu_model.eval()

    evidence = {
        "device": {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "cuda_runtime": torch.version.cuda,
            "torch": torch.__version__,
            "cudnn": torch.backends.cudnn.version(),
            "total_memory_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)),
        },
        "model": model_name,
        "id2label": id2label,
        "threshold": threshold,
        "band": band,
        "kernel": kernel_info,
        "images": {},
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    from PIL import Image, ImageOps

    for entry in images:
        sha = entry["sha256"]
        path = entry["path"]
        try:
            pil = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as exc:
            evidence["images"][sha] = {"status": "unsupported", "score": None, "error": str(exc)[:160]}
            continue

        array = np.ascontiguousarray(np.asarray(pil, dtype=np.uint8))
        height, width = array.shape[0], array.shape[1]
        host_tensor = torch.from_numpy(array)  # [H, W, 3] uint8 on host

        # ---- Host -> Device ----
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gpu_images = host_tensor.to(device)  # H2D transfer
        torch.cuda.synchronize()
        h2d_ms = (time.perf_counter() - t0) * 1000.0

        # ---- CUDA kernel: parallel resize + normalize (timed with CUDA events) ----
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        pixel_values = extension.resize_normalize(
            gpu_images.unsqueeze(0), int(out_h), int(out_w),
            float(mean[0]), float(mean[1]), float(mean[2]),
            float(std[0]), float(std[1]), float(std[2]),
        )
        end_event.record()
        torch.cuda.synchronize()
        kernel_ms = start_event.elapsed_time(end_event)

        # ---- Classifier inference on GPU ----
        t1 = time.perf_counter()
        with torch.no_grad():
            logits = model(pixel_values=pixel_values).logits
        torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t1) * 1000.0

        # ---- Device -> Host ----
        t2 = time.perf_counter()
        score = _fake_score(logits.cpu(), id2label)
        torch.cuda.synchronize()
        d2h_ms = (time.perf_counter() - t2) * 1000.0

        result = {
            "status": "analyzed",
            "score": round(score, 2),
            "label": _label_for(score, threshold, band),
            "timings_ms": {
                "h2d": round(h2d_ms, 3),
                "kernel": round(kernel_ms, 3),
                "inference": round(inference_ms, 3),
                "d2h": round(d2h_ms, 3),
                "gpu_total": round(h2d_ms + kernel_ms + inference_ms + d2h_ms, 3),
            },
        }

        # ---- CPU baseline with identical resize + normalization ----
        if cpu_model is not None:
            try:
                t3 = time.perf_counter()
                resized = pil.resize((out_w, out_h), Image.Resampling.BILINEAR)
                cpu_array = np.asarray(resized, dtype=np.float32) / 255.0
                cpu_array = (cpu_array - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
                cpu_pixels = torch.from_numpy(np.ascontiguousarray(cpu_array.transpose(2, 0, 1))).unsqueeze(0)
                cpu_pre_ms = (time.perf_counter() - t3) * 1000.0
                t4 = time.perf_counter()
                with torch.no_grad():
                    cpu_logits = cpu_model(pixel_values=cpu_pixels).logits
                cpu_infer_ms = (time.perf_counter() - t4) * 1000.0
                result["cpu_ms"] = {
                    "preprocess": round(cpu_pre_ms, 3),
                    "inference": round(cpu_infer_ms, 3),
                    "total": round(cpu_pre_ms + cpu_infer_ms, 3),
                }
                result["cpu_score"] = round(_fake_score(cpu_logits, id2label), 2)
            except Exception as exc:
                result["cpu_error"] = str(exc)[:160]

        evidence["images"][sha] = result
        print(f"  {sha[:12]}…  score={result['score']:.2f}%  gpu={result['timings_ms']['gpu_total']:.1f} ms"
              + (f"  cpu={result['cpu_ms']['total']:.1f} ms" if "cpu_ms" in result else ""))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"Saved GPU evidence to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
