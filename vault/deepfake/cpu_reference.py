"""CPU reference for the pretrained deepfake classifier.

Model: dima806/deepfake_vs_real_image_detection (ViT-base, labels: Realism / Deepfake).
The same model runs on the GPU in gpu_runner.py (CUDA). This module is the CPU baseline used
for the CPU-vs-GPU comparison and as a local fallback when no GPU evidence is available.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from .. import config
from ..hashing import open_rgb

_LOCK = threading.Lock()
_CACHE: dict = {}


def model_limits() -> str:
    return ("The deepfake score is a model output (0-100%), not the percentage of manipulated pixels "
            "and not proof of authenticity. It is trained on specific generators and can miss new "
            "manipulation methods, compressed images, screenshots and heavy editing. Uncertain scores "
            "need human review.")


def _load(model_name: str) -> dict:
    with _LOCK:
        if model_name in _CACHE:
            return _CACHE[model_name]
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForImageClassification.from_pretrained(model_name)
        model.eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        entry = {
            "processor": processor,
            "model": model,
            "device": device,
            "id2label": {int(k): str(v) for k, v in model.config.id2label.items()},
        }
        _CACHE[model_name] = entry
        return entry


def fake_probability(logits, id2label: dict) -> tuple[float, str]:
    import torch

    probs = torch.softmax(logits.float(), dim=-1)[0]
    fake_index = None
    for index, name in id2label.items():
        lowered = name.lower()
        if any(token in lowered for token in ("fake", "manipulat", "artificial", "synthetic", "ai_generated", "ai-generated")):
            fake_index = index
            break
    if fake_index is None:
        fake_index = max(id2label.keys())
    return float(probs[fake_index].item()) * 100.0, id2label[fake_index]


def label_for(score: float, threshold: float, band: float) -> str:
    if score >= threshold + band:
        return "likely manipulated (deepfake)"
    if score <= threshold - band:
        return "likely genuine"
    return "uncertain (human review needed)"


def classify_paths(paths: list[str], model_name: str | None = None) -> list[dict]:
    """Classify a list of image paths on CPU (or CUDA if torch.cuda is available)."""
    import torch

    model_name = model_name or config.get("DEEPFAKE_MODEL", "dima806/deepfake_vs_real_image_detection")
    results: list[dict] = []
    try:
        bundle = _load(model_name)
    except Exception as exc:
        return [{"status": "model_unavailable", "score": None, "label": "not analysed (model unavailable)",
                 "error": f"{type(exc).__name__}: {str(exc)[:160]}", "model": model_name,
                 "timings_ms": {}, "device": "cpu"} for _ in paths]

    processor, model = bundle["processor"], bundle["model"]
    device = bundle["device"]
    torch.set_num_threads(max(1, min(8, (torch.get_num_threads() or 4))))

    for path in paths:
        started = time.perf_counter()
        try:
            image = open_rgb(path)
            inputs = processor(images=image, return_tensors="pt")
            preprocess_ms = round((time.perf_counter() - started) * 1000.0, 2)
        except Exception as exc:
            results.append({"status": "unsupported", "score": None, "label": "not analysed (unsupported image)",
                            "error": f"{type(exc).__name__}: {str(exc)[:160]}", "model": model_name,
                            "timings_ms": {}, "device": device})
            continue
        try:
            t_infer = time.perf_counter()
            with torch.no_grad():
                inputs = {key: value.to(device) for key, value in inputs.items()}
                logits = model(**inputs).logits
                if device == "cuda":
                    torch.cuda.synchronize()
            inference_ms = round((time.perf_counter() - t_infer) * 1000.0, 2)
            score, raw_label = fake_probability(logits.cpu(), bundle["id2label"])
            results.append({
                "status": "analyzed", "score": round(score, 2), "raw_label": raw_label,
                "model": model_name, "device": device, "error": "",
                "timings_ms": {"preprocess": preprocess_ms, "inference": inference_ms},
            })
        except Exception as exc:
            results.append({"status": "error", "score": None, "label": "not analysed (inference error)",
                            "error": f"{type(exc).__name__}: {str(exc)[:160]}", "model": model_name,
                            "timings_ms": {}, "device": device})
    return results
