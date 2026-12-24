"""Deepfake adapter used by the scan pipeline.

Order of preference for each qualifying candidate:
  1. Saved CUDA evidence (results/gpu_evidence.json produced by gpu_runner.py on an NVIDIA GPU),
     matched by the candidate's SHA-256.
  2. CPU reference inference with the same pretrained model (local fallback / baseline).
If the model cannot be loaded, the status is "model_unavailable" and the scan still completes.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import config
from . import cpu_reference

GPU_EVIDENCE_PATH = config.RESULTS_DIR / "gpu_evidence.json"
UNSUPPORTED_HINTS = ("unsupported", "cannot identify image", "decompression bomb", "truncated")


def load_gpu_evidence() -> dict:
    candidates = [GPU_EVIDENCE_PATH, config.ROOT / "gpu_evidence.json"]
    for path in candidates:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
    return {}


def _is_unsupported(error: str) -> bool:
    lowered = (error or "").lower()
    return any(hint in lowered for hint in ("unsupported", "cannot identify", "truncated", "decompression", "broken", "not a file"))


def analyze(qualifying: list[dict], threshold: float, band: float, model_name: str) -> dict:
    """qualifying: list of {"idx", "sha256", "path" (absolute)}. Returns {idx: detection dict}."""
    threshold = float(threshold)
    band = float(band)
    gpu = load_gpu_evidence()
    gpu_images = gpu.get("images", {}) if isinstance(gpu, dict) else {}
    gpu_device = (gpu.get("device") or {}).get("name") if gpu else None

    out: dict[int, dict] = {}
    cpu_queue: list[dict] = []

    if config.get("VAULT_DISABLE_MODEL") == "1" and not gpu_images:
        for item in qualifying:
            out[int(item["idx"])] = {
                "status": "model_unavailable", "score": None,
                "label": "not analysed (model disabled for this run)", "model": model_name,
                "threshold": threshold, "device": "", "timings_ms": {},
                "error": "VAULT_DISABLE_MODEL=1",
            }
        return out

    for item in qualifying:
        idx = int(item["idx"])
        entry = gpu_images.get(item["sha256"])
        if entry and entry.get("status") == "analyzed" and entry.get("score") is not None:
            score = float(entry["score"])
            out[idx] = {
                "status": "analyzed",
                "score": round(score, 2),
                "label": entry.get("label") or cpu_reference.label_for(score, threshold, band),
                "model": model_name,
                "threshold": threshold,
                "device": f"cuda ({gpu_device or 'NVIDIA GPU'}) — saved GPU runner evidence",
                "timings_ms": entry.get("timings_ms", {}),
                "cpu_ms": entry.get("cpu_ms"),
                "error": "",
            }
        elif entry and entry.get("status") == "unsupported":
            out[idx] = {"status": "unsupported", "score": None, "label": "not analysed (unsupported image)",
                        "model": model_name, "threshold": threshold, "device": "cuda", "timings_ms": {},
                        "error": entry.get("error", "")}
        else:
            cpu_queue.append(item)

    if cpu_queue:
        results = cpu_reference.classify_paths([item["path"] for item in cpu_queue], model_name)
        for item, result in zip(cpu_queue, results):
            idx = int(item["idx"])
            status = result.get("status", "error")
            score = result.get("score")
            if status == "analyzed" and score is not None:
                label = cpu_reference.label_for(float(score), threshold, band)
            elif status == "unsupported" or (status == "error" and _is_unsupported(result.get("error", ""))):
                status = "unsupported"
                label = "not analysed (unsupported image)"
            elif status == "model_unavailable":
                label = "not analysed (model unavailable)"
            else:
                label = "not analysed (inference error)"
            out[idx] = {
                "status": status,
                "score": score,
                "label": label,
                "model": result.get("model", model_name),
                "threshold": threshold,
                "device": result.get("device", "cpu"),
                "timings_ms": result.get("timings_ms", {}),
                "error": result.get("error", ""),
            }

    return out
