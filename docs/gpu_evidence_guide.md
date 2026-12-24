# Guide: Creating a Better `gpu_evidence.json`

`gpu_evidence.json` stores CUDA preprocessing (`resize_normalize_kernel`) and GPU deepfake inference results produced by `vault/deepfake/gpu_runner.py` on an NVIDIA GPU.

The FastAPI application uses this file in two places:
1. **Scan pipeline (`vault/deepfake/adapter.py`)** — matches each qualifying scan candidate by exact **SHA-256** and uses the saved CUDA score/timings instead of falling back to CPU.
2. **Dashboards (`/gpu` and `/benchmarks`)** — visualizes device metadata, CUDA kernel launch geometry, stage latency (`H2D → kernel → inference → D2H`), and CPU-vs-GPU speedup.

The sample `gpu_evidence.json` in the repo root only contains 2 images. Follow this guide to generate a richer, more accurate, and scan-matched `gpu_evidence.json`.

---

## 1. Choose the Right Images to Bundle

### Option A — Match your actual vault scans (best for live scan results)
Because the app looks up GPU results by **SHA-256**, bundling a finished scan guarantees every matched candidate in that scan gets a CUDA score:

```powershell
python scripts/prepare_gpu_bundle.py --scan <scan_id>
```

### Option B — Full labelled evaluation set (best for benchmarks & `/gpu` dashboard)
Fetch the labelled real/AI evaluation dataset and bundle all 16+ images for statistically meaningful CPU-vs-GPU timing and score distributions:

```powershell
python scripts/fetch_datasets.py
python scripts/prepare_gpu_bundle.py --limit 16
```

### Option C — Custom `gpu_manifest.json` (combine scans + custom test images)
You can build or extend `gpu_manifest.json` manually to include your own high-resolution photos, social reposts, or AI-generated samples:

```json
{
  "model": "dima806/deepfake_vs_real_image_detection",
  "threshold": 50.0,
  "band": 10.0,
  "images": [
    { "sha256": "<64-char lowercase hex sha256>", "path": "images/sample_real.jpg" },
    { "sha256": "<64-char lowercase hex sha256>", "path": "images/sample_ai.png" }
  ]
}
```

> **Tip:** Always hash the **exact bytes** stored in the vault or dataset (`python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('img.jpg').read_bytes()).hexdigest())"`). Re-saving or re-compressing an image changes its SHA-256 and breaks lookup matching.

---

## 2. Run on a Real NVIDIA GPU (Colab T4 / Lab / Cloud VM)

### Using Google Colab (`colab_gpu_benchmark.ipynb`)
1. Open `colab_gpu_benchmark.ipynb` in Google Colab.
2. Set **Runtime → Change runtime type → T4 GPU** (or L4 / A100 if available).
3. Run all cells, uploading `gpu_bundle.zip` when prompted.
4. Download the generated `gpu_evidence.json` from the final cell.

### Running directly on an NVIDIA Linux/Windows machine
```bash
unzip -q -o gpu_bundle.zip -d sdw_gpu
cd sdw_gpu
pip install -U ninja transformers pillow numpy
python gpu_runner.py --manifest gpu_manifest.json --out gpu_evidence.json
```

---

## 3. Best Practices for a Higher-Quality `gpu_evidence.json`

1. **Keep the CPU baseline enabled:**
   Do **not** pass `--no-cpu-baseline`. Running the same model on CPU and GPU for identical images populates `cpu_ms` and `cpu_score`, which powers the before/after speedup cards on `/gpu` and `/benchmarks`.
2. **Use at least 10–16+ diverse images:**
   A 2-image file has high timing variance (especially on the first image due to CUDA warmup). Larger batches give stable mean H2D, kernel, inference, and D2H timings.
3. **Include both genuine and AI-generated images (plus edge cases):**
   Mix clean originals, recompressed JPEGs, cropped copies, and synthetic images so you cover all three label bands:
   - `<= threshold - band` → **likely genuine**
   - `threshold ± band` (default `40–60`) → **uncertain (human review needed)**
   - `>= threshold + band` → **likely manipulated (deepfake)**
4. **Use realistic image resolutions:**
   Include standard camera/web resolutions (e.g., `800×600` to `4000×3000`) rather than pre-resized `224×224` thumbnails so `resize_normalize_kernel` actually exercises bilinear downsampling and H2D transfer.
5. **Keep model & threshold aligned with `.env`:**
   Use the same `DEEPFAKE_MODEL`, `DEEPFAKE_THRESHOLD`, and `DEEPFAKE_UNCERTAIN_BAND` values configured in `.env` so GPU evidence and CPU fallback scores remain directly comparable.
6. **Verify `nvidia-smi` and CUDA compilation:**
   Confirm `gpu_runner.py` prints `Device: <NVIDIA GPU>` and `Kernel launch (per image): grid=(196, 1), block=256 threads` with no fallback errors.

---

## 4. Upload and Verify in the FastAPI GUI

Start the app (`python app.py`) and upload `gpu_evidence.json` using any of these methods:

- **Neon GPU Dashboard:** Open `http://127.0.0.1:8000/gpu` and drag-and-drop `gpu_evidence.json` anywhere on the page.
- **Benchmarks Page:** Open `http://127.0.0.1:8000/benchmarks` and upload `gpu_evidence.json`.
- **API:**
  ```bash
  curl -X POST http://127.0.0.1:8000/api/upload \
    -H "Content-Type: application/json" \
    --data-binary @gpu_evidence.json
  ```

Uploading saves the file to `results/gpu_evidence.json` and automatically rebuilds the CPU-vs-GPU comparison artifacts (`docs/benchmarks/cpu_vs_gpu.*`).

---

## 5. Required Schema & Common Upload Errors

The `/api/upload` endpoint validates `gpu_evidence.json` before accepting it. Make sure your file includes:

```json
{
  "device": {
    "name": "Tesla T4",
    "capability": [7, 5],
    "cuda_runtime": "13.0",
    "torch": "2.x+cu...",
    "total_memory_mb": 14913
  },
  "model": "dima806/deepfake_vs_real_image_detection",
  "threshold": 50.0,
  "band": 10.0,
  "kernel": {
    "kernel": "resize_normalize_kernel",
    "block": [256, 1, 1],
    "grid_per_image": [196, 1, 1],
    "launches": 16,
    "output_size": [224, 224]
  },
  "images": {
    "<sha256>": {
      "status": "analyzed",
      "score": 98.4,
      "label": "likely manipulated (deepfake)",
      "timings_ms": { "h2d": 0.4, "kernel": 0.15, "inference": 22.1, "d2h": 0.18, "gpu_total": 22.83 },
      "cpu_ms": { "preprocess": 4.2, "inference": 395.0, "total": 399.2 },
      "cpu_score": 98.1
    }
  }
}
```

| Error message | Cause & fix |
|---|---|
| `missing 'device' with a name` | File wasn't produced by `gpu_runner.py` or was truncated. Re-run on an NVIDIA GPU. |
| `missing 'images' with entries` | Manifest had no valid images. Check `gpu_manifest.json` paths before zipping. |
| `no analysed images (status 'analyzed')` | All images failed to open or were unsupported formats. Use valid JPG/PNG/WEBP/BMP files. |
| Scan still shows CPU scores after upload | Candidate SHA-256 doesn't match keys in `images`. Bundle directly from the scan with `--scan <scan_id>`. |
