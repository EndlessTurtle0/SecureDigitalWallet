# SecureDigitalWallet

Secure web-based digital image vault with distributed image search (MPI), GPU deepfake detection (CUDA),
metadata forensics, hash-linked audit trail and a user-reviewed NCCIA evidence package.

> 60% perceptual similarity (or exact SHA-256) is a **project rule** that qualifies a candidate for deepfake
> analysis. It is not a validated identity match. The deepfake score is a **model output**, not the percentage of
> manipulated pixels and not proof of authenticity.

---

## 1. What is implemented

| Requirement | Where | Notes |
|---|---|---|
| Auth, upload validation (type, magic bytes, size, dimensions), image ID + timestamp | `app.py`, `vault/pipeline.py` | 10 MB limit, JPG/PNG/WEBP/BMP/GIF, 32–12000 px |
| Encrypted originals + deletion control | `vault/crypto_store.py`, `app.py` | Fernet key in `.env`; delete removes file + DB + scans |
| SHA-256 (exact) + 64-bit pHash (similarity = 100 × (1 − HD/64)) | `vault/hashing.py` | NumPy/Pillow only; matches `imagehash.phash` |
| Hash-linked audit log + tamper demonstration | `vault/audit.py`, `/audit` | `record_hash = SHA-256(prev_hash | payload_hash | ts | action)` |
| General Scan (all 4 categories) + Custom Scan (validated scope restriction) | `vault/connectors/`, `vault/pipeline.py` | Same 60% threshold; unavailable/skipped sources shown separately |
| MPI search: `MPI_Bcast` fingerprint, `MPI_Scatterv` batches, workers hash+score, `MPI_Gatherv` results, `MPI_Wtime` | `vault/mpi_worker.py`, `vault/search.py` | WSL/OpenMPI via `mpiexec`; serial fallback flagged in result |
| Reverse image search (real web finder) | `vault/connectors/google_vision.py`, `serpapi.py` | Google Vision Web Detection (free 1,000/month), SerpApi Google Lens (free 250/month); consent-gated |
| Surface web / social / deep web / dark web sources | `openverse.py`, `instagram_api.py`, `dataset_sources.py`, `archive_org.py` | Real sources + labelled simulated `.onion` |
| Pretrained deepfake classifier with provenance + threshold + uncertain band + unsupported handling | `vault/deepfake/cpu_reference.py`, `adapter.py` | `dima806/deepfake_vs_real_image_detection` (ViT, Realism/Deepfake) |
| CUDA preprocessing kernel + GPU inference + timing/evidence | `vault/deepfake/preprocess.cu`, `gpu_runner.py` | `load_inline` kernel `resize_normalize_kernel`; GPU evidence JSON loaded by SHA-256 |
| Metadata forensics (EXIF, camera, software, timestamps, GPS policy, flags) | `vault/forensics.py` | GPS masked by default; full GPS only on explicit authorized export |
| Evidence package ZIP + "Report to NCCIA" review/consent + simulated submission | `vault/evidence.py`, `/scan/<id>/report` | Nothing is transmitted automatically; links to official NCCIA site |
| PDC benchmark (1/2/4 ranks × 3 trials, speedup, efficiency, comm, load balance) + CPU vs GPU | `vault/benchmark.py`, `/benchmarks` | Outputs CSV, JSON, PNG graphs in `docs/benchmarks/` |
| Correctness test matrix | `tests/test_cases.py` | 58 checks, isolated temporary workspace |

---

## 2. Quick start (Windows, app on CPU)

```powershell
python -m pip install -r requirements.txt
python app.py
# or: python -m uvicorn app:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000 -> Register -> upload an image
# neon GPU dashboard: http://127.0.0.1:8000/gpu
```

On first run `.env` is created from `.env.example` with a random `FLASK_SECRET_KEY` and `VAULT_FERNET_KEY`.
No API keys are needed to use the app locally (sources without a key show status **unavailable**).

### MPI runtime

The app launches MPI automatically:

* **Windows + WSL (used here):** `mpiexec` (OpenMPI) + `mpi4py` inside WSL, 12 cores.
  One-time setup: `wsl -e bash -lc "sudo apt-get update && sudo apt-get install -y openmpi-bin libopenmpi-dev && python3 -m pip install --user --break-system-packages mpi4py numpy pillow"`
* **Native Windows:** install MS-MPI, then `mpiexec` works with `mpi4py`.
* **Linux/macOS:** `mpiexec` from OpenMPI/MPICH is used directly.
* If no MPI runtime exists the worker runs in flagged `serial-fallback` mode.

`MPI_LAUNCHER=auto|wsl|native|serial` in `.env` (default `auto`).

---

## 3. Add API keys at the end (`.env`)

```ini
GOOGLE_VISION_API_KEY=...   # Google Cloud project with "Cloud Vision API" enabled + billing (1,000 units/month free)
SERPAPI_KEY=...             # optional, free plan 250 searches/month (Google Lens local upload)
IG_DEMO_ACCESS_TOKEN=...    # optional, official Instagram API token of the Creator/Business demo account
IG_DEMO_USER_ID=...
IG_DISCOVERY_USERNAMES=     # optional, comma-separated public Creator/Business accounts (Business Discovery)
```

* Reverse search sends a copy of the query image to the external provider **only** when you tick the consent box in the scan form.
* Google Vision accepts image bytes, so local images work without hosting them.
* SerpApi uploads the image (compressed under 500 KB) to `https://serpapi.com/image` and searches with `engine=google_lens`.

### Instagram demo account (official routes only)

1. Switch the demo account to **Creator/Business** in Instagram.
2. Create a Meta developer app, generate a long-lived token with `instagram_business_basic` (own media).
3. Route A (`/me/media`): the demo account's own posts are hashed and compared.
4. Route B (Business Discovery): other public **Creator/Business** accounts (needs app roles in dev mode, App Review for production).
5. Route C (manual capture): log in with the demo account in your own browser, save public post images to
   `data/datasets/manual_capture/` with `manifest.csv` (`path,url,post_ref,label,license`).

Personal accounts have no official Meta API. Automated scraping / unofficial login automation is **not** implemented.

---

## 4. CUDA GPU runner (no NVIDIA GPU on this PC)

CUDA must run on an NVIDIA GPU: Google Colab (T4), an NVIDIA lab machine, or a CUDA cloud VM.

```powershell
# 1. Build the bundle (deepfake evaluation set, or a finished scan's query + matches)
python scripts/prepare_gpu_bundle.py
python scripts/prepare_gpu_bundle.py --scan <scan_id>
# 2. Upload gpu_bundle.zip + run colab_gpu_benchmark.ipynb on Colab (T4)
# 3. Upload the produced gpu_evidence.json on the Benchmarks page (/benchmarks)
```

`gpu_runner.py` compiles `preprocess.cu` (`resize_normalize_kernel`, block = 256 threads, grid = (ceil(out_pixels/256), N)),
does H2D → kernel → inference → D2H, synchronizes with CUDA events + `torch.cuda.synchronize()`, times CPU and GPU
on identical images, and writes `gpu_evidence.json`. The app uses those scores automatically for any candidate whose
SHA-256 matches. Without saved GPU evidence, scores come from the same model on CPU and are labelled as CPU.

GPU evidence JSON can also be uploaded on the app's **Benchmarks** page (`/benchmarks`) or dragged onto `/gpu`.
See **[docs/gpu_evidence_guide.md](docs/gpu_evidence_guide.md)** for a full guide on creating a higher-quality, scan-matched `gpu_evidence.json`.

**FastAPI GUI & neon GPU dashboard (`app.py`):** the full application runs on FastAPI (vault, upload, image detail and integrity check, delete, General/Custom scan, scan result, evidence ZIP, NCCIA report review, audit trail, benchmarks, and the neon GPU dashboard at `/gpu`).

```bash
python app.py
# or: python -m uvicorn app:app --host 127.0.0.1 --port 8000
# vault + full GUI: http://127.0.0.1:8000
# neon GPU page:    http://127.0.0.1:8000/gpu
```

API: `GET /api/data`, `GET /api/evidence/raw`, `POST /api/upload` (raw JSON body), `GET /health`.

---

## 5. Real datasets

```powershell
python scripts/fetch_datasets.py              # all (~160-240 CC images, social snapshot, simulated onion, 16 labelled real/AI images)
python scripts/fetch_datasets.py --what bench # only bench dataset
python -m vault.benchmark --dataset data/datasets/bench --ranks 1,2,4 --trials 3
python scripts/eval_deepfake.py               # classifier accuracy on the 16-image labelled set (CPU)
```

| Folder | Content | Source |
|---|---|---|
| `data/datasets/bench` | ~160 Creative Commons images | Openverse API (`manifest.csv` keeps URL + license) |
| `data/datasets/social` | 16 CC public images as a labelled "social snapshot" | Openverse |
| `data/datasets/simulated_onion` | 8 CC images used as **simulated** `.onion` listings (clearly labelled) | copies of bench images |
| `data/datasets/deepfake_eval` | 8 real + 8 AI-generated images with labels | HuggingFace `Hemg/AI-Generated-vs-Real-Images-Datasets` |
| `data/datasets/local_corpus` | your approved non-indexed corpus | you |
| `data/datasets/dark` | instructor-approved dark-web threat-intel dataset | you (empty = source **unavailable**) |
| `data/datasets/manual_capture` | public Instagram posts saved with the demo account | you |

---

## 6. Tests

```powershell
python tests/test_cases.py
```

The test uses an isolated temporary workspace (`VAULT_DATA_DIR`) and covers: pHash/SHA-256 correctness, upload
validation, exact/near/unrelated/no-match/inaccessible/missing-metadata cases, General + Custom scope validation,
real 2-rank MPI run, deepfake adapter states, forensics flags, evidence ZIP contents, GPS masking, simulated NCCIA
submission with consent, deliberate audit tampering, deletion control.

---

## 7. Architecture

```
Browser (FastAPI + Jinja + CSRF + SessionMiddleware)
  │ upload / select Image / General Scan / Custom Scan
  ▼
FastAPI app ──► SQLite (users, images, audit_log, scans, candidates, detections, submissions)
  │
  ├─ hashing: SHA-256 + 64-bit pHash (numpy/Pillow)
  ├─ encrypted storage: Fernet (data/encrypted/*.enc)
  ├─ connectors (validated scope)
  │    google_vision / serpapi  → reverse image search (consent) → hits tagged social_media or surface_web
  │    openverse                → surface web (CC images)
  │    social_dataset, manual_capture, instagram_api → social media
  │    archive_org, local_corpus → deep web
  │    dark_dataset, simulated_onion → dark web (simulated labelled)
  ├─ MPI search (WSL mpiexec / mpi4py): Bcast fingerprint → Scatterv batches → workers → Gatherv → dedup
  ├─ deepfake adapter: saved CUDA evidence by SHA-256, else CPU reference (same pretrained model)
  └─ forensics → evidence ZIP (complaint_package.json, report.html, images, metadata, audit, limitations)
       → review + consent → simulated submission → official NCCIA link
```

```
app.py                     FastAPI routes (full GUI + /gpu dashboard + API)
vault/
  config.py db.py hashing.py audit.py crypto_store.py
  connectors/  base.py manifest.py openverse.py archive_org.py dataset_sources.py
               google_vision.py serpapi.py instagram_api.py __init__.py
  mpi_worker.py search.py pipeline.py forensics.py evidence.py benchmark.py
  deepfake/    cpu_reference.py adapter.py gpu_runner.py preprocess.cu
templates/ static/style.css static/gpu_dashboard.html
scripts/       fetch_datasets.py eval_deepfake.py prepare_gpu_bundle.py
tests/         test_cases.py
colab_gpu_benchmark.ipynb
docs/benchmarks/  mpi_benchmark_trials.csv, mpi_benchmark_summary.csv, mpi_benchmark.png, ...
PLAN.md  REPORT.md
```

---

## 8. Limitations and privacy rules

* Coverage is limited to the authorized sources enabled in a scan. No claim of exhaustive web coverage.
* Reverse search engines only return pages they indexed; a miss is not proof of absence. Expired CDN links are
  recorded as **inaccessible**, never as no-match.
* 60% similarity is a project rule (false positives and false negatives possible). Deepfake scores are model
  outputs; scores within ±10 of the threshold are **uncertain**.
* Metadata cannot establish uploader identity or current location. The system never deanonymizes or tracks people.
* GPS values are masked in the UI, stored results and default evidence package. Full GPS is only included when the
  handler explicitly requests an authorized export.
* Originals are encrypted at rest; only the owner's session can decrypt; deletion removes the encrypted file and data.
* Dark-web testing uses a labelled simulated resource (and an optional instructor-approved dataset). No live Tor access.
