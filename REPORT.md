# CS426 Assignment 3 — SecureDigitalWallet
## Technical report

Date: 2026-12-23 · Individual work · Stack: Python 3.12 / Flask / SQLite / mpi4py / PyTorch + CUDA / Pillow / NumPy

---

## 1. Overview

SecureDigitalWallet is a secure web-based digital image vault. A user registers private images, picks one image and
runs a **General Scan** (all four authorized source categories) or a **Custom Scan** (only selected sources). An MPI
job distributes the candidate matching across ranks. Every qualifying candidate (exact SHA-256 match or pHash
similarity ≥ 60%) receives a deepfake likelihood score from a pretrained classifier (CUDA on an NVIDIA GPU, saved
evidence loaded by SHA-256, CPU reference otherwise). Metadata forensics, a hash-linked audit trail and a
user-reviewed NCCIA evidence package complete the workflow.

```
Upload ─► validate (type/magic/size) ─► Fernet encrypt ─► SHA-256 + pHash ─► SQLite + audit record
                                                                                 │
Select image ─► General / Custom Scan ─► validate scope ─► connectors ─► candidate download/copy
                                                                                 │
                     MPI: Bcast fingerprint ─► Scatterv batches ─► worker hash+score ─► Gatherv results
                                                                                 │
                     exact or similarity ≥ 60% ─► CUDA/CPU deepfake score ─► EXIF forensics (GPS masked)
                                                                                 │
                     evidence ZIP ─► user review + consent ─► simulated submission ─► official NCCIA link
```

---

## 2. Environment

| Component | State on this machine | How the project handles it |
|---|---|---|
| OS / Python | Windows 11, Python 3.12 | Flask app, SQLite, hashing, forensics, evidence |
| NVIDIA GPU | **None** (AMD Radeon integrated; `torch.cuda.is_available()` = False) | CUDA runner (`preprocess.cu` + `gpu_runner.py` + Colab notebook) is built and ready; executed on Colab/lab GPU. Local scores use the CPU reference and are labelled as CPU |
| MPI | Windows mpi4py has no runtime (`msmpi.dll` missing). WSL Ubuntu: OpenMPI `mpiexec`, 12 cores, mpi4py 4.1.2, numpy, pillow | App launches `mpiexec` in WSL automatically (`MPI_LAUNCHER=auto`) |
| Deepfake model | `dima806/deepfake_vs_real_image_detection` cached and runnable on CPU | Default model, see `docs/model_card.md` |
| Network | HuggingFace, Openverse, archive.org reachable | Real datasets + live connectors; failures recorded as unavailable |

---

## 3. Implementation against the requirements

### 3.1 Secure interface, hashing and integrity
* Registration/login with hashed passwords (Werkzeug), Flask-Login sessions, CSRF protection on all forms.
* Upload validation: extension allow-list, size ≤ 10 MB, Pillow `verify()` + full decode (magic bytes), 32–12000 px,
  format allow-list, UUID image ID, UTC timestamp.
* Originals stored encrypted at rest (Fernet, key in `.env`, auto-generated on first run).
* SHA-256 (exact) and 64-bit pHash (`imagehash.phash`-compatible DCT algorithm, verified against `imagehash` in tests).
* Hash-linked audit log: `record_hash = SHA-256(prev_hash | payload_hash | ts | action)`. `verify_chain()` recomputes
  every link. The Audit page has a "Tamper record" demo: changing record N's stored text makes verification fail at
  record N with the reason ("record_hash does not match the record content").
* Deletion control removes the encrypted file, DB rows, scan job files and evidence ZIPs.
* Original integrity check on the image detail page recomputes SHA-256 + pHash from the stored encrypted original.

### 3.2 MPI distributed search
* `vault/mpi_worker.py` (mpi4py): rank 0 broadcasts a fixed 40-byte query fingerprint (`MPI_Bcast`: 32-byte SHA-256 +
  8-byte pHash), scatters candidate records with `MPI_Scatterv` (variable counts), workers compute SHA-256, pHash,
  Hamming distance and `similarity = 100 × (1 − HD/64)`, results return with `MPI_Gatherv`; per-rank compute times
  return with `MPI_Gather`; all stage timings use `MPI_Wtime`. Rank 0 writes the JSON result including result
  collection time.
* Scope validation (`vault/connectors/__init__.py`): General Scan = all sources; Custom Scan requires ≥ 1 valid
  source, rejects unknown IDs, filters connector output to the selected categories (reverse-search results are
  restricted to the surface/social categories in scope), and the MPI job only ever receives candidates from the
  validated scope.
* Sources: reverse image search (Google Vision Web Detection, SerpApi Google Lens), Openverse, Internet Archive,
  social dataset snapshot, Instagram demo account (official API), manual capture, local approved corpus, simulated
  `.onion` (labelled simulated), approved dark dataset. Unavailable/skipped sources are reported separately;
  failed downloads are recorded as **inaccessible**, not as no-match.
* Deduplication by source key; each candidate stores category, URL/post reference, dataset ID, similarity, timestamp.

### 3.3 CUDA GPU deepfake detection
* `vault/deepfake/preprocess.cu`: `resize_normalize_kernel` — parallel bilinear resize + normalization.
  Block = 256 threads (one thread per output pixel, 3 channels), grid = `(ceil(out_pixels/256), N)`; 224×224 output → 196 blocks per image.
* `vault/deepfake/gpu_runner.py`: compiles the kernel with `torch.utils.cpp_extension.load_inline`, moves the batch
  H2D, launches the kernel, runs the ViT classifier on `cuda`, copies scores D2H, synchronizes with CUDA events and
  `torch.cuda.synchronize()`, records device name, CUDA/torch/cuDNN versions, kernel launch config, per-image
  H2D/kernel/inference/D2H times and a CPU baseline on the identical resize+normalization pipeline. Output is
  `gpu_evidence.json`, uploaded on the Benchmarks page; the adapter matches it to candidates by SHA-256.
* Execution evidence from this machine: the CUDA path is **not executed here** (no NVIDIA GPU). It is prepared for
  Google Colab (T4) via `colab_gpu_benchmark.ipynb` + `scripts/prepare_gpu_bundle.py`. The CPU reference runs the
  same model and is clearly labelled `device: cpu`.

### 3.4 Metadata forensics and NCCIA reporting
* EXIF camera make/model, lens, DateTimeOriginal/Digitized/File tag, software, GPS (masked to 0.1°), file time,
  format/size, evidence SHA-256, source URL, page/post reference, collection time.
* Flags: missing/stripped EXIF, missing camera model, missing EXIF timestamp, editing-software detected,
  EXIF timestamp inconsistency, EXIF vs file-time inconsistency, GPS present (masked) / GPS absent.
* GPS full values are removed before storing scan results, masked in the UI and excluded from the default evidence
  package. Only an explicit "authorized handling" export includes full GPS.
* Evidence ZIP: `complaint_package.json`, `report.html`, `images/`, `metadata/`, `audit/audit_log.json`,
  `audit/verification.json`, `MODEL_LIMITATIONS.txt`, `README.txt`. Marked **DRAFT — NOT SUBMITTED**.
* "Report to NCCIA": review page → explicit consent checkbox → local simulated submission record → link to the
  official NCCIA site. No network transmission of complaints or private evidence.

---

## 4. Test dataset (real data used)

| Set | Size | Source | Purpose |
|---|---|---|---|
| Bench | 160 CC images (+ manifest with URL, license, SHA-256) | Openverse API | MPI benchmark |
| Social snapshot | 16 CC images + manifest (source landing URL per image) | Openverse API | social-media source (dataset snapshot) |
| Deepfake evaluation | 8 real + 8 AI-generated labelled images | HuggingFace `Hemg/AI-Generated-vs-Real-Images-Datasets` | classifier accuracy / FP / FN |
| Simulated `.onion` | 8 CC images, labelled simulated | copies of bench images | lawful dark-web category test |
| Live scan query | `social_001.jpg` (1024×819 CC portrait, no EXIF/GPS) | Openverse | end-to-end real scan |

---

## 5. Correctness matrix (`python tests/test_cases.py`)

Isolated temporary workspace, offline mode, model disabled for determinism, **real 2-rank WSL MPI**.
Result: **58 passed, 0 failed**.

| Case | Expected | Result |
|---|---|---|
| pHash vs `imagehash.phash` | equal | PASS |
| Exact byte copy | SHA-256 match, 100% | PASS |
| Near copy (resize 480×360 + JPEG q65) | pHash ≥ 60% | PASS (matched) |
| Unrelated image | below 60% → no-match | PASS |
| Social repost (simulated Instagram post URL in manifest) | matched, category `social_media` | PASS |
| Simulated `.onion` crop/recompress | matched, `dark_web`, type `simulated` | PASS |
| Corrupt candidate file | recorded `inaccessible`, separate list | PASS |
| Missing EXIF/GPS synthetic query | flags `missing_or_stripped_exif`, `gps_absent`; no `gps_full` stored | PASS |
| Custom Scan, no sources / unknown source | rejected with message | PASS |
| Custom Scan restricted to `social_dataset` | only social candidates scanned | PASS |
| General Scan scope | all four categories present; no-consent reverse search skipped; missing keys/datasets unavailable; simulated labelled | PASS |
| MPI execution | `mpi4py` engine, 2 ranks, per-rank workload recorded | PASS |
| Deepfake adapter (model disabled) | qualifying only, `model_unavailable` label | PASS |
| Evidence ZIP | complaint/report/images/metadata/audit present, DRAFT, chain OK, GPS masked | PASS |
| Simulated NCCIA submission | consent required; local record only | PASS |
| Audit tampering | detected at the modified record; page shows FAILED | PASS |
| Upload validation | bad extension / fake bytes rejected | PASS |
| Original integrity + deletion | hash verifies; delete removes encrypted file + data | PASS |

Live real-model correctness cases (this machine): genuine photo → 2.71% ("likely genuine"); visually similar
different photo → 99.41% ("likely manipulated", model output); AI art → low scores (false negatives, see §7).

---

## 6. MPI performance evaluation

Dataset: 160 images (`data/datasets/bench`), same algorithm, 3 trials per configuration, OpenMPI in WSL, 12 cores.
Command: `python -m vault.benchmark --dataset data/datasets/bench --ranks 1,2,4 --trials 3`.
Raw data: `docs/benchmarks/mpi_benchmark_trials.csv`, summary: `mpi_benchmark_summary.csv`, graph: `mpi_benchmark.png`.

| Ranks (p) | Median MPI time Tp (s) | Median outer wall (s) | Speedup S = T1/Tp | Efficiency E = S/p × 100% | Comm. overhead % | Median imbalance % | Candidates per rank |
|---|---|---|---|---|---|---|---|
| 1 | 5.1842 | 6.3841 | 1.000 | 100.0% | 0.06% | 0.00% | [160] |
| 2 | 2.6337 | 3.7949 | 1.968 | 98.42% | 10.79% | 10.62% | [80, 80] |
| 4 | 1.4115 | 2.6198 | 3.673 | 91.82% | 14.81% | 14.69% | [40, 40, 40, 40] |

*Communication overhead* = (bcast + scatter + gather + collection) / total. *Imbalance* = (max − min rank compute) / max.
In the live scan (30 candidates, 4 ranks) MPI total was 0.698 s; rank compute times 0.260 / 0.322 / 0.697 / 0.327 s.

**Discussion**
* Speedup is close to linear up to 4 ranks because hashing (SHA-256 + DCT pHash on Pillow decode) is CPU-bound
  and independent per image.
* Efficiency drops from 98.4% to 91.8% at 4 ranks. The `gather_s` stage (0.4376 s in the live scan) is mostly
  rank 0 waiting at `MPI_Gatherv` for the slowest worker — it is imbalance, not transfer volume (the result records
  are ~160 bytes each). Per-image decode cost varies with image size/compression, so equal candidate counts do not
  mean equal compute time.
* Result collection and the final JSON write are serial on rank 0 (Amdahl-type serial section), so speedup cannot be
  linear for large p. Startup cost of the WSL `mpiexec` process appears in the outer wall time (~1.2 s per run),
  not in MPI_Wtime, and is a fixed overhead that dominates small scans.
* The rank-0 worker also processes candidates; a dedicated coordinator rank would increase efficiency slightly at
  the cost of one less worker.

### CPU vs CUDA
* GPU evidence has not been produced on this PC (no NVIDIA GPU). `gpu_runner.py` measures H2D, kernel, inference,
  D2H with CUDA events and synchronizes; it also runs the CPU baseline with identical resize+normalization.
* CPU reference measured here: preprocess 4.8–40 ms (first call 155 ms), inference ≈ 280–342 ms per image
  (ViT-base, float32, CPU). Run `prepare_gpu_bundle.py` → Colab notebook → upload `gpu_evidence.json`; the Benchmarks
  page then shows device, kernel launch config and the CPU vs GPU table/graph (`docs/benchmarks/cpu_vs_gpu.csv/png`).

---

## 7. Deepfake classifier evaluation (real data)

`python scripts/eval_deepfake.py` on the 16-image labelled set (threshold 50%, CPU):

| Truth | Count | Correct | Mean score | Notes |
|---|---|---|---|---|
| Real | 8 | 8 | 0.92% (0.11–5.27%) | all "likely genuine" |
| AI-generated art | 8 | 0 | 11.05% (0.29–40.12%) | all 8 false negatives (below 50%) |

Accuracy 50.0%, confusion: TN 8, TP 0, FP 0, FN 8. The model is trained for deepfake faces; these AI-art images are
out of domain. In the live scan, a visually similar *different* photo qualified under the 60% pHash rule (62.5%) and
received 99.41% — reported as a model output, not proof. These results show why the assignment asks to report false
positives/negatives and to treat 60% as a project rule, not an identity match.

---

## 8. Live end-to-end scan (real data, this machine)

Scan `a3fd9a2ca8fd48f0` (General Scan, 4 MPI ranks, keyword "portrait", query `social_001.jpg`):

* Scope: 10 sources → 4 OK, 4 unavailable, 2 skipped (Google Vision and SerpApi: consent not given / no keys;
  Instagram demo account: no token; Openverse: HTTP 429 rate limit → **unavailable**; local corpus and approved dark
  dataset empty → **unavailable**; simulated `.onion` → OK, labelled simulated).
* Candidates: 30 scanned by 4 MPI ranks (social snapshot 16, Internet Archive 6, simulated `.onion` 8).
* Results: 2 matches, 28 no-match, 0 inaccessible, 0 failed.
  * Match 1 — `social_001.jpg`: exact SHA-256 match, similarity 100%, deepfake 2.71% ("likely genuine"), CPU 342 ms.
  * Match 4 — `social_004.jpg`: similarity 62.5% (Hamming 24/64), not exact, deepfake 99.41% ("likely manipulated").
* Forensics: missing/stripped EXIF, missing camera model, missing EXIF timestamp, GPS absent → printed as flags;
  no GPS values stored.
* Evidence ZIP 432 KB; report review + consent created simulated submission; audit chain OK.

---

## 9. Limitations and ethics

* 60% pHash similarity is a project rule; it produced one visual false positive in the live scan.
* The classifier has 8/8 false negatives on out-of-domain AI art; scores are model outputs.
* No exhaustive web coverage; reverse-search results are limited by the search engine index and by consent.
* Instagram personal accounts have no official API route; automated scraping/unofficial login automation is not used.
* Metadata cannot establish uploader identity or current location; no deanonymization or tracking is attempted.
* Dark-web category uses a clearly labelled simulated resource (or an instructor-approved dataset).
* Originals encrypted at rest; GPS masked by default; deletion removes all related data.

---

## 10. Reproduce

```powershell
python scripts/fetch_datasets.py
python tests/test_cases.py
python -m vault.benchmark --dataset data/datasets/bench --ranks 1,2,4 --trials 3
python scripts/eval_deepfake.py
python app.py                                   # http://127.0.0.1:5000
python scripts/seed_demo.py demo demo1234 data/datasets/social/social_001.jpg
python scripts/prepare_gpu_bundle.py            # for Colab GPU run
```
