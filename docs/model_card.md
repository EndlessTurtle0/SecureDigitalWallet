# Deepfake classifier — model card

## Model
| Field | Value |
|---|---|
| Name | `dima806/deepfake_vs_real_image_detection` |
| Source | HuggingFace Hub (https://huggingface.co/dima806/deepfake_vs_real_image_detection) |
| Architecture | `ViTForImageClassification` (ViT-base, patch 16, image size 224×224), fine-tuned from `google/vit-base-patch16-224-in21k` |
| Labels | `0 = Real`, `1 = Fake` |
| License | Apache-2.0 (per HuggingFace model metadata) |
| Pipeline tag | `image-classification` |
| Files cached | `config.json`, `preprocessor_config.json`, `model.safetensors` (≈343 MB) |

## Input requirements
* RGB image, any size; the image processor resizes to 224×224 and normalizes with mean = std = (0.5, 0.5, 0.5).
* The CUDA runner reproduces the same preprocessing with `preprocess.cu`: bilinear resize to 224×224, `x/255`,
  `(x − 0.5) / 0.5`, output layout NCHW float32.

## Score and decision rule
* **Score** = softmax probability of the `Fake` class × 100 (range 0–100%).
* **Default classification threshold** = 50% (configurable in `.env` / the scan form).
* **Uncertain band** = ±10 around the threshold → scores in 40–60% are reported as **uncertain (human review needed)**.
* `score ≥ threshold + band` → "likely manipulated (deepfake)"; `score ≤ threshold − band` → "likely genuine".
* The score is a **model output**, not the percentage of manipulated pixels and **not proof of authenticity**.

## Unsupported input handling
Corrupt, unreadable or non-image files are reported as `unsupported` ("not analysed (unsupported image)").
If the model cannot be loaded, the adapter reports `model_unavailable` and the scan still completes.

## Measured behaviour on real labelled data (CPU, this machine)
Evaluation set: `data/datasets/deepfake_eval` — 16 images from HuggingFace
`Hemg/AI-Generated-vs-Real-Images-Datasets` (8 real photos/art, 8 AI-generated art images).

| Metric | Value |
|---|---|
| Accuracy at threshold 50% | 50.0% |
| True negatives (real → real) | 8 / 8 (scores 0.11–5.27%) |
| True positives (fake → fake) | 0 / 8 |
| False negatives (AI art → real) | 8 / 8 (scores 0.29–40.12%) |
| False positives | 0 |
| CPU inference time | ≈270–340 ms per image (plus 5–155 ms preprocess) |

**Interpretation (reported honestly):** the classifier separates the real photos correctly, but it misses the
AI-generated art in this set (all 8 below 50%). The model is trained for deepfake face detection; general AI art is
out of its training domain. In the live scan, a near-duplicate/visually similar different photo (pHash 62.5%) scored
99.41% — a reminder that a high score is a model signal, not proof of manipulation. Both cases are shown in
`REPORT.md` and in the app's limitations section.

GPU timing evidence (kernel launch details, H2D/D2H, CPU vs GPU table) is produced by
`vault/deepfake/gpu_runner.py` on an NVIDIA GPU and loaded from `gpu_evidence.json`.
