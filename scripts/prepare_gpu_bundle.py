"""Prepare gpu_bundle.zip for Google Colab / an NVIDIA GPU machine.

Usage:
  python scripts/prepare_gpu_bundle.py                     # deepfake_eval images (labelled real/fake)
  python scripts/prepare_gpu_bundle.py --scan <scan_id>     # query + matched candidates of a scan
  python scripts/prepare_gpu_bundle.py --limit 16

The bundle contains: gpu_runner.py, preprocess.cu (CUDA kernel), gpu_manifest.json and images/.
On Colab: unzip, then run  python gpu_runner.py --manifest gpu_manifest.json --out gpu_evidence.json
Upload the resulting gpu_evidence.json on the Benchmarks page of the vault app.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vault import config, db  # noqa: E402
from vault.hashing import sha256_file  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", default=None, help="scan id: bundle query + qualifying matches")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--out", default=str(ROOT / "gpu_bundle.zip"))
    args = parser.parse_args()

    entries: list[dict] = []  # {"sha256", "path", "name"}
    if args.scan:
        conn = db.get_conn()
        row = conn.execute("SELECT result_json FROM scans WHERE id = ?", (args.scan,)).fetchone()
        conn.close()
        if not row or not row["result_json"]:
            print("Scan not found or not finished.")
            return 1
        result = json.loads(row["result_json"])
        query_file = config.DATA_DIR / "jobs" / args.scan / ("query" + Path(result["query"]["original_name"]).suffix)
        if not query_file.exists():
            candidates = list((config.DATA_DIR / "jobs" / args.scan).glob("query*"))
            query_file = candidates[0] if candidates else None
        if query_file and query_file.exists():
            entries.append({"sha256": result["query"]["sha256"], "path": str(query_file), "name": f"query{query_file.suffix}"})
        for match in result.get("matches", []):
            path = config.resolve_path(match["local_path"])
            if path.exists():
                entries.append({"sha256": match["sha256"], "path": str(path), "name": f"match_{match['idx']}{path.suffix}"})
    else:
        dataset = config.DATA_DIR / "datasets" / "deepfake_eval"
        files = sorted(p for p in dataset.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for path in files[: args.limit]:
            entries.append({"sha256": sha256_file(path), "path": str(path), "name": f"{path.parent.name}_{path.name}"})

    if not entries:
        print("No images to bundle.")
        return 1

    runner = ROOT / "vault" / "deepfake" / "gpu_runner.py"
    kernel = ROOT / "vault" / "deepfake" / "preprocess.cu"
    manifest = {"model": config.get("DEEPFAKE_MODEL"), "threshold": config.get_float("DEEPFAKE_THRESHOLD", 50.0),
                "band": config.get_float("DEEPFAKE_UNCERTAIN_BAND", 10.0), "images": []}
    out_path = Path(args.out)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(runner, "gpu_runner.py")
        archive.write(kernel, "preprocess.cu")
        for entry in entries:
            archive.write(entry["path"], f"images/{entry['name']}")
            manifest["images"].append({"sha256": entry["sha256"], "path": f"images/{entry['name']}"})
        archive.writestr("gpu_manifest.json", json.dumps(manifest, indent=2))
        archive.writestr("RUN.txt",
                         "1. Unzip this bundle in the GPU environment (Google Colab: !unzip -q -o gpu_bundle.zip -d /content/sdw && cd /content/sdw)\n"
                         "2. pip install -U torch torchvision transformers pillow numpy\n"
                         "3. python gpu_runner.py --manifest gpu_manifest.json --out gpu_evidence.json\n"
                         "4. Download gpu_evidence.json and upload it on the vault Benchmarks page.\n")
    print(f"Wrote {out_path} with {len(entries)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
