"""Prepare real datasets for the vault.

Usage:
  python scripts/fetch_datasets.py                # all
  python scripts/fetch_datasets.py --what bench   # bench | social | simulated | deepfake_eval | all

Sources:
  * bench + social  : Openverse public API (Creative Commons licensed images, real URLs + licenses saved)
  * deepfake_eval   : HuggingFace dataset Hemg/AI-Generated-vs-Real-Images-Datasets (real vs AI images, with labels)
  * simulated_onion : copies of public CC images used as a clearly-labelled SIMULATED .onion resource
  * dark / manual_capture : folders are created empty (approved dark dataset / demo account captures are added by you)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vault import config  # noqa: E402
from vault.hashing import sha256_bytes  # noqa: E402

UA = "CS426-SecureDigitalWallet/1.0 (student project)"
OPENVERSE = "https://api.openverse.org/v1/images/"
HF_DATASET = "Hemg/AI-Generated-vs-Real-Images-Datasets"
EXT_BY_FORMAT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif", "BMP": ".bmp"}
MAX_BYTES = 12 * 1024 * 1024

BENCH_KEYWORDS = ["portrait", "landscape", "nature", "architecture", "street", "animal",
                  "flower", "city", "mountain", "beach", "food", "abstract"]
SOCIAL_KEYWORDS = ["selfie", "people", "portrait", "friends", "travel"]


def _validate(data: bytes) -> str:
    if len(data) > MAX_BYTES:
        raise ValueError("too large")
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        return EXT_BY_FORMAT.get((image.format or "").upper(), ".jpg")


def _openverse_items(keywords: list[str], wanted: int, seen: set[str]) -> list[dict]:
    items: list[dict] = []
    for keyword in keywords:
        for page in (1, 2, 3):
            if len(items) >= wanted:
                break
            try:
                response = requests.get(OPENVERSE, params={"q": keyword, "page_size": 20, "page": page},
                                        headers={"User-Agent": UA}, timeout=25)
                if response.status_code != 200:
                    print(f"  Openverse HTTP {response.status_code} for '{keyword}' page {page}")
                    break
                results = response.json().get("results", [])
            except Exception as exc:
                print(f"  Openverse error for '{keyword}': {exc}")
                break
            if not results:
                break
            for item in results:
                url = item.get("url")
                if not url or url in seen:
                    continue
                seen.add(url)
                items.append({
                    "url": url,
                    "landing": item.get("foreign_landing_url") or url,
                    "license": item.get("license") or "",
                    "source": item.get("source") or "",
                    "title": item.get("title") or "",
                })
                if len(items) >= wanted:
                    break
    return items


def _fetch_openverse_set(out_dir: Path, prefix: str, keywords: list[str], target: int, manifest: bool) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    rows: list[dict] = []
    start_index = 1
    if manifest and (out_dir / "manifest.csv").exists():
        with open(out_dir / "manifest.csv", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        start_index = len(rows) + 1
        seen = {row.get("url", "") for row in rows}
    remaining = target - len(rows)
    if remaining <= 0:
        print(f"  {out_dir.name}: already has {len(rows)} images")
        return len(rows)

    items = _openverse_items(keywords, remaining, set())
    print(f"  {out_dir.name}: {len(items)} candidate URLs from Openverse, downloading...")

    def download(position_item):
        position, item = position_item
        response = requests.get(item["url"], headers={"User-Agent": UA}, timeout=25)
        if response.status_code >= 400:
            raise RuntimeError(f"HTTP {response.status_code}")
        data = response.content
        ext = _validate(data)
        name = f"{prefix}{start_index + position:03d}{ext}"
        (out_dir / name).write_bytes(data)
        return {"path": name, "url": item["landing"], "post_ref": item["landing"], "license": item["license"],
                "label": "public_cc", "title": ((item["source"] + " — ") if item["source"] else "") + (item["title"] or "")[:70],
                "sha256": sha256_bytes(data)}

    added = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(download, (pos, item)): item for pos, item in enumerate(items)}
        results = []
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception:
                continue
    results.sort(key=lambda row: row["path"])
    rows.extend(results)
    added = len(results)

    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "url", "post_ref", "license", "label", "title", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"  {out_dir.name}: saved {len(rows)} images (added {added})")
    return len(rows)


def fetch_bench(target: int) -> None:
    print("Bench dataset (Openverse, CC):")
    _fetch_openverse_set(config.DATA_DIR / "datasets" / "bench", "bench_", BENCH_KEYWORDS, target, manifest=True)


def fetch_social(target: int) -> None:
    print("Social-media public dataset snapshot (Openverse, CC):")
    _fetch_openverse_set(config.DATA_DIR / "datasets" / "social", "social_", SOCIAL_KEYWORDS, target, manifest=True)


def fetch_simulated_onion(count: int = 8) -> None:
    print("Simulated .onion resource (copies of public CC bench images, clearly labelled SIMULATED):")
    bench = config.DATA_DIR / "datasets" / "bench"
    out = config.DATA_DIR / "datasets" / "simulated_onion"
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in bench.glob("bench_*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if len(images) < count:
        print("  Not enough bench images; run --what bench first.")
        return
    for index in range(count):
        src = images[-(index + 1)]
        (out / f"onion_{index + 1:02d}{src.suffix.lower()}").write_bytes(src.read_bytes())
    print(f"  saved {count} simulated .onion images to {out}")


def fetch_deepfake_eval(per_class: int = 8) -> None:
    print("Deepfake evaluation set (HuggingFace Hemg/AI-Generated-vs-Real-Images-Datasets):")
    out = config.DATA_DIR / "datasets" / "deepfake_eval"
    out.mkdir(parents=True, exist_ok=True)
    try:
        tree = requests.get(f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main?recursive=true",
                            headers={"User-Agent": UA}, timeout=25).json()
    except Exception as exc:
        print(f"  HuggingFace tree failed: {exc}")
        return
    files = [entry["path"] for entry in tree if entry.get("type") == "file"]
    real_files = [p for p in files if p.startswith("RealArt/") and p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    fake_files = [p for p in files if p.startswith("AiArtData/") and p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]

    rows: list[dict] = []
    for label, paths in (("real", real_files[:per_class]), ("fake", fake_files[:per_class])):
        target_dir = out / label
        target_dir.mkdir(parents=True, exist_ok=True)
        for position, remote in enumerate(paths, start=1):
            url = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{remote}"
            try:
                response = requests.get(url, headers={"User-Agent": UA}, timeout=40)
                if response.status_code >= 400:
                    raise RuntimeError(f"HTTP {response.status_code}")
                data = response.content
                ext = _validate(data)
                name = f"{label}_{position:02d}{ext}"
                (target_dir / name).write_bytes(data)
                rows.append({"path": f"{label}/{name}", "label": label, "url": url,
                             "dataset": HF_DATASET, "sha256": sha256_bytes(data)})
                time.sleep(0.1)
            except Exception as exc:
                print(f"  skip {remote[:60]}: {exc}")
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "url", "dataset", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"  saved {len(rows)} labelled images (real/fake) to {out}")


def prepare_empty_folders() -> None:
    datasets = config.DATA_DIR / "datasets"
    for name, note in {
        "dark": "Place the instructor-approved dark-web threat-intelligence dataset here (image files). "
                "The dark_dataset connector reads this folder; until then it is reported as unavailable.",
        "manual_capture": "Save images from public Instagram posts here using the demo account in your own browser "
                          "(edit profile -> Download your information also works for your own account). "
                          "Add manifest.csv with columns: path,url,post_ref,label,license.",
        "local_corpus": "Place an approved non-indexed corpus of images here. The local_corpus connector scans this folder.",
    }.items():
        folder = datasets / name
        folder.mkdir(parents=True, exist_ok=True)
        readme = folder / "README.txt"
        if not readme.exists():
            readme.write_text(note + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch/prepare real datasets")
    parser.add_argument("--what", default="all", choices=["all", "bench", "social", "simulated", "deepfake_eval"])
    parser.add_argument("--bench-count", type=int, default=240)
    parser.add_argument("--social-count", type=int, default=16)
    args = parser.parse_args()
    config.ensure_dirs()
    prepare_empty_folders()
    if args.what in ("all", "bench"):
        fetch_bench(args.bench_count)
    if args.what in ("all", "simulated"):
        fetch_simulated_onion()
    if args.what in ("all", "social"):
        fetch_social(args.social_count)
    if args.what in ("all", "deepfake_eval"):
        fetch_deepfake_eval()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
