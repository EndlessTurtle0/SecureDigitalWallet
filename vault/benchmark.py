"""PDC performance evaluation.

MPI search: same candidate dataset + same matching algorithm for 1, 2, 4 (and optional 8) ranks,
at least 3 trials per configuration. Reports median wall-clock time (MPI_Wtime), speedup
S = T1/Tp, efficiency E = S/p*100, communication overhead and per-rank work / load balance.

CPU vs GPU: reads the saved GPU evidence (results/gpu_evidence.json from gpu_runner.py on an NVIDIA GPU)
and builds a comparison of preprocessing + inference + transfer times on identical images.

CLI:
  python -m vault.benchmark --dataset data/datasets/bench --ranks 1,2,4 --trials 3
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from . import config
from .hashing import phash64, sha256_file
from .search import run_mpi_job, worker_path_string

OUT_DIR = config.ROOT / "docs" / "benchmarks"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
GPU_EVIDENCE = config.RESULTS_DIR / "gpu_evidence.json"


def collect_candidates(dataset: Path, max_images: int) -> list[Path]:
    files = sorted(p for p in dataset.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return files[:max_images]


def run_mpi_benchmark(dataset: Path, ranks_list: list[int], trials: int, max_images: int = 300,
                      query_path: Path | None = None) -> dict:
    images = collect_candidates(dataset, max_images)
    if len(images) < 2:
        raise SystemExit(f"Benchmark dataset needs images: {dataset}")
    query_file = query_path if query_path else images[0]
    query = {"sha256": sha256_file(query_file), "phash": phash64(query_file)}
    job_dir = config.DATA_DIR / "jobs" / "bench"
    job_dir.mkdir(parents=True, exist_ok=True)

    candidates = []
    for position, path in enumerate(images, start=1):
        candidates.append({"idx": position, "path": worker_path_string(path)})
    job = {"scan_id": "bench", "threshold": config.get_float("SIMILARITY_THRESHOLD", 60.0),
           "query": query, "candidates": candidates}
    job_path = job_dir / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")

    rows = []
    for ranks in ranks_list:
        for trial in range(1, trials + 1):
            out_path = job_dir / f"mpi_result_p{ranks}_t{trial}.json"
            outer_start = time.perf_counter()
            result = run_mpi_job(job_path, out_path, ranks)
            outer_wall = time.perf_counter() - outer_start
            timings = result.get("timings", {})
            per_rank = result.get("per_rank", [])
            compute_times = [item.get("compute_s", 0.0) for item in per_rank] or [0.0]
            total = float(timings.get("total_s", 0.0))
            comm = float(timings.get("bcast_s", 0.0)) + float(timings.get("scatter_s", 0.0)) + float(timings.get("gather_s", 0.0)) + float(timings.get("gather_and_collect_s", 0.0))
            max_c, min_c = max(compute_times), min(compute_times)
            rows.append({
                "ranks": ranks, "trial": trial, "candidates": len(candidates),
                "engine": result.get("engine"), "launcher": result.get("launcher"),
                "mpi_total_s": round(total, 4), "outer_wall_s": round(outer_wall, 4),
                "bcast_s": timings.get("bcast_s", 0.0), "scatter_s": timings.get("scatter_s", 0.0),
                "compute_max_s": timings.get("max_compute_s", 0.0),
                "gather_s": timings.get("gather_s", 0.0), "collect_s": timings.get("gather_and_collect_s", 0.0),
                "comm_s": round(comm, 4),
                "imbalance_pct": round(((max_c - min_c) / max_c * 100.0) if max_c else 0.0, 2),
                "rank_counts": [item.get("assigned") for item in per_rank],
                "mpi_lib": result.get("lib_version", ""),
            })
            print(f"[P={ranks} trial={trial}] MPI total={total:.4f}s outer={outer_wall:.4f}s comm={comm:.4f}s")

    summary = []
    by_ranks: dict[int, list[dict]] = {}
    for row in rows:
        by_ranks.setdefault(row["ranks"], []).append(row)
    t1 = statistics.median([row["mpi_total_s"] for row in by_ranks[min(by_ranks)]]) if min(by_ranks) == 1 else None
    for ranks in sorted(by_ranks):
        group = by_ranks[ranks]
        med = statistics.median([row["mpi_total_s"] for row in group])
        med_outer = statistics.median([row["outer_wall_s"] for row in group])
        med_comm = statistics.median([row["comm_s"] for row in group])
        med_compute = statistics.median([row["compute_max_s"] for row in group])
        speedup = (t1 / med) if (t1 and med) else None
        summary.append({
            "ranks": ranks, "trials": len(group), "median_mpi_total_s": round(med, 4),
            "median_outer_wall_s": round(med_outer, 4),
            "median_comm_s": round(med_comm, 4),
            "comm_overhead_pct": round(med_comm / med * 100.0, 2) if med else None,
            "median_max_compute_s": round(med_compute, 4),
            "speedup_vs_P1": round(speedup, 3) if speedup else None,
            "efficiency_pct": round(speedup / ranks * 100.0, 2) if speedup else None,
            "median_imbalance_pct": round(statistics.median([row["imbalance_pct"] for row in group]), 2),
            "rank_counts": group[0]["rank_counts"],
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT_DIR / "mpi_benchmark_trials.csv", rows)
    _write_csv(OUT_DIR / "mpi_benchmark_summary.csv", summary)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_images": len(candidates), "trials": trials,
        "mpi_lib": rows[0]["mpi_lib"] if rows else "", "engine": rows[0]["engine"] if rows else "",
        "launcher": rows[0]["launcher"] if rows else "",
        "trials_rows": rows, "summary": summary,
    }
    (OUT_DIR / "mpi_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_mpi(summary)
    return payload


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in row.items()})


def _plot_mpi(summary: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    ranks = [row["ranks"] for row in summary]
    times = [row["median_mpi_total_s"] for row in summary]
    speedups = [row["speedup_vs_P1"] or 0 for row in summary]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ranks, times, marker="o", color="#1f6feb")
    axes[0].set_title("Median MPI wall-clock time")
    axes[0].set_xlabel("MPI ranks (p)")
    axes[0].set_ylabel("Time (seconds)")
    axes[0].set_xticks(ranks)
    axes[0].grid(alpha=0.3)

    axes[1].plot(ranks, speedups, marker="o", label="Measured speedup", color="#1f6feb")
    axes[1].plot(ranks, ranks, linestyle="--", label="Ideal linear", color="#888888")
    axes[1].set_title("Speedup S = T1 / Tp")
    axes[1].set_xlabel("MPI ranks (p)")
    axes[1].set_ylabel("Speedup")
    axes[1].set_xticks(ranks)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mpi_benchmark.png", dpi=130)
    plt.close(fig)


def build_cpu_gpu_comparison(evidence_path: Path | None = None) -> dict:
    """Summarize CPU vs GPU timings from saved GPU runner evidence."""
    path = evidence_path or GPU_EVIDENCE
    if not path.exists():
        return {"available": False, "note": f"No GPU evidence file at {path}. Run vault/deepfake/gpu_runner.py on an NVIDIA GPU "
                                             "(see colab_gpu_benchmark.ipynb) and upload results/gpu_evidence.json on the Benchmarks page."}
    evidence = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for sha, entry in (evidence.get("images") or {}).items():
        if entry.get("status") != "analyzed":
            continue
        gpu = entry.get("timings_ms") or {}
        cpu = entry.get("cpu_ms") or {}
        rows.append({
            "sha256": sha,
            "score_gpu": entry.get("score"),
            "gpu_h2d_ms": gpu.get("h2d"), "gpu_kernel_ms": gpu.get("kernel"),
            "gpu_inference_ms": gpu.get("inference"), "gpu_d2h_ms": gpu.get("d2h"),
            "gpu_total_ms": gpu.get("gpu_total"),
            "cpu_preprocess_ms": cpu.get("preprocess"), "cpu_inference_ms": cpu.get("inference"),
            "cpu_total_ms": cpu.get("total"),
            "cpu_score": entry.get("cpu_score"),
        })
    if not rows:
        return {"available": False, "note": "GPU evidence file has no analysed images."}

    def mean(key):
        values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
        return round(sum(values) / len(values), 2) if values else None

    summary = {
        "images": len(rows),
        "means_ms": {
            "gpu_h2d": mean("gpu_h2d_ms"), "gpu_kernel_preprocess": mean("gpu_kernel_ms"),
            "gpu_inference": mean("gpu_inference_ms"), "gpu_d2h": mean("gpu_d2h_ms"),
            "gpu_total": mean("gpu_total_ms"),
            "cpu_preprocess": mean("cpu_preprocess_ms"), "cpu_inference": mean("cpu_inference_ms"),
            "cpu_total": mean("cpu_total_ms"),
        },
        "device": evidence.get("device", {}),
        "kernel": evidence.get("kernel", {}),
        "model": evidence.get("model"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT_DIR / "cpu_vs_gpu.csv", rows)
    (OUT_DIR / "cpu_vs_gpu.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    _plot_cpu_gpu(summary)
    return {"available": True, "summary": summary, "rows": rows}


def _plot_cpu_gpu(summary: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    means = summary["means_ms"]
    labels = ["CPU preprocess", "CPU inference", "GPU H2D", "GPU kernel", "GPU inference", "GPU D2H"]
    keys = ["cpu_preprocess", "cpu_inference", "gpu_h2d", "gpu_kernel_preprocess", "gpu_inference", "gpu_d2h"]
    values = [means.get(key) or 0 for key in keys]
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(labels, values, color=["#d97706", "#d97706", "#1f6feb", "#1f6feb", "#1f6feb", "#1f6feb"])
    ax.set_ylabel("Mean time per image (ms)")
    ax.set_title("CPU vs CUDA (same pretrained model and identical images)")
    ax.bar_label(bars, fmt="%.1f", fontsize=8)
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "cpu_vs_gpu.png", dpi=130)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="MPI and CPU-vs-GPU benchmark")
    parser.add_argument("--dataset", default="data/datasets/bench")
    parser.add_argument("--ranks", default="1,2,4")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-images", type=int, default=300)
    parser.add_argument("--query", default=None)
    parser.add_argument("--cpu-gpu-only", action="store_true")
    args = parser.parse_args()

    ranks_list = [int(item) for item in args.ranks.split(",") if item.strip()]
    if not args.cpu_gpu_only:
        dataset = (config.ROOT / args.dataset).resolve() if not Path(args.dataset).is_absolute() else Path(args.dataset)
        payload = run_mpi_benchmark(dataset, ranks_list, args.trials, args.max_images,
                                    Path(args.query).resolve() if args.query else None)
        print(json.dumps(payload["summary"], indent=2))

    cmp = build_cpu_gpu_comparison()
    if cmp["available"]:
        print("CPU vs GPU means (ms):", json.dumps(cmp["summary"]["means_ms"]))
    else:
        print("CPU vs GPU:", cmp["note"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
