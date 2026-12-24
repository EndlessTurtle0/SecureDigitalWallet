"""MPI search worker (mpi4py).

Rank 0 coordinates:
  * MPI_Bcast   — broadcast the query fingerprint (32-byte SHA-256 + 8-byte pHash)
  * MPI_Scatterv — scatter the candidate batch (variable counts per rank)
  * workers      — SHA-256, pHash, Hamming distance and similarity for each candidate
  * MPI_Gatherv  — gather results back to rank 0
  * MPI_Wtime    — timings for every stage (including result collection)

Run with:  mpiexec -n 4 python3 -m vault.mpi_worker --job data/jobs/<id>/job.json --out data/jobs/<id>/mpi_result.json
Serial fallback (no MPI runtime): set VAULT_SERIAL=1.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

from .hashing import qualify, sha256_file, phash64, similarity

PATH_BYTES = 400
CAND_REC = 4 + PATH_BYTES  # uint32 idx + fixed-size UTF-8 relative path
RES_LEN = 256


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pack_candidate(item: dict) -> bytes:
    path = item["path"].encode("utf-8")[:PATH_BYTES]
    return struct.pack("<I", int(item["idx"])) + path + b"\x00" * (PATH_BYTES - len(path))


def _unpack_candidate(record: bytes) -> tuple[int, str]:
    idx = struct.unpack("<I", record[:4])[0]
    path = record[4:].rstrip(b"\x00").decode("utf-8", errors="replace")
    return idx, path


def _pack_result(result: dict) -> bytes:
    payload = json.dumps(result, separators=(",", ":")).encode("utf-8")
    if len(payload) > RES_LEN:
        result = dict(result)
        result["err"] = (result.get("err") or "")[:40]
        payload = json.dumps(result, separators=(",", ":")).encode("utf-8")[:RES_LEN]
    return payload + b" " * (RES_LEN - len(payload))


def _unpack_result(record: bytes) -> dict:
    return json.loads(bytes(record).decode("utf-8").strip())


def score_candidate(idx: int, rel_path: str, sha256: str, phash: str, threshold: float) -> dict:
    """Compute hashes and similarity for one candidate (same function on every rank and in serial mode)."""
    try:
        path = Path(rel_path)
        digest = sha256_file(path)
        candidate_hash = phash64(path)
        hd, sim = similarity(phash, candidate_hash)
        exact = digest == sha256
        return {
            "idx": idx, "sha256": digest, "phash": candidate_hash, "hd": hd, "sim": sim,
            "exact": exact, "st": "ok", "err": "",
            "qualifies": qualify(exact, sim, threshold),
        }
    except Exception as exc:  # corrupt / unsupported image must not stop the scan
        return {"idx": idx, "sha256": "", "phash": "", "hd": None, "sim": None,
                "exact": False, "st": "error", "err": str(exc)[:80], "qualifies": False}


def split_counts(total: int, ranks: int) -> list[int]:
    """Balanced contiguous partition of candidates across ranks."""
    base, extra = divmod(total, ranks)
    return [base + (1 if rank < extra else 0) for rank in range(ranks)]


def run_serial(job: dict, out_path: Path) -> dict:
    threshold = float(job.get("threshold", 60.0))
    query = job["query"]
    t0 = __import__("time").perf_counter()
    results = [score_candidate(int(c["idx"]), c["path"], query["sha256"], query["phash"], threshold)
               for c in job.get("candidates", [])]
    elapsed = round(__import__("time").perf_counter() - t0, 4)
    out = {
        "engine": "serial-fallback (no MPI runtime found)",
        "ranks": 1,
        "threshold": threshold,
        "query": query,
        "results": results,
        "per_rank": [{"rank": 0, "assigned": len(results), "processed": sum(1 for r in results if r["st"] == "ok"),
                      "failed": sum(1 for r in results if r["st"] != "ok"), "compute_s": elapsed}],
        "timings": {"total_s": elapsed, "bcast_s": 0.0, "scatter_s": 0.0, "compute_rank0_s": elapsed,
                    "gather_s": 0.0, "max_compute_s": elapsed},
        "lib_version": "none",
        "run_at": _now(),
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_mpi(job: dict, out_path: Path) -> None:
    import numpy as np
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    threshold = float(job.get("threshold", 60.0))
    query = job["query"]
    candidates = job.get("candidates", [])

    comm.Barrier()
    t_start = MPI.Wtime()

    # ---- 1. Broadcast the query fingerprint (fixed 40 bytes) ----
    fp = np.zeros(40, dtype=np.uint8)
    if rank == 0:
        fp[:32] = np.frombuffer(bytes.fromhex(query["sha256"]), dtype=np.uint8)
        fp[32:] = np.frombuffer(struct.pack(">Q", int(query["phash"], 16)), dtype=np.uint8)
    comm.Bcast([fp, MPI.UINT8_T], root=0)
    sha256 = bytes(fp[:32]).hex()
    query_phash = f"{struct.unpack('>Q', bytes(fp[32:]))[0]:016x}"
    t_bcast = MPI.Wtime()

    # ---- 2. Scatter candidate records (MPI_Scatterv, uneven counts allowed) ----
    counts_items = split_counts(len(candidates), size) if rank == 0 else None
    my_items = comm.bcast(counts_items, root=0)[rank]
    my_bytes = my_items * CAND_REC

    if rank == 0:
        send_buf = np.zeros(len(candidates) * CAND_REC, dtype=np.uint8)
        for position, item in enumerate(candidates):
            record = _pack_candidate(item)
            send_buf[position * CAND_REC:(position + 1) * CAND_REC] = np.frombuffer(record, dtype=np.uint8)
        counts = [n * CAND_REC for n in counts_items]
        displs = [sum(counts[:r]) for r in range(size)]
    else:
        send_buf = None
        counts = None
        displs = None

    my_buf = np.zeros(my_bytes, dtype=np.uint8)
    comm.Scatterv([send_buf, counts, displs, MPI.UINT8_T], [my_buf, my_bytes, MPI.UINT8_T], root=0)
    t_scatter = MPI.Wtime()

    # ---- 3. Workers compute SHA-256, pHash and similarity ----
    my_results = []
    for position in range(my_items):
        record = bytes(my_buf[position * CAND_REC:(position + 1) * CAND_REC])
        idx, rel_path = _unpack_candidate(record)
        my_results.append(score_candidate(idx, rel_path, sha256, query_phash, threshold))
    t_compute = MPI.Wtime()

    # ---- 4. Gather results (MPI_Gatherv) ----
    if rank == 0:
        recv_buf = np.zeros(len(candidates) * RES_LEN, dtype=np.uint8)
        recv_counts = [n * RES_LEN for n in counts_items]
        recv_displs = [sum(recv_counts[:r]) for r in range(size)]
    else:
        recv_buf = None
        recv_counts = None
        recv_displs = None

    my_out = np.zeros(my_items * RES_LEN, dtype=np.uint8)
    for position, result in enumerate(my_results):
        my_out[position * RES_LEN:(position + 1) * RES_LEN] = np.frombuffer(_pack_result(result), dtype=np.uint8)

    comm.Gatherv([my_out, my_items * RES_LEN, MPI.UINT8_T], [recv_buf, recv_counts, recv_displs, MPI.UINT8_T], root=0)
    t_gather = MPI.Wtime()

    # ---- 5. Gather per-rank compute times for load-balance reporting ----
    compute_times = comm.gather(t_compute - t_scatter, root=0)
    t_end = MPI.Wtime()

    if rank == 0:
        results: list[dict] = []
        for position in range(len(candidates)):
            record = bytes(recv_buf[position * RES_LEN:(position + 1) * RES_LEN])
            results.append(_unpack_result(record))
        results.sort(key=lambda item: item["idx"])

        per_rank = []
        for r in range(size):
            start = sum(counts_items[:r])
            mine = results[start:start + counts_items[r]]
            per_rank.append({
                "rank": r,
                "assigned": counts_items[r],
                "processed": sum(1 for item in mine if item["st"] == "ok"),
                "failed": sum(1 for item in mine if item["st"] != "ok"),
                "compute_s": round(float(compute_times[r]), 4),
            })

        out = {
            "engine": "mpi4py (MPI_Bcast + MPI_Scatterv + MPI_Gatherv)",
            "ranks": size,
            "threshold": threshold,
            "query": {"sha256": sha256, "phash": query_phash},
            "results": results,
            "per_rank": per_rank,
            "timings": {
                "total_s": round(float(t_end - t_start), 4),
                "bcast_s": round(float(t_bcast - t_start), 4),
                "scatter_s": round(float(t_scatter - t_bcast), 4),
                "compute_rank0_s": round(float(t_compute - t_scatter), 4),
                "gather_s": round(float(t_gather - t_compute), 4),
                "max_compute_s": round(float(max(compute_times)), 4),
                "gather_and_collect_s": round(float(t_end - t_gather), 4),
            },
            "lib_version": MPI.Get_library_version().splitlines()[0],
            "run_at": _now(),
        }
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="MPI candidate search worker")
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if os.environ.get("VAULT_SERIAL") == "1":
        run_serial(job, out_path)
        return 0

    try:
        from mpi4py import MPI  # noqa: F401
    except Exception:
        run_serial(job, out_path)
        return 0

    run_mpi(job, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
