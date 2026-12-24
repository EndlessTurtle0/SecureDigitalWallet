"""Scan pipeline: scope validation -> connectors -> downloads -> MPI search -> CUDA/CPU deepfake -> forensics."""
from __future__ import annotations

import io
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import requests
from PIL import Image

from . import audit, config, crypto_store, db, forensics
from .connectors import (
    CATEGORY_LABELS, SOURCES_BY_ID, ConnectorError, allowed_categories,
    allowed_categories_for_source, validate_scope,
)
from .connectors.base import USER_AGENT
from .deepfake import adapter as deepfake_adapter
from .deepfake.cpu_reference import model_limits
from .hashing import qualify
from .search import run_mpi_job, worker_path_string

EXT_BY_FORMAT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif", "BMP": ".bmp"}
MAX_TOTAL_CANDIDATES = 120
MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024
DOWNLOAD_TIMEOUT = (4, 6)  # (connect, read) seconds
DOWNLOAD_WORKERS = 12


def _say(progress, stage: str, message: str, pct: int) -> None:
    """Report scan progress to the optional callback; never let UI reporting break the scan."""
    if progress:
        try:
            progress(stage, message, pct)
        except Exception:
            pass


def _image_ext(data: bytes) -> str:
    """Validate image bytes and return a safe file extension."""
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        fmt = (image.format or "").upper()
    return EXT_BY_FORMAT.get(fmt, ".img")


def _download(url: str) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT, headers=headers, allow_redirects=True) as response:
        if response.status_code >= 400:
            raise RuntimeError(f"HTTP {response.status_code}")
        chunks, total = [], 0
        for chunk in response.iter_content(65536):
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
                raise RuntimeError("file exceeds the 15 MB limit")
            chunks.append(chunk)
    return b"".join(chunks)


def run_scan(user_id: int, image_id: str, mode: str = "general", selected_ids: list[str] | None = None,
             keyword: str = "", consent_reverse: bool = False, deepfake_threshold: float | None = None,
             ranks: int | None = None, scan_id: str | None = None, progress=None) -> str:
    """Validate the scope, run the scan and return the scan id. Raises ValueError on invalid input.

    scan_id: reuse a pre-created 'running' scan row (for background runs).
    progress: optional callback(stage, message, pct) for live status.
    """
    mode = (mode or "general").lower()
    ids, errors = validate_scope(mode, list(selected_ids or []))
    if errors:
        raise ValueError("; ".join(errors))
    _say(progress, "validating", "Checking the scan scope…", 2)

    similarity_threshold = config.get_float("SIMILARITY_THRESHOLD", 60.0)
    model_name = config.get("DEEPFAKE_MODEL", "dima806/deepfake_vs_real_image_detection")
    df_threshold = float(deepfake_threshold if deepfake_threshold is not None else config.get_float("DEEPFAKE_THRESHOLD", 50.0))
    band = config.get_float("DEEPFAKE_UNCERTAIN_BAND", 10.0)
    ranks = int(ranks or config.get_int("MPI_RANKS", 4))
    keyword = (keyword or "").strip()[:60]
    scan_id = scan_id or uuid.uuid4().hex[:16]

    conn = db.get_conn()
    try:
        image = conn.execute("SELECT * FROM images WHERE id = ? AND user_id = ?", (image_id, user_id)).fetchone()
        if not image:
            raise ValueError("Image not found")
        scope = {"sources": ids, "keyword": keyword, "consent_reverse": bool(consent_reverse), "ranks": ranks}
        if conn.execute("SELECT id FROM scans WHERE id = ?", (scan_id,)).fetchone():
            conn.execute(
                "UPDATE scans SET user_id=?, image_id=?, mode=?, scope_json=?, status='running', started_at=?, finished_at=NULL, result_json=NULL WHERE id=?",
                (user_id, image_id, mode, json.dumps(scope), db.utcnow(), scan_id),
            )
        else:
            conn.execute(
                "INSERT INTO scans (id, user_id, image_id, mode, scope_json, status, started_at) VALUES (?,?,?,?,?,?,?)",
                (scan_id, user_id, image_id, mode, json.dumps(scope), "running", db.utcnow()),
            )
        audit.append(conn, "scan.started", {
            "scan_id": scan_id, "image_id": image_id, "mode": mode, "sources": ids, "keyword": keyword,
            "consent_reverse": bool(consent_reverse), "similarity_threshold": similarity_threshold,
            "deepfake_threshold": df_threshold, "ranks": ranks,
        }, user_id)
        conn.commit()

        result = _execute_scan(conn, user_id, image, scan_id, mode, ids, keyword, consent_reverse,
                               similarity_threshold, df_threshold, band, model_name, ranks, progress)
        conn.execute("UPDATE scans SET status = 'completed', finished_at = ?, result_json = ? WHERE id = ?",
                     (db.utcnow(), json.dumps(result), scan_id))
        conn.commit()
        return scan_id
    except Exception as exc:
        conn.execute("UPDATE scans SET status = 'failed', finished_at = ?, result_json = ? WHERE id = ?",
                     (db.utcnow(), json.dumps({"error": str(exc)}), scan_id))
        conn.commit()
        raise
    finally:
        conn.close()


def _execute_scan(conn, user_id: int, image, scan_id: str, mode: str, ids: list[str], keyword: str,
                  consent_reverse: bool, similarity_threshold: float, df_threshold: float, band: float,
                  model_name: str, ranks: int, progress=None) -> dict:
    started_at = db.utcnow()
    _say(progress, "sources", "Querying the selected sources…", 5)
    workdir = config.DATA_DIR / "jobs" / scan_id
    workdir.mkdir(parents=True, exist_ok=True)

    # Query image is decrypted only for this job directory (owner-authorized scan)
    query_bytes = crypto_store.load_decrypted(image["enc_name"])
    query_ext = _image_ext(query_bytes)
    query_path = workdir / f"query{query_ext}"
    query_path.write_bytes(query_bytes)
    query_sha, query_phash = image["sha256"], image["phash"]

    # ---- 1. Connectors (restricted to the validated scope) ----
    scope_categories = allowed_categories(ids)
    source_status: list[dict] = []
    raw_candidates: list[tuple[str, object]] = []
    seen: set[str] = set()
    total = 0

    for sid in ids:
        spec = SOURCES_BY_ID[sid]
        entry = {
            "id": sid, "label": spec["label"], "category": spec["category"],
            "category_label": CATEGORY_LABELS[spec["category"]], "type": spec["type"],
            "status": "ok", "count": 0, "message": "",
        }
        if spec["consent"] and not consent_reverse:
            entry.update(status="skipped", message="consent not given: the query image was not sent to this external reverse-search service")
            source_status.append(entry)
            continue
        if spec["env"] and not config.get(spec["env"]):
            entry.update(status="unavailable", message=f"{spec['env']} is not set in .env (add the key at the end)")
            source_status.append(entry)
            continue
        if config.get("VAULT_OFFLINE") == "1" and sid in ("openverse", "archive_org"):
            entry.update(status="unavailable", message="network sources are disabled in this run (VAULT_OFFLINE=1)")
            source_status.append(entry)
            continue
        allowed = allowed_categories_for_source(sid, scope_categories)
        if not allowed:
            entry.update(status="skipped", message="outside the selected scope")
            source_status.append(entry)
            continue

        ctx = SimpleNamespace(query_path=str(query_path), keyword=keyword, workdir=workdir,
                              limit=int(spec["limit"]), consent=bool(consent_reverse))
        _say(progress, "sources", f"Querying source: {spec['label'][:70]}…", 6 + int(14 * len(source_status) / max(1, len(ids))))
        try:
            found = spec["collect"](ctx)
        except ConnectorError as exc:
            entry.update(status="unavailable", message=str(exc)[:240])
            source_status.append(entry)
            continue
        except Exception as exc:
            entry.update(status="error", message=f"{type(exc).__name__}: {str(exc)[:200]}")
            source_status.append(entry)
            continue

        in_scope = [cand for cand in found if cand.category in allowed]
        kept = 0
        for cand in in_scope:
            if total >= MAX_TOTAL_CANDIDATES:
                break
            key = cand.key()
            if not key or key in seen:
                continue
            seen.add(key)
            raw_candidates.append((sid, cand))
            kept += 1
            total += 1
        entry["count"] = kept
        dropped = len(found) - len(in_scope)
        if kept == 0:
            if found and dropped:
                entry["message"] = f"returned {len(found)} candidates, all outside the selected scope"
            elif not found:
                entry["message"] = "source answered with 0 candidates for this keyword"
        elif dropped:
            entry["message"] = f"{dropped} results outside the selected scope were filtered out"
        source_status.append(entry)

    # ---- 2. Fetch candidates into the shared job folder (parallel) ----
    _say(progress, "fetch", f"Fetching {len(raw_candidates)} candidate images in parallel…", 22)
    ready: list[dict] = []
    inaccessible: list[dict] = []
    records: list[dict] = []
    for idx, (_sid, cand) in enumerate(raw_candidates, start=1):
        records.append({
            "idx": idx, "category": cand.category, "source_api": cand.source_api,
            "source_label": cand.source_label, "source_type": cand.source_type,
            "url": cand.url or cand.download_url or cand.local_path,
            "page_url": cand.page_url, "dataset_id": cand.dataset_id, "note": cand.note,
            "license": cand.license, "collected_at": db.utcnow(), "local_path": "",
            "status": "pending", "error": "",
            "_cand": cand,
        })

    def _fetch(record: dict) -> None:
        cand = record.pop("_cand")
        try:
            if cand.local_path:
                data = Path(cand.local_path).read_bytes()
            elif cand.download_url:
                data = _download(cand.download_url)
            else:
                raise RuntimeError("candidate has no source location")
            ext = _image_ext(data)
            dest = (workdir / f"cand_{record['idx']}{ext}").resolve()
            dest.write_bytes(data)
            record["local_path"] = dest.as_posix()
            record["status"] = "ready"
        except Exception as exc:
            record["status"] = "inaccessible"
            record["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"

    if records:
        done = 0
        total_fetch = len(records)
        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            futures = [pool.submit(_fetch, record) for record in records]
            for future in futures:
                future.result()
                done += 1
                if done == total_fetch or done % max(1, total_fetch // 10) == 0:
                    _say(progress, "fetch", f"Fetched {done} of {total_fetch} candidate images…", 22 + int(20 * done / total_fetch))
    for record in records:
        if record["status"] == "ready":
            ready.append(record)
        else:
            inaccessible.append(record)

    # ---- 3. MPI distributed search ----
    job = {
        "scan_id": scan_id, "threshold": similarity_threshold,
        "query": {"sha256": query_sha, "phash": query_phash},
        "candidates": [{"idx": r["idx"], "path": worker_path_string(config.resolve_path(r["local_path"]))} for r in ready],
    }
    job_path = workdir / "job.json"
    out_path = workdir / "mpi_result.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    _say(progress, "mpi", f"Running MPI distributed search on {ranks} ranks ({len(ready)} candidates)…", 45)
    mpi_result = run_mpi_job(job_path, out_path, ranks)
    by_idx = {int(item["idx"]): item for item in mpi_result.get("results", [])}

    matches: list[dict] = []
    no_match: list[dict] = []
    failed: list[dict] = []
    for record in ready:
        res = by_idx.get(record["idx"])
        if not res or res.get("st") != "ok":
            record.update(status="error", error=(res or {}).get("err", "worker returned no result"))
            failed.append(record)
            continue
        record.update(
            status="ok", sha256=res.get("sha256", ""), phash=res.get("phash", ""),
            hamming=res.get("hd"), similarity=res.get("sim"), exact=bool(res.get("exact")),
        )
        if qualify(record["exact"], record["similarity"] or 0.0, similarity_threshold):
            matches.append(record)
        else:
            no_match.append(record)

    # ---- 4. Deepfake analysis for qualifying candidates ----
    qualifying = [{"idx": r["idx"], "sha256": r["sha256"], "path": str(config.resolve_path(r["local_path"]))} for r in matches]
    _say(progress, "deepfake", f"Scoring deepfake likelihood for {len(qualifying)} match(es)…", 62)
    detections = deepfake_adapter.analyze(qualifying, df_threshold, band, model_name) if qualifying else {}
    _say(progress, "forensics", "Extracting metadata forensics and saving results…", 88)
    for record in matches:
        record["deepfake"] = detections.get(record["idx"], {
            "status": "not_analysed", "score": None, "label": "not analysed", "model": model_name,
            "threshold": df_threshold, "device": "", "error": "",
        })

    # ---- 5. Metadata forensics (GPS full values stripped before storage) ----
    forensics_query = forensics.strip_gps(forensics.extract(query_path, collection_time=image["created_at"]))
    for record in matches:
        path = config.resolve_path(record["local_path"])
        record["forensics"] = forensics.strip_gps(forensics.extract(
            path, source_url=record["url"], page_url=record["page_url"], collection_time=record["collected_at"]))

    # ---- 6. Persist candidates and detections ----
    candidate_ids: dict[int, int] = {}
    for record in ready + inaccessible:
        cursor = conn.execute(
            """INSERT INTO candidates (scan_id, idx, category, source_api, source_label, source_type, url, page_url,
               dataset_id, sha256, phash, hamming, similarity, exact, status, error, local_path, collected_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (scan_id, record["idx"], record["category"], record["source_api"], record["source_label"],
             record["source_type"], record["url"], record.get("page_url", ""), record.get("dataset_id", ""),
             record.get("sha256", ""), record.get("phash", ""), record.get("hamming"), record.get("similarity"),
             int(bool(record.get("exact"))) if record["status"] == "ok" else None, record["status"],
             record.get("error", ""), record.get("local_path", ""), record["collected_at"]),
        )
        record["candidate_id"] = int(cursor.lastrowid)
        candidate_ids[record["idx"]] = int(cursor.lastrowid)

    for record in matches:
        df = record["deepfake"]
        conn.execute(
            """INSERT INTO detections (scan_id, candidate_id, score, label, model, threshold, status, device, evidence_json, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (scan_id, record["candidate_id"], df.get("score"), df.get("label"), df.get("model"),
             df.get("threshold"), df.get("status"), df.get("device"), json.dumps(df, default=str), db.utcnow()),
        )
    inaccessible_ids = []
    for record in inaccessible:
        record["candidate_id"] = candidate_ids.get(record["idx"])
        inaccessible_ids.append(record)
    for record in failed:
        # ready-but-error candidates are already inserted as "ok" rows; update status to error
        conn.execute("UPDATE candidates SET status='error', error=? WHERE id=?", (record.get("error", ""), record["candidate_id"]))

    gpu_loaded = bool(deepfake_adapter.load_gpu_evidence())
    result = {
        "scan_id": scan_id,
        "image_id": image["id"],
        "mode": mode,
        "started_at": started_at,
        "finished_at": db.utcnow(),
        "threshold": similarity_threshold,
        "query": {"image_id": image["id"], "original_name": image["original_name"], "sha256": query_sha,
                  "phash": query_phash, "created_at": image["created_at"]},
        "scope": source_status,
        "mpi": {
            "engine": mpi_result.get("engine"), "launcher": mpi_result.get("launcher"),
            "ranks": mpi_result.get("ranks"), "requested_ranks": mpi_result.get("requested_ranks"),
            "lib_version": mpi_result.get("lib_version"), "timings": mpi_result.get("timings"),
            "per_rank": mpi_result.get("per_rank"),
            "collectives": ["MPI_Bcast (query fingerprint)", "MPI_Scatterv (candidate batches)",
                            "MPI_Gatherv (results)", "MPI_Gather (per-rank compute time)", "MPI_Wtime (timings)"],
        },
        "deepfake": {
            "model": model_name, "threshold": df_threshold, "uncertain_band": band,
            "gpu_evidence_loaded": gpu_loaded,
            "note": ("Deepfake likelihood is a classifier score from 0-100%; it is not the percentage of manipulated pixels "
                     f"and not proof of authenticity. Scores within +/-{band:g} of the threshold are reported as uncertain."),
        },
        "matches": matches,
        "no_match": no_match,
        "failed": failed,
        "inaccessible": inaccessible_ids,
        "forensics_query": forensics_query,
        "counts": {
            "sources": len(source_status), "sources_ok": sum(1 for s in source_status if s["status"] == "ok"),
            "sources_unavailable": sum(1 for s in source_status if s["status"] == "unavailable"),
            "candidates": len(raw_candidates), "scanned": len(ready) - len(failed),
            "matches": len(matches), "no_match": len(no_match), "failed": len(failed),
            "inaccessible": len(inaccessible),
            "qualifying": len([m for m in matches if (m["exact"] or (m["similarity"] or 0) >= similarity_threshold)]),
        },
        "limitations": [
            "Coverage is limited to the authorized sources enabled in this scan; the system never claims exhaustive web coverage.",
            "Dark-web resources are labelled simulated unless an instructor-approved dataset is present.",
            "The 60% perceptual threshold is a project rule, not a validated identity match; false positives and false negatives are possible.",
            "Metadata cannot establish uploader identity or current location. The system does not deanonymize or track individuals.",
            model_limits(),
        ],
    }
    audit.append(conn, "scan.completed", {
        "scan_id": scan_id, "counts": result["counts"], "threshold": similarity_threshold,
        "deepfake_threshold": df_threshold, "model": model_name, "mpi_engine": result["mpi"]["engine"],
        "mpi_ranks": result["mpi"]["ranks"],
    }, user_id)
    return result
