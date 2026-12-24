"""SecureDigitalWallet — FastAPI application (full GUI + neon GPU dashboard).

Serves every page of the SecureDigitalWallet web application:
  /                         vault (list, upload)
  /register, /login, /logout
  /image/{id}               image detail, integrity check, delete
  /image/{id}/preview
  /scan/new/{id}, /scan/run, /scan/{id}
  /candidate/{cid}/image, /scan/{id}/evidence, /scan/{id}/report
  /audit, /audit/tamper
  /benchmarks, /benchmarks/run-mpi, /benchmarks/fig/{name}, /benchmarks/upload-gpu
  /gpu                      neon cyberpunk CUDA evidence dashboard
  /api/data, /api/evidence/raw, /api/upload, /health

Run:
  python app.py
  # or: python -m uvicorn app:app --host 127.0.0.1 --port 8000
Then open http://127.0.0.1:8000
"""
from __future__ import annotations

import hmac
import io
import json
import os
import re
import secrets
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from urllib.parse import quote
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
from starlette.datastructures import UploadFile
from starlette.middleware.sessions import SessionMiddleware
from werkzeug.security import check_password_hash, generate_password_hash

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vault import audit, benchmark, config, crypto_store, db, evidence, pipeline  # noqa: E402
from vault.connectors import CATEGORIES, CATEGORY_LABELS, SOURCES, SOURCES_BY_ID, validate_scope  # noqa: E402
from vault.deepfake import adapter as df_adapter  # noqa: E402
from vault.hashing import phash_bytes, sha256_bytes  # noqa: E402

config.ensure_dirs()
db.init_db()

GPU_DASHBOARD_HTML = ROOT / "static" / "gpu_dashboard.html"
TEMPLATES_DIR = ROOT / "templates"
DEFAULT_EVIDENCE = config.RESULTS_DIR / "gpu_evidence.json"
MPI_PATH = ROOT / "docs" / "benchmarks" / "mpi_benchmark.json"
BENCH_DIR = config.DATA_DIR / "datasets" / "bench"
GPU_EVIDENCE = DEFAULT_EVIDENCE

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
ROUTES = {
    "static": "/static/{filename}",
    "index": "/",
    "login": "/login",
    "register": "/register",
    "logout": "/logout",
    "upload": "/upload",
    "image_detail": "/image/{image_id}",
    "image_preview": "/image/{image_id}/preview",
    "image_delete": "/image/{image_id}/delete",
    "scan_new": "/scan/new/{image_id}",
    "scan_run": "/scan/run",
    "scan_result": "/scan/{scan_id}",
    "candidate_image": "/candidate/{candidate_id}/image",
    "scan_evidence": "/scan/{scan_id}/evidence",
    "report_review": "/scan/{scan_id}/report",
    "audit_page": "/audit",
    "audit_tamper": "/audit/tamper",
    "benchmarks_page": "/benchmarks",
    "benchmarks_run_mpi": "/benchmarks/run-mpi",
    "benchmark_figure": "/benchmarks/fig/{name}",
    "benchmarks_upload_gpu": "/benchmarks/upload-gpu",
    "gpu_page": "/gpu",
}

app = FastAPI(title="SecureDigitalWallet", description="SecureDigitalWallet FastAPI GUI + GPU dashboard", version="2.0")
app.add_middleware(
    SessionMiddleware,
    secret_key=config.get("FLASK_SECRET_KEY") or secrets.token_hex(32),
    session_cookie="sdw_session",
    same_site="lax",
    https_only=False,
)
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def url_for(endpoint: str, **values: Any) -> str:
    route = ROUTES.get(endpoint)
    if not route:
        return "/"
    route = route.split("?")[0]
    for key in re.findall(r"\{(\w+)\}", route):
        if key in values:
            route = route.replace("{" + key + "}", str(values[key]))
    return route


templates.env.globals.update({
    "url_for": url_for,
    "PROJECT_NAME": config.PROJECT_NAME,
    "SOURCES": SOURCES,
    "SOURCES_BY_ID": SOURCES_BY_ID,
    "CATEGORIES": CATEGORIES,
    "CATEGORY_LABELS": CATEGORY_LABELS,
    "now": db.utcnow,
    "deepfake_model": config.get("DEEPFAKE_MODEL"),
    "similarity_threshold": config.get_float("SIMILARITY_THRESHOLD", 60.0),
    "deepfake_threshold": config.get_float("DEEPFAKE_THRESHOLD", 50.0),
    "official_nccia_url": evidence.OFFICIAL_NCCIA_URL,
    "official_nccia_note": evidence.OFFICIAL_NCCIA_NOTE,
})


# ---------------------------------------------------------------------------------------------
# Session auth, CSRF, flash messages
# ---------------------------------------------------------------------------------------------
class User:
    def __init__(self, row):
        self.id = row["id"]
        self.username = row["username"]
        self.is_authenticated = True


class Anonymous:
    is_authenticated = False
    id = None
    username = ""


class LoginRequired(Exception):
    pass


class NotFound(Exception):
    pass


@app.exception_handler(LoginRequired)
async def _login_required_handler(request: Request, _exc: LoginRequired):
    flash(request, "Please log in to continue.", "error")
    return RedirectResponse("/login", status_code=303)


@app.exception_handler(NotFound)
async def _not_found_handler(request: Request, _exc: NotFound):
    user = current_user(request) or Anonymous()
    return templates.TemplateResponse(
        request, "error.html",
        {"code": 404, "message": "Page or resource not found.", "current_user": user,
         "csrf_token": lambda: "", "get_flashed_messages": lambda with_categories=False: []},
        status_code=404,
    )


def flash(request: Request, message: str, category: str = "info") -> None:
    items = request.session.get("_flashes") or []
    items.append([category, message])
    request.session["_flashes"] = items


def csrf_token_for(request: Request) -> str:
    token = request.session.get("_csrf")
    if not token:
        token = secrets.token_urlsafe(32)
        request.session["_csrf"] = token
    return token


def check_csrf(request: Request, form: Any) -> None:
    token = str(form.get("csrf_token") or "")
    expected = request.session.get("_csrf") or ""
    if not token or not expected or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=400, detail="Invalid or missing CSRF token. Reload the page and try again.")


def current_user(request: Request) -> User | None:
    user_id = request.session.get("user_id")
    if not user_id:
        return None
    conn = db.get_conn()
    try:
        row = conn.execute("SELECT id, username FROM users WHERE id = ?", (int(user_id),)).fetchone()
        return User(row) if row else None
    finally:
        conn.close()


def require_user(request: Request) -> User:
    user = current_user(request)
    if not user:
        raise LoginRequired()
    return user


def ctx(request: Request, **extra: Any) -> dict:
    user = current_user(request) or Anonymous()
    messages = request.session.pop("_flashes", []) or []

    def get_flashed_messages(with_categories: bool = False, category_filter: tuple = ()):
        chosen = [m for m in messages if not category_filter or m[0] in category_filter]
        return [tuple(m) for m in chosen] if with_categories else [m[1] for m in chosen]

    data = {
        "current_user": user,
        "csrf_token": lambda: csrf_token_for(request),
        "get_flashed_messages": get_flashed_messages,
    }
    data.update(extra)
    return data


def _owned_image(conn, image_id: str, user_id: int):
    return conn.execute("SELECT * FROM images WHERE id = ? AND user_id = ?", (image_id, user_id)).fetchone()


def _owned_scan(conn, scan_id: str, user_id: int):
    return conn.execute("SELECT * FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id)).fetchone()


def _validate_upload(data: bytes, filename: str) -> tuple[str, int, int]:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise ValueError("Unsupported file type. Allowed: JPG, PNG, WEBP, BMP, GIF.")
    if not data:
        raise ValueError("Empty file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("File too large (maximum 10 MB).")
    try:
        with Image.open(io.BytesIO(data)) as image:
            fmt = (image.format or "").upper()
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            width, height = image.size
    except Exception as exc:
        raise ValueError(f"File is not a valid image ({type(exc).__name__}).") from exc
    if width < 32 or height < 32:
        raise ValueError("Image too small (minimum 32 x 32 pixels).")
    if width > 12000 or height > 12000:
        raise ValueError("Image too large (maximum 12000 x 12000 pixels).")
    if fmt not in {"JPEG", "PNG", "WEBP", "BMP", "GIF"}:
        raise ValueError(f"Unsupported image format: {fmt}")
    return fmt, width, height


# ---------------------------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------------------------
@app.get("/register")
def register_form(request: Request):
    return templates.TemplateResponse(request, "register.html", ctx(request))


@app.post("/register")
async def register(request: Request):
    form = await request.form()
    check_csrf(request, form)
    username = (form.get("username") or "").strip()
    password = form.get("password") or ""
    if not USERNAME_RE.match(username):
        flash(request, "Username must be 3-32 characters: letters, numbers, dot, dash or underscore.", "error")
    elif len(password) < 6:
        flash(request, "Password must be at least 6 characters.", "error")
    else:
        conn = db.get_conn()
        try:
            conn.execute("INSERT INTO users (username, pw_hash, created_at) VALUES (?,?,?)",
                         (username, generate_password_hash(password), db.utcnow()))
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            audit.append(conn, "user.registered", {"user_id": row["id"], "username": username}, row["id"])
            conn.commit()
            request.session["user_id"] = row["id"]
            flash(request, "Account created. Welcome to your secure vault.", "success")
            return RedirectResponse("/", status_code=303)
        except Exception:
            conn.rollback()
            flash(request, "That username is already taken.", "error")
        finally:
            conn.close()
    return templates.TemplateResponse(request, "register.html", ctx(request))


@app.get("/login")
def login_form(request: Request):
    return templates.TemplateResponse(request, "login.html", ctx(request))


@app.post("/login")
async def login(request: Request):
    form = await request.form()
    check_csrf(request, form)
    username = (form.get("username") or "").strip()
    password = form.get("password") or ""
    conn = db.get_conn()
    try:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if row and check_password_hash(row["pw_hash"], password):
            request.session["user_id"] = row["id"]
            audit.append(conn, "user.login", {"user_id": row["id"], "username": username}, row["id"])
            conn.commit()
            return RedirectResponse("/", status_code=303)
    finally:
        conn.close()
    flash(request, "Wrong username or password.", "error")
    return templates.TemplateResponse(request, "login.html", ctx(request))


@app.post("/logout")
async def logout(request: Request):
    require_user(request)
    form = await request.form()
    check_csrf(request, form)
    request.session.pop("user_id", None)
    flash(request, "Logged out.", "success")
    return RedirectResponse("/login", status_code=303)


# ---------------------------------------------------------------------------------------------
# Vault
# ---------------------------------------------------------------------------------------------
@app.get("/")
def index(request: Request):
    user = require_user(request)
    conn = db.get_conn()
    try:
        images = conn.execute("""
            SELECT i.*, (SELECT COUNT(*) FROM scans s WHERE s.image_id = i.id) AS scan_count,
                   (SELECT MAX(started_at) FROM scans s WHERE s.image_id = i.id) AS last_scan
            FROM images i WHERE i.user_id = ? ORDER BY i.created_at DESC
        """, (user.id,)).fetchall()
        scans = conn.execute("SELECT * FROM scans WHERE user_id = ? ORDER BY started_at DESC LIMIT 8",
                             (user.id,)).fetchall()
    finally:
        conn.close()
    return templates.TemplateResponse(request, "index.html", ctx(request, images=images, scans=scans))


@app.post("/upload")
async def upload(request: Request):
    user = require_user(request)
    length = int(request.headers.get("content-length") or 0)
    if length > 12 * 1024 * 1024:
        flash(request, "Upload too large (maximum 10 MB).", "error")
        return RedirectResponse("/", status_code=303)
    form = await request.form()
    check_csrf(request, form)
    file = form.get("image")
    if not isinstance(file, UploadFile) or not file.filename:
        flash(request, "Choose an image file to upload.", "error")
        return RedirectResponse("/", status_code=303)
    data = await file.read()
    try:
        fmt, width, height = _validate_upload(data, file.filename)
    except ValueError as exc:
        flash(request, str(exc), "error")
        return RedirectResponse("/", status_code=303)

    image_id = uuid.uuid4().hex[:16]
    enc_name = f"{image_id}.enc"
    digest = sha256_bytes(data)
    phash = phash_bytes(data)
    crypto_store.save_encrypted(data, enc_name)
    conn = db.get_conn()
    try:
        conn.execute(
            """INSERT INTO images (id, user_id, original_name, enc_name, sha256, phash, size_bytes, mime, width, height, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (image_id, user.id, Path(file.filename).name[:120], enc_name, digest, phash,
             len(data), f"image/{fmt.lower()}", width, height, db.utcnow()),
        )
        audit.append(conn, "image.registered", {
            "image_id": image_id, "sha256": digest, "phash": phash, "size_bytes": len(data),
            "width": width, "height": height, "format": fmt, "encrypted_at_rest": True,
        }, user.id)
        conn.commit()
    finally:
        conn.close()
    flash(request, f"Image registered. ID {image_id}. SHA-256 {digest[:16]}…  pHash {phash}. Stored encrypted.", "success")
    return RedirectResponse(f"/image/{image_id}", status_code=303)


@app.get("/image/{image_id}")
def image_detail(request: Request, image_id: str):
    user = require_user(request)
    conn = db.get_conn()
    try:
        image = _owned_image(conn, image_id, user.id)
        if not image:
            raise NotFound()
        scans = conn.execute("SELECT * FROM scans WHERE image_id = ? AND user_id = ? ORDER BY started_at DESC",
                             (image_id, user.id)).fetchall()
        try:
            raw = crypto_store.load_decrypted(image["enc_name"])
            verified = {
                "sha256_ok": sha256_bytes(raw) == image["sha256"],
                "phash_ok": phash_bytes(raw) == image["phash"],
                "recomputed_sha256": sha256_bytes(raw),
            }
        except Exception as exc:
            verified = {"sha256_ok": False, "phash_ok": False, "error": str(exc)[:160]}
    finally:
        conn.close()
    return templates.TemplateResponse(request, "image_detail.html",
                                      ctx(request, image=image, scans=scans, verified=verified))


@app.get("/image/{image_id}/preview")
def image_preview(request: Request, image_id: str):
    user = require_user(request)
    conn = db.get_conn()
    try:
        image = _owned_image(conn, image_id, user.id)
    finally:
        conn.close()
    if not image:
        raise NotFound()
    data = crypto_store.load_decrypted(image["enc_name"])
    filename = quote(image["original_name"] or "image")
    return Response(content=data, media_type=image["mime"] or "image/jpeg",
                    headers={"Content-Disposition": f"inline; filename*=UTF-8''{filename}"})


@app.post("/image/{image_id}/delete")
async def image_delete(request: Request, image_id: str):
    user = require_user(request)
    form = await request.form()
    check_csrf(request, form)
    conn = db.get_conn()
    try:
        image = _owned_image(conn, image_id, user.id)
        if not image:
            raise NotFound()
        scans = conn.execute("SELECT id FROM scans WHERE image_id = ? AND user_id = ?", (image_id, user.id)).fetchall()
        for scan in scans:
            conn.execute("DELETE FROM detections WHERE scan_id = ?", (scan["id"],))
            conn.execute("DELETE FROM candidates WHERE scan_id = ?", (scan["id"],))
            conn.execute("DELETE FROM submissions WHERE scan_id = ?", (scan["id"],))
            conn.execute("DELETE FROM scans WHERE id = ?", (scan["id"],))
            job_dir = config.DATA_DIR / "jobs" / scan["id"]
            if job_dir.exists():
                for path in job_dir.glob("*"):
                    if path.is_file():
                        path.unlink()
            for zip_path in (config.DATA_DIR / "evidence").glob(f"{scan['id']}_evidence.zip"):
                zip_path.unlink()
        conn.execute("DELETE FROM images WHERE id = ?", (image_id,))
        audit.append(conn, "image.deleted", {"image_id": image_id, "scans_deleted": len(scans),
                                             "encrypted_file_removed": True}, user.id)
        conn.commit()
    finally:
        conn.close()
    crypto_store.delete_encrypted(image["enc_name"])
    flash(request, "Image and related scan data deleted.", "success")
    return RedirectResponse("/", status_code=303)


# ---------------------------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------------------------
@app.get("/scan/new/{image_id}")
def scan_new(request: Request, image_id: str):
    user = require_user(request)
    conn = db.get_conn()
    try:
        image = _owned_image(conn, image_id, user.id)
    finally:
        conn.close()
    if not image:
        raise NotFound()
    keys = {
        "GOOGLE_VISION_API_KEY": bool(config.get("GOOGLE_VISION_API_KEY")),
        "SERPAPI_KEY": bool(config.get("SERPAPI_KEY")),
        "IG_DEMO_ACCESS_TOKEN": bool(config.get("IG_DEMO_ACCESS_TOKEN")),
    }
    return templates.TemplateResponse(request, "scan_new.html",
                                      ctx(request, image=image, keys=keys,
                                          default_ranks=config.get_int("MPI_RANKS", 4)))


SCAN_PROGRESS: dict[str, dict] = {}


def _scan_worker(scan_id: str, user_id: int, image_id: str, mode: str, selected: list[str], keyword: str,
                 consent_reverse: bool, deepfake_threshold: float | None, ranks: int | None) -> None:
    def progress(stage: str, message: str, pct: int) -> None:
        SCAN_PROGRESS[scan_id] = {"stage": stage, "message": message, "pct": int(pct)}

    try:
        pipeline.run_scan(user_id, image_id, mode, selected, keyword, consent_reverse,
                          deepfake_threshold, ranks, scan_id=scan_id, progress=progress)
    except Exception:
        pass  # pipeline.run_scan marks the scan row as failed with the error text
    finally:
        SCAN_PROGRESS[scan_id] = {"stage": "done", "message": "Scan finished. Loading results…", "pct": 100}


@app.post("/scan/run")
async def scan_run(request: Request):
    user = require_user(request)
    form = await request.form()
    check_csrf(request, form)
    image_id = form.get("image_id") or ""
    mode = (form.get("mode") or "general").lower()
    selected = [str(s) for s in form.getlist("sources")]
    keyword = form.get("keyword") or ""
    consent_reverse = form.get("consent_reverse") == "1"
    ranks_raw = form.get("ranks") or ""
    threshold_raw = form.get("deepfake_threshold") or ""
    try:
        ranks = int(ranks_raw) if ranks_raw else None
        if ranks is not None and ranks not in (1, 2, 4, 8):
            raise ValueError("MPI ranks must be 1, 2, 4 or 8.")
        deepfake_threshold = float(threshold_raw) if threshold_raw else None
        if deepfake_threshold is not None and not (0.0 <= deepfake_threshold <= 100.0):
            raise ValueError("Deepfake threshold must be between 0 and 100.")
        ids, errors = validate_scope(mode, selected)
        if errors:
            raise ValueError("; ".join(errors))
        conn = db.get_conn()
        try:
            if not _owned_image(conn, image_id, user.id):
                raise ValueError("Image not found")
        finally:
            conn.close()
    except ValueError as exc:
        flash(request, f"Scan rejected: {exc}", "error")
        if image_id:
            return RedirectResponse(f"/scan/new/{image_id}", status_code=303)
        return RedirectResponse("/", status_code=303)

    scan_id = uuid.uuid4().hex[:16]
    conn = db.get_conn()
    try:
        conn.execute(
            "INSERT INTO scans (id, user_id, image_id, mode, scope_json, status, started_at) VALUES (?,?,?,?,?,?,?)",
            (scan_id, user.id, image_id, mode, "{}", "running", db.utcnow()),
        )
        conn.commit()
    finally:
        conn.close()
    SCAN_PROGRESS[scan_id] = {"stage": "queued", "message": "Scan queued…", "pct": 2}
    threading.Thread(
        target=_scan_worker,
        args=(scan_id, user.id, image_id, mode, selected, keyword, consent_reverse, deepfake_threshold, ranks),
        daemon=True,
    ).start()
    return RedirectResponse(f"/scan/{scan_id}", status_code=303)


@app.get("/scan/new/{image_id}/")
def _scan_new_slash(image_id: str):
    return RedirectResponse(f"/scan/new/{image_id}", status_code=303)


@app.get("/scan/{scan_id}")
def scan_result(request: Request, scan_id: str):
    if scan_id == "new":
        raise NotFound()
    user = require_user(request)
    conn = db.get_conn()
    try:
        scan = _owned_scan(conn, scan_id, user.id)
        if not scan:
            raise NotFound()
        result = json.loads(scan["result_json"] or "{}")
    finally:
        conn.close()
    progress = SCAN_PROGRESS.get(scan_id) or {"stage": "sources", "message": "Scan is running…", "pct": 4}
    if scan["status"] != "running":
        SCAN_PROGRESS.pop(scan_id, None)
    return templates.TemplateResponse(request, "scan_result.html",
                                      ctx(request, scan=scan, r=result, progress=progress))


@app.get("/candidate/{candidate_id}/image")
def candidate_image(request: Request, candidate_id: int):
    user = require_user(request)
    conn = db.get_conn()
    try:
        row = conn.execute(
            "SELECT c.local_path, s.user_id FROM candidates c JOIN scans s ON s.id = c.scan_id WHERE c.id = ?",
            (candidate_id,)).fetchone()
    finally:
        conn.close()
    if not row or row["user_id"] != user.id or not row["local_path"]:
        raise NotFound()
    jobs_root = (config.DATA_DIR / "jobs").resolve()
    path = config.resolve_path(row["local_path"]).resolve()
    if jobs_root not in path.parents or not path.exists():
        raise NotFound()
    return FileResponse(path)


@app.get("/scan/{scan_id}/evidence")
def scan_evidence(request: Request, scan_id: str, gps: int = 0):
    user = require_user(request)
    include_gps = gps == 1 or request.query_params.get("gps") == "1"
    conn = db.get_conn()
    try:
        built = evidence.build_evidence_zip(conn, scan_id, include_full_gps=include_gps, user_id=user.id)
    finally:
        conn.close()
    if not built:
        raise NotFound()
    zip_path, _ = built
    return FileResponse(zip_path, media_type="application/zip", filename=zip_path.name)


@app.get("/scan/{scan_id}/report")
def report_review_get(request: Request, scan_id: str):
    user = require_user(request)
    conn = db.get_conn()
    try:
        scan = _owned_scan(conn, scan_id, user.id)
        if not scan:
            raise NotFound()
        complaint = evidence.build_complaint(conn, scan_id, include_full_gps=False, user_id=user.id)
        submissions = conn.execute("SELECT * FROM submissions WHERE scan_id = ? AND user_id = ? ORDER BY created_at DESC",
                                   (scan_id, user.id)).fetchall()
    finally:
        conn.close()
    return templates.TemplateResponse(request, "report_review.html",
                                      ctx(request, scan=scan, complaint=complaint, submissions=submissions))


@app.post("/scan/{scan_id}/report")
async def report_review_post(request: Request, scan_id: str):
    user = require_user(request)
    form = await request.form()
    check_csrf(request, form)
    conn = db.get_conn()
    try:
        scan = _owned_scan(conn, scan_id, user.id)
        if not scan:
            raise NotFound()
        consent = form.get("consent") == "1"
        include_gps = form.get("include_full_gps") == "1"
        try:
            record = evidence.create_simulated_submission(conn, scan_id, user.id, consent, include_gps)
            flash(request, f"Simulated submission {record['submission_id']} created. Nothing was transmitted. "
                           "Use the official NCCIA channel yourself after review.", "success")
        except ValueError as exc:
            flash(request, str(exc), "error")
    finally:
        conn.close()
    return RedirectResponse(f"/scan/{scan_id}/report", status_code=303)


# ---------------------------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------------------------
@app.get("/audit")
def audit_page(request: Request):
    user = require_user(request)
    conn = db.get_conn()
    try:
        verification = audit.verify_chain(conn)
        records = conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
    finally:
        conn.close()
    return templates.TemplateResponse(request, "audit.html",
                                      ctx(request, records=records, verification=verification))


@app.post("/audit/tamper")
async def audit_tamper(request: Request):
    require_user(request)
    form = await request.form()
    check_csrf(request, form)
    try:
        record_id = int(form.get("record_id") or 0)
    except ValueError:
        record_id = 0
    conn = db.get_conn()
    try:
        ok = audit.tamper_record(conn, record_id)
        verification = audit.verify_chain(conn)
    finally:
        conn.close()
    if ok:
        if verification["ok"]:
            flash(request, f"Record {record_id} changed, but the chain still verifies.", "info")
        else:
            flash(request, f"Record {record_id} was modified. Chain verification FAILED at record "
                           f"{verification['broken_at']}: {verification['reason']}", "error")
    else:
        flash(request, "Record not found.", "error")
    return RedirectResponse("/audit", status_code=303)


# ---------------------------------------------------------------------------------------------
# Benchmarks + GPU evidence
# ---------------------------------------------------------------------------------------------
@app.get("/benchmarks")
def benchmarks_page(request: Request):
    require_user(request)
    mpi = None
    if MPI_PATH.exists():
        try:
            mpi = json.loads(MPI_PATH.read_text(encoding="utf-8"))
        except ValueError:
            mpi = None
    gpu = None
    if GPU_EVIDENCE.exists():
        try:
            gpu = benchmark.build_cpu_gpu_comparison()
        except Exception as exc:
            gpu = {"available": False, "note": f"Could not read GPU evidence: {exc}"}
    evidence_info = df_adapter.load_gpu_evidence()
    has_figs = {
        "mpi": (ROOT / "docs" / "benchmarks" / "mpi_benchmark.png").exists(),
        "gpu": (ROOT / "docs" / "benchmarks" / "cpu_vs_gpu.png").exists(),
    }
    return templates.TemplateResponse(request, "benchmarks.html", ctx(
        request, mpi=mpi, gpu=gpu, gpu_evidence=evidence_info,
        gpu_file_exists=GPU_EVIDENCE.exists(), bench_dataset_exists=BENCH_DIR.exists(),
        has_figs=has_figs, mtime=int(datetime.now(timezone.utc).timestamp()),
    ))


@app.post("/benchmarks/run-mpi")
async def benchmarks_run_mpi(request: Request):
    require_user(request)
    form = await request.form()
    check_csrf(request, form)
    if not BENCH_DIR.exists() or len(list(BENCH_DIR.rglob("*"))) == 0:
        flash(request, "Benchmark dataset is empty. Run: python scripts/fetch_datasets.py bench", "error")
        return RedirectResponse("/benchmarks", status_code=303)
    try:
        payload = benchmark.run_mpi_benchmark(BENCH_DIR, [1, 2, 4], 3)
        flash(request, f"MPI benchmark finished on {payload['dataset_images']} images ({payload['engine']}).", "success")
    except Exception as exc:
        flash(request, f"Benchmark failed: {type(exc).__name__}: {str(exc)[:240]}", "error")
    return RedirectResponse("/benchmarks", status_code=303)


@app.get("/benchmarks/fig/{name}")
def benchmark_figure(request: Request, name: str):
    require_user(request)
    if name not in {"mpi_benchmark.png", "cpu_vs_gpu.png"}:
        raise NotFound()
    path = ROOT / "docs" / "benchmarks" / name
    if not path.exists():
        raise NotFound()
    return FileResponse(path, media_type="image/png")


@app.post("/benchmarks/upload-gpu")
async def benchmarks_upload_gpu(request: Request):
    user = require_user(request)
    form = await request.form()
    check_csrf(request, form)
    file = form.get("gpu_evidence")
    if not isinstance(file, UploadFile) or not file.filename:
        flash(request, "Choose the gpu_evidence.json file produced by gpu_runner.py.", "error")
        return RedirectResponse("/benchmarks", status_code=303)
    try:
        data = json.loads((await file.read()).decode("utf-8"))
        if not isinstance(data, dict) or "images" not in data:
            raise ValueError("missing 'images' section")
    except Exception as exc:
        flash(request, f"Invalid GPU evidence file: {exc}", "error")
        return RedirectResponse("/benchmarks", status_code=303)
    GPU_EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    GPU_EVIDENCE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    conn = db.get_conn()
    try:
        audit.append(conn, "gpu_evidence.uploaded", {
            "device": (data.get("device") or {}).get("name"), "model": data.get("model"),
            "images": len(data.get("images") or {}),
        }, user.id)
        conn.commit()
    finally:
        conn.close()
    flash(request, "GPU evidence saved. Qualifying candidates will use it on the next scan.", "success")
    return RedirectResponse("/benchmarks", status_code=303)


# ---------------------------------------------------------------------------------------------
# GPU dashboard API (neon page at /gpu)
# ---------------------------------------------------------------------------------------------
def evidence_path() -> Path:
    """GPU_EVIDENCE_PATH lets tests point the dashboard at a temporary file."""
    override = os.environ.get("GPU_EVIDENCE_PATH")
    return Path(override) if override else DEFAULT_EVIDENCE


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _mean(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(sum(clean) / len(clean), 2) if clean else None


def _load_evidence() -> tuple[dict | None, str]:
    path = evidence_path()
    if not path.exists():
        return None, f"No GPU evidence file at {path}. Run the CUDA runner on Colab T4 and upload gpu_evidence.json."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        return None, f"GPU evidence file is not valid JSON: {exc}"
    if not isinstance(data, dict) or not isinstance(data.get("images"), dict):
        return None, "GPU evidence file has no 'images' object."
    return data, ""


def _evidence_payload() -> dict:
    data, note = _load_evidence()
    if data is None:
        return {"available": False, "note": note, "evidence_path": str(evidence_path())}

    device = data.get("device") or {}
    kernel = data.get("kernel") or {}
    rows: list[dict] = []
    for sha, entry in (data.get("images") or {}).items():
        if not isinstance(entry, dict):
            continue
        gpu = entry.get("timings_ms") or {}
        cpu = entry.get("cpu_ms") or {}
        gpu_total = _num(gpu.get("gpu_total"))
        cpu_total = _num(cpu.get("total"))
        rows.append({
            "sha256": sha,
            "status": entry.get("status") or "unknown",
            "score": _num(entry.get("score")),
            "label": entry.get("label") or "",
            "cpu_score": _num(entry.get("cpu_score")),
            "error": entry.get("error") or entry.get("cpu_error") or "",
            "gpu": {
                "h2d": _num(gpu.get("h2d")), "kernel": _num(gpu.get("kernel")),
                "inference": _num(gpu.get("inference")), "d2h": _num(gpu.get("d2h")),
                "total": gpu_total,
            },
            "cpu": {
                "preprocess": _num(cpu.get("preprocess")),
                "inference": _num(cpu.get("inference")),
                "total": cpu_total,
            },
            "ratio": round(cpu_total / gpu_total, 2) if cpu_total and gpu_total else None,
        })
    rows.sort(key=lambda r: (r["label"] or "", r["sha256"]))

    analysed = [r for r in rows if r["status"] == "analyzed"]

    def mean_of(group: str, key: str) -> float | None:
        return _mean([r[group].get(key) for r in analysed])

    means = {
        "gpu_h2d": mean_of("gpu", "h2d"),
        "gpu_kernel": mean_of("gpu", "kernel"),
        "gpu_inference": mean_of("gpu", "inference"),
        "gpu_d2h": mean_of("gpu", "d2h"),
        "gpu_total": mean_of("gpu", "total"),
        "cpu_preprocess": mean_of("cpu", "preprocess"),
        "cpu_inference": mean_of("cpu", "inference"),
        "cpu_total": mean_of("cpu", "total"),
    }
    ratio = (round(means["cpu_total"] / means["gpu_total"], 2)
             if means["cpu_total"] and means["gpu_total"] else None)

    return {
        "available": True,
        "note": "",
        "evidence_path": str(evidence_path()),
        "generated_at": data.get("generated_at") or "",
        "model": data.get("model") or "",
        "threshold": data.get("threshold"),
        "band": data.get("band"),
        "id2label": data.get("id2label") or {},
        "device": {
            "name": device.get("name") or "Unknown device",
            "capability": device.get("capability") or [],
            "cuda_runtime": device.get("cuda_runtime") or "",
            "torch": device.get("torch") or "",
            "cudnn": device.get("cudnn") or "",
            "total_memory_mb": device.get("total_memory_mb"),
        },
        "kernel": {
            "kernel": kernel.get("kernel") or "",
            "source": kernel.get("source") or "",
            "block": kernel.get("block") or [],
            "grid_per_image": kernel.get("grid_per_image") or kernel.get("grid_per_batch") or [],
            "output_size": kernel.get("output_size") or [],
            "launches": kernel.get("launches"),
            "threads_per_pixel": kernel.get("threads_per_pixel"),
            "ops_per_thread": kernel.get("ops_per_thread") or "",
        },
        "means": means,
        "speedup": ratio,
        "counts": {"total": len(rows), "analyzed": len(analysed)},
        "rows": rows,
    }


def _mpi_payload() -> dict:
    if not MPI_PATH.exists():
        return {"available": False, "summary": [], "note": "No MPI benchmark yet. Run: python -m vault.benchmark"}
    try:
        data = json.loads(MPI_PATH.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        return {"available": False, "summary": [], "note": f"MPI benchmark file is not valid JSON: {exc}"}
    summary = data.get("summary") or []
    return {
        "available": bool(summary),
        "summary": summary,
        "dataset_images": data.get("dataset_images"),
        "trials": data.get("trials"),
        "engine": data.get("engine") or "",
        "launcher": data.get("launcher") or "",
        "mpi_lib": data.get("mpi_lib") or "",
        "generated_at": data.get("generated_at") or "",
        "note": "" if summary else "MPI benchmark has no summary rows.",
    }


@app.get("/gpu")
def gpu_page() -> FileResponse:
    return FileResponse(GPU_DASHBOARD_HTML)


@app.get("/api/data")
def api_data() -> JSONResponse:
    payload = {
        "evidence": _evidence_payload(),
        "mpi": _mpi_payload(),
        "server_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.get("/api/evidence/raw")
def api_raw() -> JSONResponse:
    data, note = _load_evidence()
    if data is None:
        raise HTTPException(status_code=404, detail=note)
    return JSONResponse(data)


@app.post("/api/upload")
async def api_upload(request: Request) -> JSONResponse:
    """Accept the gpu_evidence.json text (application/json or text/plain), validate it and save it."""
    raw = await request.body()
    if not raw or len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Upload is empty or larger than 10 MB.")
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"File is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("images"), dict) or not data["images"]:
        raise HTTPException(status_code=400, detail="This is not a gpu_evidence.json file (missing 'images' with entries).")
    if not isinstance(data.get("device"), dict) or not data["device"].get("name"):
        raise HTTPException(status_code=400, detail="This is not a gpu_evidence.json file (missing 'device' with a name).")
    analysed = sum(1 for entry in data["images"].values()
                   if isinstance(entry, dict) and entry.get("status") == "analyzed")
    if analysed == 0:
        raise HTTPException(status_code=400, detail="The evidence file has no analysed images (status 'analyzed').")

    target = evidence_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if target.exists():
        backup = target.read_bytes()
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")

    compared = False
    try:
        if not os.environ.get("GPU_EVIDENCE_PATH"):
            result = benchmark.build_cpu_gpu_comparison(target)
            compared = bool(result.get("available"))
    except Exception:  # the evidence is saved; comparison files are a bonus
        compared = False

    return JSONResponse({
        "ok": True,
        "saved_to": str(target),
        "device": data["device"].get("name"),
        "analysed_images": analysed,
        "comparison_rebuilt": compared,
        "previous_evidence_bytes": len(backup) if backup is not None else 0,
    })


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "evidence": evidence_path().exists()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000)
