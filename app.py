"""SecureDigitalWallet — Flask application (CS426 Assignment 3)."""
from __future__ import annotations

import io
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, abort, flash, redirect, render_template, request, send_file, url_for
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user
from flask_wtf.csrf import CSRFProtect
from PIL import Image
from werkzeug.security import check_password_hash, generate_password_hash

from vault import audit, benchmark, config, crypto_store, db, evidence, pipeline
from vault.connectors import CATEGORIES, CATEGORY_LABELS, SOURCES, SOURCES_BY_ID
from vault.deepfake import adapter as df_adapter
from vault.deepfake.cpu_reference import model_limits
from vault.hashing import phash_bytes, sha256_bytes

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
BENCH_DIR = config.ROOT / "data" / "datasets" / "bench"
GPU_EVIDENCE = config.RESULTS_DIR / "gpu_evidence.json"

config.ensure_dirs()
db.init_db()

app = Flask(__name__)
app.config["SECRET_KEY"] = config.get("FLASK_SECRET_KEY")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
CSRFProtect(app)

login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to continue."


class User(UserMixin):
    def __init__(self, row):
        self.id = row["id"]
        self.username = row["username"]


@login_manager.user_loader
def load_user(user_id):
    conn = db.get_conn()
    try:
        row = conn.execute("SELECT id, username FROM users WHERE id = ?", (int(user_id),)).fetchone()
        return User(row) if row else None
    finally:
        conn.close()


@app.context_processor
def inject_globals():
    return {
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
    }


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


def _owned_image(conn, image_id: str):
    return conn.execute("SELECT * FROM images WHERE id = ? AND user_id = ?", (image_id, current_user.id)).fetchone()


def _owned_scan(conn, scan_id: str):
    return conn.execute("SELECT * FROM scans WHERE id = ? AND user_id = ?", (scan_id, current_user.id)).fetchone()


# ---------------------------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if not USERNAME_RE.match(username):
            flash("Username must be 3-32 characters: letters, numbers, dot, dash or underscore.", "error")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
        else:
            conn = db.get_conn()
            try:
                conn.execute("INSERT INTO users (username, pw_hash, created_at) VALUES (?,?,?)",
                             (username, generate_password_hash(password), db.utcnow()))
                row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
                audit.append(conn, "user.registered", {"user_id": row["id"], "username": username}, row["id"])
                conn.commit()
                login_user(User(row))
                flash("Account created. Welcome to your secure vault.", "success")
                return redirect(url_for("index"))
            except Exception:
                conn.rollback()
                flash("That username is already taken.", "error")
            finally:
                conn.close()
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        conn = db.get_conn()
        try:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if row and check_password_hash(row["pw_hash"], password):
                login_user(User(row))
                audit.append(conn, "user.login", {"user_id": row["id"], "username": username}, row["id"])
                conn.commit()
                return redirect(url_for("index"))
        finally:
            conn.close()
        flash("Wrong username or password.", "error")
    return render_template("login.html")


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    flash("Logged out.", "success")
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------------------------
# Vault: upload, list, detail, verify, delete
# ---------------------------------------------------------------------------------------------
@app.route("/")
@login_required
def index():
    conn = db.get_conn()
    try:
        images = conn.execute("""
            SELECT i.*, (SELECT COUNT(*) FROM scans s WHERE s.image_id = i.id) AS scan_count,
                   (SELECT MAX(started_at) FROM scans s WHERE s.image_id = i.id) AS last_scan
            FROM images i WHERE i.user_id = ? ORDER BY i.created_at DESC
        """, (current_user.id,)).fetchall()
        scans = conn.execute("SELECT * FROM scans WHERE user_id = ? ORDER BY started_at DESC LIMIT 8",
                             (current_user.id,)).fetchall()
    finally:
        conn.close()
    return render_template("index.html", images=images, scans=scans)


@app.route("/upload", methods=["POST"])
@login_required
def upload():
    file = request.files.get("image")
    if not file or not file.filename:
        flash("Choose an image file to upload.", "error")
        return redirect(url_for("index"))
    data = file.read()
    try:
        fmt, width, height = _validate_upload(data, file.filename)
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))

    image_id = uuid.uuid4().hex[:16]
    enc_name = f"{image_id}.enc"
    digest = sha256_bytes(data)
    phash = phash_bytes(data)
    stored = crypto_store.save_encrypted(data, enc_name)
    conn = db.get_conn()
    try:
        conn.execute(
            """INSERT INTO images (id, user_id, original_name, enc_name, sha256, phash, size_bytes, mime, width, height, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (image_id, current_user.id, Path(file.filename).name[:120], enc_name, digest, phash,
             len(data), f"image/{fmt.lower()}", width, height, db.utcnow()),
        )
        audit.append(conn, "image.registered", {
            "image_id": image_id, "sha256": digest, "phash": phash, "size_bytes": len(data),
            "width": width, "height": height, "format": fmt, "encrypted_at_rest": True,
        }, current_user.id)
        conn.commit()
    finally:
        conn.close()
    flash(f"Image registered. ID {image_id}. SHA-256 {digest[:16]}…  pHash {phash}. Stored encrypted.", "success")
    return redirect(url_for("image_detail", image_id=image_id))


@app.route("/image/<image_id>")
@login_required
def image_detail(image_id):
    conn = db.get_conn()
    try:
        image = _owned_image(conn, image_id)
        if not image:
            abort(404)
        scans = conn.execute("SELECT * FROM scans WHERE image_id = ? AND user_id = ? ORDER BY started_at DESC",
                             (image_id, current_user.id)).fetchall()
        verified = None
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
    return render_template("image_detail.html", image=image, scans=scans, verified=verified)


@app.route("/image/<image_id>/preview")
@login_required
def image_preview(image_id):
    conn = db.get_conn()
    try:
        image = _owned_image(conn, image_id)
    finally:
        conn.close()
    if not image:
        abort(404)
    data = crypto_store.load_decrypted(image["enc_name"])
    return send_file(io.BytesIO(data), mimetype=image["mime"] or "image/jpeg", download_name=image["original_name"])


@app.route("/image/<image_id>/delete", methods=["POST"])
@login_required
def image_delete(image_id):
    conn = db.get_conn()
    try:
        image = _owned_image(conn, image_id)
        if not image:
            abort(404)
        scans = conn.execute("SELECT id FROM scans WHERE image_id = ? AND user_id = ?", (image_id, current_user.id)).fetchall()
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
                                             "encrypted_file_removed": True}, current_user.id)
        conn.commit()
    finally:
        conn.close()
    crypto_store.delete_encrypted(image["enc_name"])
    flash("Image and related scan data deleted.", "success")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------------------------
@app.route("/scan/new/<image_id>")
@login_required
def scan_new(image_id):
    conn = db.get_conn()
    try:
        image = _owned_image(conn, image_id)
    finally:
        conn.close()
    if not image:
        abort(404)
    keys = {
        "GOOGLE_VISION_API_KEY": bool(config.get("GOOGLE_VISION_API_KEY")),
        "SERPAPI_KEY": bool(config.get("SERPAPI_KEY")),
        "IG_DEMO_ACCESS_TOKEN": bool(config.get("IG_DEMO_ACCESS_TOKEN")),
    }
    return render_template("scan_new.html", image=image, keys=keys,
                           default_ranks=config.get_int("MPI_RANKS", 4))


@app.route("/scan/run", methods=["POST"])
@login_required
def scan_run():
    image_id = request.form.get("image_id") or ""
    mode = (request.form.get("mode") or "general").lower()
    selected = request.form.getlist("sources")
    keyword = request.form.get("keyword") or ""
    consent_reverse = request.form.get("consent_reverse") == "1"
    ranks_raw = request.form.get("ranks") or ""
    threshold_raw = request.form.get("deepfake_threshold") or ""
    try:
        ranks = int(ranks_raw) if ranks_raw else None
        if ranks is not None and ranks not in (1, 2, 4, 8):
            raise ValueError("MPI ranks must be 1, 2, 4 or 8.")
        deepfake_threshold = float(threshold_raw) if threshold_raw else None
        if deepfake_threshold is not None and not (0.0 <= deepfake_threshold <= 100.0):
            raise ValueError("Deepfake threshold must be between 0 and 100.")
        scan_id = pipeline.run_scan(current_user.id, image_id, mode, selected, keyword, consent_reverse,
                                    deepfake_threshold, ranks)
    except ValueError as exc:
        flash(f"Scan rejected: {exc}", "error")
        if image_id:
            return redirect(url_for("scan_new", image_id=image_id))
        return redirect(url_for("index"))
    except Exception as exc:
        flash(f"Scan failed: {type(exc).__name__}: {str(exc)[:300]}", "error")
        return redirect(url_for("index"))
    flash("Scan completed.", "success")
    return redirect(url_for("scan_result", scan_id=scan_id))


@app.route("/scan/<scan_id>")
@login_required
def scan_result(scan_id):
    conn = db.get_conn()
    try:
        scan = _owned_scan(conn, scan_id)
        if not scan:
            abort(404)
        result = json.loads(scan["result_json"] or "{}")
    finally:
        conn.close()
    return render_template("scan_result.html", scan=scan, r=result)


@app.route("/candidate/<int:candidate_id>/image")
@login_required
def candidate_image(candidate_id):
    conn = db.get_conn()
    try:
        row = conn.execute(
            "SELECT c.local_path, s.user_id FROM candidates c JOIN scans s ON s.id = c.scan_id WHERE c.id = ?",
            (candidate_id,)).fetchone()
    finally:
        conn.close()
    if not row or row["user_id"] != current_user.id or not row["local_path"]:
        abort(404)
    jobs_root = (config.DATA_DIR / "jobs").resolve()
    path = config.resolve_path(row["local_path"]).resolve()
    if jobs_root not in path.parents or not path.exists():
        abort(404)
    return send_file(path)


@app.route("/scan/<scan_id>/evidence")
@login_required
def scan_evidence(scan_id):
    include_gps = request.args.get("gps") == "1"
    conn = db.get_conn()
    try:
        built = evidence.build_evidence_zip(conn, scan_id, include_full_gps=include_gps, user_id=current_user.id)
    finally:
        conn.close()
    if not built:
        abort(404)
    zip_path, _ = built
    return send_file(zip_path, as_attachment=True, download_name=zip_path.name, mimetype="application/zip")


@app.route("/scan/<scan_id>/report", methods=["GET", "POST"])
@login_required
def report_review(scan_id):
    conn = db.get_conn()
    try:
        scan = _owned_scan(conn, scan_id)
        if not scan:
            abort(404)
        if request.method == "POST":
            consent = request.form.get("consent") == "1"
            include_gps = request.form.get("include_full_gps") == "1"
            try:
                record = evidence.create_simulated_submission(conn, scan_id, current_user.id, consent, include_gps)
                flash(f"Simulated submission {record['submission_id']} created. Nothing was transmitted. "
                      "Use the official NCCIA channel yourself after review.", "success")
            except ValueError as exc:
                flash(str(exc), "error")
            return redirect(url_for("report_review", scan_id=scan_id))
        complaint = evidence.build_complaint(conn, scan_id, include_full_gps=False, user_id=current_user.id)
        submissions = conn.execute("SELECT * FROM submissions WHERE scan_id = ? AND user_id = ? ORDER BY created_at DESC",
                                   (scan_id, current_user.id)).fetchall()
    finally:
        conn.close()
    return render_template("report_review.html", scan=scan, complaint=complaint, submissions=submissions)


# ---------------------------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------------------------
@app.route("/audit")
@login_required
def audit_page():
    conn = db.get_conn()
    try:
        verification = audit.verify_chain(conn)
        records = conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
    finally:
        conn.close()
    return render_template("audit.html", records=records, verification=verification)


@app.route("/audit/tamper", methods=["POST"])
@login_required
def audit_tamper():
    try:
        record_id = int(request.form.get("record_id") or 0)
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
            flash(f"Record {record_id} changed, but the chain still verifies.", "info")
        else:
            flash(f"Record {record_id} was modified. Chain verification FAILED at record {verification['broken_at']}: "
                  f"{verification['reason']}", "error")
    else:
        flash("Record not found.", "error")
    return redirect(url_for("audit_page"))


# ---------------------------------------------------------------------------------------------
# Benchmarks + GPU evidence
# ---------------------------------------------------------------------------------------------
@app.route("/benchmarks")
@login_required
def benchmarks_page():
    mpi = None
    mpi_path = config.ROOT / "docs" / "benchmarks" / "mpi_benchmark.json"
    if mpi_path.exists():
        try:
            mpi = json.loads(mpi_path.read_text(encoding="utf-8"))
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
        "mpi": (config.ROOT / "docs" / "benchmarks" / "mpi_benchmark.png").exists(),
        "gpu": (config.ROOT / "docs" / "benchmarks" / "cpu_vs_gpu.png").exists(),
    }
    return render_template("benchmarks.html", mpi=mpi, gpu=gpu, gpu_evidence=evidence_info,
                           gpu_file_exists=GPU_EVIDENCE.exists(), bench_dataset_exists=BENCH_DIR.exists(),
                           has_figs=has_figs, mtime=int(datetime.now(timezone.utc).timestamp()))


@app.route("/benchmarks/run-mpi", methods=["POST"])
@login_required
def benchmarks_run_mpi():
    if not BENCH_DIR.exists() or len(list(BENCH_DIR.rglob("*"))) == 0:
        flash("Benchmark dataset is empty. Run: python scripts/fetch_datasets.py bench", "error")
        return redirect(url_for("benchmarks_page"))
    try:
        payload = benchmark.run_mpi_benchmark(BENCH_DIR, [1, 2, 4], 3)
        flash(f"MPI benchmark finished on {payload['dataset_images']} images ({payload['engine']}).", "success")
    except Exception as exc:
        flash(f"Benchmark failed: {type(exc).__name__}: {str(exc)[:240]}", "error")
    return redirect(url_for("benchmarks_page"))


@app.route("/benchmarks/fig/<name>")
@login_required
def benchmark_figure(name):
    if name not in {"mpi_benchmark.png", "cpu_vs_gpu.png"}:
        abort(404)
    path = config.ROOT / "docs" / "benchmarks" / name
    if not path.exists():
        abort(404)
    return send_file(path, mimetype="image/png")


@app.route("/benchmarks/upload-gpu", methods=["POST"])
@login_required
def benchmarks_upload_gpu():
    file = request.files.get("gpu_evidence")
    if not file or not file.filename:
        flash("Choose the gpu_evidence.json file produced by gpu_runner.py.", "error")
        return redirect(url_for("benchmarks_page"))
    try:
        data = json.loads(file.read().decode("utf-8"))
        if not isinstance(data, dict) or "images" not in data:
            raise ValueError("missing 'images' section")
    except Exception as exc:
        flash(f"Invalid GPU evidence file: {exc}", "error")
        return redirect(url_for("benchmarks_page"))
    GPU_EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
    GPU_EVIDENCE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    conn = db.get_conn()
    try:
        audit.append(conn, "gpu_evidence.uploaded", {
            "device": (data.get("device") or {}).get("name"), "model": data.get("model"),
            "images": len(data.get("images") or {}),
        }, current_user.id)
        conn.commit()
    finally:
        conn.close()
    flash("GPU evidence saved. Qualifying candidates will use it on the next scan.", "success")
    return redirect(url_for("benchmarks_page"))


@app.errorhandler(404)
def not_found(_error):
    return render_template("error.html", code=404, message="Page or resource not found."), 404


@app.errorhandler(413)
def too_large(_error):
    flash("Upload too large (maximum 10 MB).", "error")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
