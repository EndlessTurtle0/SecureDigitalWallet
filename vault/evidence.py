"""Evidence package + NCCIA complaint draft (user-reviewed, simulated submission only)."""
from __future__ import annotations

import html
import io
import json
import sqlite3
import uuid
import zipfile
from pathlib import Path

from . import audit, config, crypto_store, db, forensics
from .deepfake.cpu_reference import model_limits
from .hashing import sha256_file

OFFICIAL_NCCIA_URL = "https://nccia.gov.pk/"
OFFICIAL_NCCIA_NOTE = ("Official National Cyber Crime Investigation Agency (NCCIA) complaint channel. "
                       "Verify the address in your browser before you send any complaint or evidence. "
                       "This project never transmits complaints or private evidence automatically.")


def _load_scan(conn: sqlite3.Connection, scan_id: str, user_id: int | None = None):
    scan = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    if not scan:
        return None, None, None
    if user_id is not None and scan["user_id"] != user_id:
        return None, None, None
    result = json.loads(scan["result_json"] or "{}")
    image = conn.execute("SELECT * FROM images WHERE id = ?", (scan["image_id"],)).fetchone()
    user = conn.execute("SELECT id, username FROM users WHERE id = ?", (scan["user_id"],)).fetchone()
    return scan, result, (image, user)


def build_complaint(conn: sqlite3.Connection, scan_id: str, include_full_gps: bool = False, user_id: int | None = None) -> dict | None:
    scan, result, extras = _load_scan(conn, scan_id, user_id)
    if not scan:
        return None
    image, user = extras
    verification = audit.verify_chain(conn)
    query = dict(result.get("query") or {})
    matches = []
    for match in result.get("matches", []):
        entry = {key: match.get(key) for key in (
            "idx", "category", "source_api", "source_label", "source_type", "url", "page_url", "dataset_id",
            "sha256", "phash", "hamming", "similarity", "exact", "collected_at", "forensics", "deepfake", "note", "license",
        )}
        if include_full_gps and match.get("local_path"):
            path = config.resolve_path(match["local_path"])
            if path.exists():
                full = forensics.extract(path).get("gps_full")
                if full:
                    entry["authorized_gps"] = full
        matches.append(entry)

    return {
        "title": "SecureDigitalWallet — draft complaint package for NCCIA",
        "status": "DRAFT — NOT SUBMITTED. User review and consent are required before any handoff.",
        "generated_at": db.utcnow(),
        "complainant": {"username": user["username"] if user else "unknown"},
        "vault_image": {
            "image_id": image["id"] if image else None,
            "original_name": image["original_name"] if image else None,
            "sha256": image["sha256"] if image else None,
            "phash": image["phash"] if image else None,
            "registered_at": image["created_at"] if image else None,
        },
        "scan": {"id": scan_id, "mode": scan["mode"], "scope": json.loads(scan["scope_json"] or "{}"), "threshold": result.get("threshold")},
        "matches": matches,
        "no_match_count": result.get("counts", {}).get("no_match", 0),
        "inaccessible": result.get("inaccessible", []),
        "forensics_query": result.get("forensics_query", {}),
        "deepfake_model": result.get("deepfake", {}),
        "model_limitations": model_limits(),
        "threshold_note": ("60% perceptual similarity (or exact SHA-256) is a project rule to qualify a candidate for deepfake "
                           "analysis. It is not a validated identity match and can produce false positives and false negatives."),
        "audit_verification": {"ok": verification["ok"], "broken_at": verification["broken_at"], "reason": verification["reason"], "records": verification["records"]},
        "include_full_gps": bool(include_full_gps),
        "official_channel": {"name": "NCCIA", "url": OFFICIAL_NCCIA_URL, "note": OFFICIAL_NCCIA_NOTE},
    }


def _report_html(complaint: dict) -> str:
    esc = html.escape

    def row(label, value):
        return f"<tr><th>{esc(str(label))}</th><td>{esc(str(value))}</td></tr>"

    match_blocks = []
    for match in complaint.get("matches", []):
        df = match.get("deepfake") or {}
        fz = match.get("forensics") or {}
        match_blocks.append(
            "<section class='match'><h3>Match " + esc(str(match.get("idx"))) + " — " + esc(str(match.get("category"))) + "</h3><table>"
            + row("Source", match.get("source_label"))
            + row("Source type", match.get("source_type"))
            + row("URL / dataset ID", match.get("url") or match.get("dataset_id"))
            + row("Page / post reference", match.get("page_url") or "—")
            + row("Collected at", match.get("collected_at"))
            + row("SHA-256", match.get("sha256"))
            + row("pHash", match.get("phash"))
            + row("Hamming distance", match.get("hamming"))
            + row("Similarity %", match.get("similarity"))
            + row("Exact SHA-256 match", "yes" if match.get("exact") else "no")
            + row("Deepfake likelihood %", df.get("score") if df.get("score") is not None else df.get("label"))
            + row("Deepfake label", df.get("label"))
            + row("Deepfake model", df.get("model"))
            + row("Classification threshold", df.get("threshold"))
            + row("Computed on", df.get("device"))
            + row("Camera model", fz.get("camera_model") or "not present")
            + row("EXIF DateTimeOriginal", fz.get("datetime_original") or "not present")
            + row("Software tag", fz.get("software") or "not present")
            + row("GPS", fz.get("gps_masked") or "not present")
            + row("Metadata flags", ", ".join(fz.get("flags") or []))
            + "</table></section>"
        )
    no_matches = "<p>No qualifying matches were found.</p>" if not match_blocks else "".join(match_blocks)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Complaint package draft</title>
<style>body{{font-family:Arial,sans-serif;margin:24px;max-width:1000px;color:#1b2430}}h1{{font-size:22px}}
table{{border-collapse:collapse;width:100%;margin:8px 0 18px}}th,td{{border:1px solid #c8d0da;padding:6px 8px;text-align:left;
vertical-align:top;font-size:13px;word-break:break-all}}th{{background:#eef2f6;width:230px}}.note{{background:#fff5d6;border:1px solid #e6c35c;padding:10px;border-radius:6px}}
.match{{border-top:2px solid #d9e0e8;padding-top:8px;margin-top:14px}}</style></head><body>
<h1>SecureDigitalWallet — draft complaint package</h1>
<p class="note">{esc(complaint['status'])}</p>
<table>
{row('Generated at', complaint['generated_at'])}
{row('Complainant', complaint['complainant']['username'])}
{row('Vault image ID', complaint['vault_image']['image_id'])}
{row('Original file name', complaint['vault_image']['original_name'])}
{row('SHA-256', complaint['vault_image']['sha256'])}
{row('pHash', complaint['vault_image']['phash'])}
{row('Scan mode', complaint['scan']['mode'])}
{row('Similarity threshold %', complaint['scan']['threshold'])}
{row('Matches', len(complaint.get('matches', [])))}
{row('No-match candidates', complaint.get('no_match_count'))}
{row('Inaccessible candidates', len(complaint.get('inaccessible', [])))}
{row('Audit chain intact', 'yes' if complaint['audit_verification']['ok'] else 'NO — broken at record ' + str(complaint['audit_verification']['broken_at']))}
</table>
<h2>Matches</h2>{no_matches}
<h2>Metadata forensics of the query image</h2><pre>{esc(json.dumps(complaint.get('forensics_query', {}), indent=2, default=str))}</pre>
<h2>Model limitations</h2><p>{esc(complaint['model_limitations'])}</p>
<h2>Threshold note</h2><p>{esc(complaint['threshold_note'])}</p>
<h2>Official channel (not contacted)</h2><p>{esc(complaint['official_channel']['note'])}<br>{esc(complaint['official_channel']['url'])}</p>
</body></html>"""


def build_evidence_zip(conn: sqlite3.Connection, scan_id: str, include_full_gps: bool = False,
                       user_id: int | None = None, record_audit: bool = True) -> tuple[Path, str] | None:
    scan, result, extras = _load_scan(conn, scan_id, user_id)
    if not scan:
        return None
    image, user = extras
    complaint = build_complaint(conn, scan_id, include_full_gps=include_full_gps, user_id=user_id)
    if complaint is None:
        return None

    out_dir = config.DATA_DIR / "evidence"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{scan_id}_evidence.zip"

    verification = audit.verify_chain(conn)
    chain = audit.chain_excerpt(conn, limit=100)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("complaint_package.json", json.dumps(complaint, indent=2, default=str))
        archive.writestr("report.html", _report_html(complaint))
        archive.writestr("MODEL_LIMITATIONS.txt", model_limits() + "\n\n" + complaint["threshold_note"] + "\n")
        archive.writestr("audit/audit_log.json", json.dumps(chain, indent=2, default=str))
        archive.writestr("audit/verification.json", json.dumps(verification, indent=2, default=str))
        archive.writestr("README.txt",
                         "SecureDigitalWallet evidence package (DRAFT, not submitted).\n"
                         "Contents: complaint_package.json, report.html, images/, metadata/, audit/, MODEL_LIMITATIONS.txt\n"
                         "GPS values are masked unless the handler explicitly included full GPS for authorized evidence handling.\n"
                         f"Official NCCIA channel (verify before use): {OFFICIAL_NCCIA_URL}\n")

        # Query image (decrypted only inside this authorized export)
        if image:
            try:
                query_bytes = crypto_store.load_decrypted(image["enc_name"])
                archive.writestr(f"images/query_{image['id'][:8]}{Path(image['original_name']).suffix or '.img'}", query_bytes)
            except Exception:
                pass

        for match in result.get("matches", []):
            idx = match.get("idx")
            local = match.get("local_path")
            if local:
                path = config.resolve_path(local)
                if path.exists():
                    archive.write(path, f"images/match_{idx}{path.suffix}")
            meta = dict(match.get("forensics") or {})
            if include_full_gps and local and config.resolve_path(local).exists():
                full = forensics.extract(config.resolve_path(local)).get("gps_full")
                if full:
                    meta["authorized_gps"] = full
            archive.writestr(f"metadata/match_{idx}.json", json.dumps(meta, indent=2, default=str))

    zip_sha = sha256_file(zip_path)
    if record_audit:
        audit.append(conn, "evidence.exported", {
            "scan_id": scan_id, "zip": zip_path.name, "zip_sha256": zip_sha, "include_full_gps": bool(include_full_gps),
        }, user_id)
        conn.commit()
    return zip_path, zip_sha


def create_simulated_submission(conn: sqlite3.Connection, scan_id: str, user_id: int, consent: bool,
                                include_full_gps: bool = False) -> dict | None:
    """Simulated NCCIA handoff: writes a local record only. No network request is made."""
    scan, result, extras = _load_scan(conn, scan_id, user_id)
    if not scan:
        return None
    if not consent:
        raise ValueError("Consent is required: review the package and tick the consent box.")
    built = build_evidence_zip(conn, scan_id, include_full_gps=include_full_gps, user_id=user_id, record_audit=False)
    if built is None:
        return None
    zip_path, zip_sha = built

    submission_id = uuid.uuid4().hex[:12]
    created_at = db.utcnow()
    submissions_dir = config.DATA_DIR / "submissions"
    submissions_dir.mkdir(parents=True, exist_ok=True)
    record_path = submissions_dir / f"submission_{submission_id}.json"
    record = {
        "submission_id": submission_id,
        "status": "SIMULATED — not transmitted",
        "created_at": created_at,
        "scan_id": scan_id,
        "user_id": user_id,
        "consent_given": True,
        "consent_text": "I reviewed this evidence package and consent to use it for a complaint through the official NCCIA channel.",
        "evidence_zip": zip_path.name,
        "evidence_zip_sha256": zip_sha,
        "official_channel": {"name": "NCCIA", "url": OFFICIAL_NCCIA_URL, "note": OFFICIAL_NCCIA_NOTE},
        "transmission": "none (simulated submission; no complaint or private evidence was sent automatically)",
    }
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    conn.execute(
        "INSERT INTO submissions (id, user_id, scan_id, package_name, consent, status, created_at) VALUES (?,?,?,?,?,?,?)",
        (submission_id, user_id, scan_id, zip_path.name, 1, "simulated_ready_for_user_handoff", created_at),
    )
    audit.append(conn, "report.simulated_submission", {
        "submission_id": submission_id, "scan_id": scan_id, "evidence_zip": zip_path.name,
        "evidence_zip_sha256": zip_sha, "consent": True, "transmitted": False,
    }, user_id)
    conn.commit()
    return record
