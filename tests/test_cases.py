"""End-to-end correctness tests using an isolated temporary workspace (no real user data touched).

Covers: registration + upload validation, SHA-256 / pHash, exact / near / unrelated / no-match /
inaccessible / missing-metadata cases, General + Custom scope validation, MPI search, deepfake
adapter (model disabled for hermetic run), forensics, evidence package, simulated NCCIA handoff,
audit-chain tamper detection, deletion.

Run:  python tests/test_cases.py
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="sdw_test_"))
os.environ["VAULT_DATA_DIR"] = str(TMP / "data")
os.environ["VAULT_RESULTS_DIR"] = str(TMP / "results")
os.environ["VAULT_DISABLE_MODEL"] = "1"
os.environ["VAULT_OFFLINE"] = "1"
os.environ["MPI_LAUNCHER"] = "auto"
os.environ["MPI_RANKS"] = "2"
sys.path.insert(0, str(ROOT))

from PIL import Image, PngImagePlugin  # noqa: E402
import imagehash  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from vault import config, db, audit  # noqa: E402

config.ensure_dirs()
db.init_db()
from app import app  # noqa: E402

PASSED = 0
FAILED = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  PASS  {name}")
    else:
        FAILED += 1
        print(f"  FAIL  {name}  {detail}")


def make_query_image() -> Image.Image:
    """Deterministic patterned image (no EXIF, no GPS -> missing-metadata case)."""
    width, height = 800, 600
    image = Image.new("RGB", (width, height))
    pixels = image.load()
    for y in range(height):
        for x in range(width):
            r = (x * 255 // width)
            g = (y * 255 // height)
            b = 128 if ((x // 40 + y // 40) % 2 == 0) else 40
            pixels[x, y] = (r, g, b)
    # distinct shapes
    for cx, cy, radius, color in ((200, 150, 70, (255, 40, 40)), (560, 420, 95, (30, 220, 120)),
                                  (430, 200, 45, (250, 240, 30)), (150, 480, 55, (30, 80, 255))):
        for y in range(max(0, cy - radius), min(height, cy + radius)):
            for x in range(max(0, cx - radius), min(width, cx + radius)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2:
                    pixels[x, y] = color
    return image


def jpeg_bytes(image: Image.Image, quality: int = 92, exif: bytes | None = None) -> bytes:
    buffer = io.BytesIO()
    kwargs = {"format": "JPEG", "quality": quality}
    if exif:
        kwargs["exif"] = exif
    image.save(buffer, **kwargs)
    return buffer.getvalue()


def run_tests() -> None:
    datasets = config.DATA_DIR / "datasets"
    for name in ("local_corpus", "social", "simulated_onion", "manual_capture", "dark"):
        (datasets / name).mkdir(parents=True, exist_ok=True)

    query = make_query_image()
    query_bytes = jpeg_bytes(query)
    query_path = TMP / "query.jpg"
    query_path.write_bytes(query_bytes)

    # --- Candidates ---
    local = datasets / "local_corpus"
    (local / "exact_copy.jpg").write_bytes(query_bytes)  # exact byte match
    near = query.resize((480, 360), Image.Resampling.LANCZOS)
    (local / "near_copy.jpg").write_bytes(jpeg_bytes(near, quality=65))
    # unrelated image: different pattern, same size
    unrelated = Image.new("RGB", (800, 600), (240, 240, 240))
    px = unrelated.load()
    for y in range(600):
        for x in range(800):
            if (x // 25) % 2 == 0 and (y // 25) % 2 == 0:
                px[x, y] = (20, 120, 200)
    (local / "unrelated.jpg").write_bytes(jpeg_bytes(unrelated))

    # social dataset: a reposted copy + a corrupted file (inaccessible case)
    social = datasets / "social"
    (social / "repost.jpg").write_bytes(jpeg_bytes(query.resize((640, 480)), quality=80))
    (social / "broken.jpg").write_bytes(b"this is not an image")
    with open(social / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        handle.write("path,url,post_ref,label,license\n")
        handle.write("repost.jpg,https://www.instagram.com/p/SIMULATEDDEMO1/,https://www.instagram.com/p/SIMULATEDDEMO1/,public_post,cc\n")
        handle.write("broken.jpg,https://www.instagram.com/p/BROKEN0002/,https://www.instagram.com/p/BROKEN0002/,public_post,cc\n")

    # simulated .onion: near copy (cropped+recompressed)
    crop = query.crop((60, 40, 760, 560)).resize((700, 520), Image.Resampling.LANCZOS)
    (datasets / "simulated_onion" / "listing_01.jpg").write_bytes(jpeg_bytes(crop, quality=70))

    # --- Reference pHash with imagehash library (consistency check) ---
    ref_hash = imagehash.phash(Image.open(io.BytesIO(query_bytes)).convert("RGB"))
    from vault.hashing import phash_bytes, sha256_bytes, similarity
    ours = phash_bytes(query_bytes)
    check("pHash matches imagehash.phash reference", ours == str(ref_hash), f"{ours} vs {ref_hash}")
    check("SHA-256 matches hashlib", sha256_bytes(query_bytes) == hashlib.sha256(query_bytes).hexdigest())

    client = TestClient(app)

    # --- Registration / login ---
    response = client.post("/register", data={"username": "tester", "password": "secret123", "csrf_token": _csrf(client, "/register")}, follow_redirects=True)
    check("register + login works", response.status_code == 200 and b"Secure image vault" in response.content)
    # logout then wrong login
    client.post("/logout", data={"csrf_token": _csrf(client, "/")}, follow_redirects=True)
    response = client.post("/login", data={"username": "tester", "password": "wrong", "csrf_token": _csrf(client, "/login")}, follow_redirects=True)
    check("wrong password rejected", b"Wrong username or password" in response.content)
    client.post("/login", data={"username": "tester", "password": "secret123", "csrf_token": _csrf(client, "/login")}, follow_redirects=True)

    # --- Upload validation ---
    csrf = _csrf(client, "/")
    response = client.post("/upload", data={"csrf_token": csrf}, files={"image": ("evil.html", io.BytesIO(b"<script>alert(1)</script>"), "text/html")}, follow_redirects=True)
    check("unsupported upload type rejected", b"Unsupported file type" in response.content)
    response = client.post("/upload", data={"csrf_token": csrf}, files={"image": ("fake.png", io.BytesIO(b"GIF89a not really an image"), "image/png")}, follow_redirects=True)
    check("fake image bytes rejected", b"not a valid image" in response.content)
    # valid upload
    response = client.post("/upload", data={"csrf_token": csrf}, files={"image": ("query.jpg", io.BytesIO(query_bytes), "image/jpeg")}, follow_redirects=True)
    check("valid upload accepted and fingerprinted", b"Image registered" in response.content and b"SHA-256" in response.content)

    conn = db.get_conn()
    image = conn.execute("SELECT * FROM images").fetchone()
    check("image ID + timestamp stored", image is not None and len(image["id"]) == 16 and bool(image["created_at"]))
    check("stored SHA-256 correct", image["sha256"] == hashlib.sha256(query_bytes).hexdigest())
    check("stored pHash correct", image["phash"] == str(ref_hash))
    enc_path = config.DATA_DIR / "encrypted" / image["enc_name"]
    check("original stored encrypted (not plaintext)", enc_path.exists() and b"\xff\xd8\xff" not in enc_path.read_bytes()[:16])
    check("audit chain ok after upload", audit.verify_chain(conn)["ok"])
    image_id = image["id"]

    # --- Custom scan validation ---
    csrf = _csrf(client, f"/scan/new/{image_id}")
    response = client.post("/scan/run", data={"csrf_token": csrf, "image_id": image_id, "mode": "custom", "keyword": "x"}, follow_redirects=True)
    check("custom scan with no source rejected", b"Select at least one source" in response.content)
    response = client.post("/scan/run", data={"csrf_token": csrf, "image_id": image_id, "mode": "custom", "sources": ["bogus_source"], "keyword": "x"}, follow_redirects=True)
    check("custom scan with unknown source rejected", b"Unknown source" in response.content)
    conn.close()

    # --- General scan ---
    csrf = _csrf(client, f"/scan/new/{image_id}")
    response = client.post("/scan/run", data={
        "csrf_token": csrf, "image_id": image_id, "mode": "general", "keyword": "portrait",
        "ranks": "2", "deepfake_threshold": "50",
    }, follow_redirects=False)
    check("general scan redirects to result", response.status_code in (302, 303) and "/scan/" in response.headers.get("location", ""))
    scan_id = response.headers["location"].rsplit("/", 1)[-1]
    _wait_for_scan(scan_id)
    conn = db.get_conn()
    scan = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    check("scan completed and stored result", scan is not None and scan["status"] == "completed" and scan["result_json"] is not None)
    result = json.loads(scan["result_json"])
    scope = {s["id"]: s for s in result["scope"]}
    check("all four categories covered in General Scan", {s["category"] for s in result["scope"]} == {"surface_web", "social_media", "deep_web", "dark_web"})
    check("reverse search without consent is skipped (not sent)", scope["google_vision"]["status"] == "skipped")
    check("Openverse handled as unavailable in offline test", scope["openverse"]["status"] == "unavailable")
    check("Instagram API without token is unavailable", scope["instagram_api"]["status"] == "unavailable")
    check("dark dataset empty is unavailable (not no-match)", scope["dark_dataset"]["status"] == "unavailable")
    check("simulated .onion clearly labelled simulated", scope["simulated_onion"]["type"] == "simulated" and scope["simulated_onion"]["status"] == "ok")
    check("MPI engine actually used (mpi4py collectives)", "mpi4py" in str(result["mpi"]["engine"]).lower(), str(result["mpi"]["engine"]))
    check("MPI ranks = 2 requested and used", result["mpi"]["ranks"] == 2 and result["mpi"]["requested_ranks"] == 2, str(result["mpi"]))
    check("per-rank workload recorded", len(result["mpi"]["per_rank"]) == 2 and sum(p["assigned"] for p in result["mpi"]["per_rank"]) == result["counts"]["scanned"])

    matches = result["matches"]
    by_source = {}
    for m in matches:
        by_source.setdefault(m["source_api"], []).append(m)
    check("exact copy matched with SHA-256 (100%)", any(m["exact"] and m["similarity"] == 100.0 for m in by_source.get("local_corpus", [])), str([(m["exact"], m["similarity"]) for m in by_source.get("local_corpus", [])]))
    check("near copy matched by pHash >= 60%", any((not m["exact"]) and m["similarity"] >= 60 for m in by_source.get("local_corpus", [])), str([(m["similarity"], m["hamming"]) for m in by_source.get("local_corpus", [])]))
    check("unrelated image is no-match (< 60%)", any(n["source_api"] == "local_corpus" and n["similarity"] < 60 for n in result["no_match"]), str([(n["similarity"]) for n in result["no_match"]]))
    check("social repost matched and tagged social_media", any(m["category"] == "social_media" and m["source_api"] == "social_dataset" for m in matches))
    check("simulated onion match tagged dark_web + simulated", any(m["category"] == "dark_web" and m["source_type"] == "simulated" for m in matches))
    check("corrupt candidate recorded as inaccessible (separate)", len(result["inaccessible"]) == 1 and "broken.jpg" in result["inaccessible"][0]["dataset_id"], str(result["inaccessible"])[:300])
    check("deepfake analysis only for qualifying candidates", result["counts"]["qualifying"] == len(matches) and all(m["deepfake"]["status"] == "model_unavailable" for m in matches))
    check("missing metadata flagged on synthetic query", "missing_or_stripped_exif" in result["forensics_query"]["flags"])
    check("GPS absent flagged on synthetic query", "gps_absent" in result["forensics_query"]["flags"])
    check("GPS full value never stored in result", "gps_full" not in json.dumps(result))
    check("audit chain ok after scan", audit.verify_chain(conn)["ok"])

    # --- Custom scan restricted to social dataset only ---
    csrf = _csrf(client, f"/scan/new/{image_id}")
    response = client.post("/scan/run", data={
        "csrf_token": csrf, "image_id": image_id, "mode": "custom", "sources": ["social_dataset"],
        "keyword": "portrait", "ranks": "2", "deepfake_threshold": "50",
    }, follow_redirects=False)
    scan2_id = response.headers["location"].rsplit("/", 1)[-1]
    _wait_for_scan(scan2_id)
    result2 = json.loads(conn.execute("SELECT result_json FROM scans WHERE id = ?", (scan2_id,)).fetchone()["result_json"])
    check("custom scan only used selected source", all(c["source_api"] == "social_dataset" for c in result2["matches"] + result2["no_match"] + result2["inaccessible"]))
    check("custom scan excludes other selected-scope candidates", not any(c["source_api"] in ("local_corpus", "simulated_onion") for c in result2["matches"] + result2["no_match"]))
    check("custom scan scope shows only selected source", [s["id"] for s in result2["scope"]] == ["social_dataset"])

    # --- Result page / images / evidence package ---
    response = client.get(f"/scan/{scan_id}")
    check("result page renders", response.status_code == 200 and b"MPI distributed search execution" in response.content)
    match = matches[0]
    response = client.get(f"/candidate/{match['candidate_id']}/image")
    check("candidate thumbnail route serves image", response.status_code == 200 and response.content[:2] == b"\xff\xd8")
    response = client.get(f"/scan/{scan_id}/evidence")
    check("evidence package download works", response.status_code == 200 and response.content[:2] == b"PK")
    zip_path = TMP / "evidence.zip"
    zip_path.write_bytes(response.content)
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        complaint = json.loads(archive.read("complaint_package.json"))
        verification = json.loads(archive.read("audit/verification.json"))
        report_html = archive.read("report.html").decode("utf-8")
    check("package has complaint, report, images, metadata, audit", "complaint_package.json" in names and "report.html" in names and any(n.startswith("images/query_") for n in names) and any(n.startswith("metadata/match_") for n in names) and "audit/audit_log.json" in names)
    check("package marks draft + limitations + not submitted", "DRAFT" in complaint["status"] and bool(complaint["model_limitations"]) and "not" in report_html.lower())
    check("package audit chain verified ok", verification["ok"] is True)
    check("package masks GPS (no gps_full / authorized_gps)", "gps_full" not in json.dumps(complaint) and "authorized_gps" not in json.dumps(complaint))

    # --- Image detail original integrity ---
    response = client.get(f"/image/{image_id}")
    check("image detail verifies original hash", b"match the stored values" in response.content)

    # --- Simulated NCCIA submission ---
    response = client.get(f"/scan/{scan_id}/report")
    check("report review page shows consent + official channel", response.status_code == 200 and b"consent" in response.content.lower() and b"nccia.gov.pk" in response.content)
    csrf = _csrf(client, f"/scan/{scan_id}/report")
    response = client.post(f"/scan/{scan_id}/report", data={"csrf_token": csrf}, follow_redirects=True)
    check("report without consent rejected", b"Consent is required" in response.content)
    response = client.post(f"/scan/{scan_id}/report", data={"csrf_token": csrf, "consent": "1"}, follow_redirects=True)
    check("simulated submission created and nothing transmitted", b"Simulated submission" in response.content and b"Nothing was transmitted" in response.content)
    submission = conn.execute("SELECT * FROM submissions WHERE scan_id = ?", (scan_id,)).fetchone()
    check("submission row stored as simulated", submission is not None and "simulated" in submission["status"] and submission["consent"] == 1)
    record_files = list((config.DATA_DIR / "submissions").glob("submission_*.json"))
    check("submission record file written locally", len(record_files) >= 1 and "SIMULATED" in record_files[0].read_text(encoding="utf-8"))

    # --- Audit tamper detection ---
    before = audit.verify_chain(conn)
    record_id = before["records"] if before["records"] > 3 else 2
    client.post("/audit/tamper", data={"csrf_token": _csrf(client, "/audit"), "record_id": str(record_id)}, follow_redirects=True)
    tampered = audit.verify_chain(conn)
    check("deliberate tamper detected at the modified record", tampered["ok"] is False and tampered["broken_at"] == record_id, str(tampered))
    response = client.get("/audit")
    check("audit page shows broken chain", b"FAILED at record" in response.content)

    # --- Deletion control ---
    response = client.post(f"/image/{image_id}/delete", data={"csrf_token": _csrf(client, f"/image/{image_id}")}, follow_redirects=True)
    conn2 = db.get_conn()
    check("image row deleted", conn2.execute("SELECT COUNT(*) AS n FROM images").fetchone()["n"] == 0)
    check("encrypted original removed", not enc_path.exists())
    check("scan data deleted with image", conn2.execute("SELECT COUNT(*) AS n FROM scans").fetchone()["n"] == 0)
    conn2.close()
    check("delete page response ok", response.status_code == 200)
    conn.close()


def _wait_for_scan(scan_id: str, timeout: float = 60.0) -> None:
    """Wait for FastAPI's background scan worker thread to finish."""
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        conn = db.get_conn()
        try:
            row = conn.execute("SELECT status FROM scans WHERE id = ?", (scan_id,)).fetchone()
        finally:
            conn.close()
        if row and row["status"] != "running":
            return
        time.sleep(0.15)


def _csrf(client, path: str) -> str:
    """Fetch a page and extract its CSRF token."""
    import re
    response = client.get(path)
    match = re.search(r'name="csrf_token" value="([^"]+)"', response.text)
    return match.group(1) if match else ""


if __name__ == "__main__":
    print(f"Workspace: {TMP}")
    try:
        run_tests()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        FAILED += 1
    print(f"\nRESULT: {PASSED} passed, {FAILED} failed")
    sys.exit(1 if FAILED else 0)
