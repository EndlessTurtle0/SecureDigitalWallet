"""Metadata forensics: EXIF, timestamps, camera model, editing software, GPS policy, consistency flags.

Metadata cannot establish uploader identity or current location. GPS values are masked by default;
the full values are kept out of stored scan results and only included in an evidence package
when an authorized handler explicitly opts in.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from .hashing import sha256_file

EDITING_SOFTWARE_HINTS = (
    "photoshop", "gimp", "lightroom", "snapseed", "canva", "pixlr", "facetune", "remini", "meitu",
    "illustrator", "after effects", "topaz", "picsart", "stable diffusion", "midjourney", "dall",
    "firefly", "generated", "ai",
)

EXIF_IFD = 0x8769
GPS_IFD = 0x8825
TAG_MAKE = 271
TAG_MODEL = 272
TAG_SOFTWARE = 305
TAG_DATETIME = 306
TAG_DATETIME_ORIGINAL = 36867
TAG_DATETIME_DIGITIZED = 36868
TAG_LENS_MODEL = 42036


def _clean(value):
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="ignore").strip("\x00 ").strip()
        except Exception:
            return None
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    try:
        return float(value)
    except Exception:
        return str(value)[:120]


def _rational(value) -> float:
    try:
        if isinstance(value, tuple) and len(value) == 2:
            return float(value[0]) / float(value[1]) if value[1] else 0.0
        return float(value)
    except Exception:
        return 0.0


def _dms_to_deg(dms, ref) -> float | None:
    if not dms or len(dms) != 3:
        return None
    degrees = _rational(dms[0]) + _rational(dms[1]) / 60.0 + _rational(dms[2]) / 3600.0
    if str(ref or "").upper() in ("S", "W"):
        degrees = -degrees
    return round(degrees, 6)


def _parse_dt(text) -> datetime | None:
    if not text:
        return None
    text = str(text).strip().strip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d"):
        try:
            return datetime.strptime(text[:19] if "%H" in fmt else text[:10], fmt)
        except ValueError:
            continue
    return None


def extract(path: str | Path, source_url: str = "", page_url: str = "", collection_time: str | None = None) -> dict:
    path = Path(path)
    stat = path.stat()
    file_mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    out: dict = {
        "file": path.name,
        "format": None,
        "width": None,
        "height": None,
        "size_bytes": stat.st_size,
        "evidence_sha256": sha256_file(path),
        "source_url": source_url,
        "page_url": page_url,
        "collection_time": collection_time or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_modified": file_mtime.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exif_present": False,
        "camera_make": None,
        "camera_model": None,
        "lens_model": None,
        "software": None,
        "datetime_original": None,
        "datetime_digitized": None,
        "datetime_file_tag": None,
        "gps_present": False,
        "gps_masked": None,
        "gps_full": None,
        "flags": [],
        "flag_details": {},
        "summary": "",
    }
    exif_data = None
    try:
        with Image.open(path) as image:
            out["format"] = image.format
            out["width"], out["height"] = image.size
            exif_data = image.getexif()
    except Exception as exc:
        out["flags"].append("unreadable_metadata")
        out["flag_details"]["unreadable_metadata"] = str(exc)[:120]
        out["summary"] = "Image metadata could not be read."
        return out

    if exif_data:
        out["exif_present"] = bool(len(exif_data) > 0)
        out["camera_make"] = _clean(exif_data.get(TAG_MAKE))
        out["camera_model"] = _clean(exif_data.get(TAG_MODEL))
        out["software"] = _clean(exif_data.get(TAG_SOFTWARE))
        out["datetime_file_tag"] = _clean(exif_data.get(TAG_DATETIME))
        exif_ifd = exif_data.get_ifd(EXIF_IFD) or {}
        out["datetime_original"] = _clean(exif_ifd.get(TAG_DATETIME_ORIGINAL))
        out["datetime_digitized"] = _clean(exif_ifd.get(TAG_DATETIME_DIGITIZED))
        out["lens_model"] = _clean(exif_ifd.get(TAG_LENS_MODEL))
        gps_ifd = exif_data.get_ifd(GPS_IFD) or {}
        if gps_ifd:
            lat = _dms_to_deg(gps_ifd.get(2), gps_ifd.get(1))
            lon = _dms_to_deg(gps_ifd.get(4), gps_ifd.get(3))
            if lat is not None and lon is not None:
                out["gps_present"] = True
                out["gps_full"] = {"lat": lat, "lon": lon}
                out["gps_masked"] = f"{lat:.1f}, {lon:.1f} (rounded ~11 km)"

    flags: list[str] = out["flags"]
    details: dict = out["flag_details"]

    missing_camera = not out["camera_make"] and not out["camera_model"]
    missing_dt = not out["datetime_original"]
    if not out["exif_present"] or (missing_camera and missing_dt):
        flags.append("missing_or_stripped_exif")
        details["missing_or_stripped_exif"] = "No EXIF block, or no camera/timestamp fields. Common for synthetic, edited or re-saved images."
    if missing_camera:
        flags.append("missing_camera_model")
        details["missing_camera_model"] = "Camera make/model not found."
    if missing_dt:
        flags.append("missing_exif_timestamp")
        details["missing_exif_timestamp"] = "EXIF DateTimeOriginal not found."

    software = out["software"]
    if software:
        lowered = str(software).lower()
        if any(hint in lowered for hint in EDITING_SOFTWARE_HINTS):
            flags.append("editing_software_detected")
            details["editing_software_detected"] = f"Software tag: {software}"
        else:
            details["software_tag"] = f"Camera/device firmware or software tag: {software}"

    dt_original = _parse_dt(out["datetime_original"])
    dt_digitized = _parse_dt(out["datetime_digitized"])
    if dt_original and dt_digitized and abs((dt_original - dt_digitized).total_seconds()) > 86400:
        flags.append("exif_timestamps_inconsistent")
        details["exif_timestamps_inconsistent"] = f"DateTimeOriginal {out['datetime_original']} vs DateTimeDigitized {out['datetime_digitized']}"
    if dt_original:
        file_naive = file_mtime.replace(tzinfo=None)
        if abs((file_naive - dt_original).total_seconds()) > 2 * 86400:
            flags.append("timestamp_inconsistent")
            details["timestamp_inconsistent"] = f"EXIF {out['datetime_original']} vs file time {out['file_modified']}"

    if out["gps_present"]:
        flags.append("gps_present_masked")
        details["gps_present_masked"] = "GPS tags found. Values masked; full values only in authorized evidence handling."
    else:
        flags.append("gps_absent")
        details["gps_absent"] = "No GPS tags (expected for synthetic or privacy-stripped images)."

    consistency_issues = [f for f in flags if f in ("editing_software_detected", "exif_timestamps_inconsistent", "timestamp_inconsistent", "unreadable_metadata")]
    missing_issues = [f for f in flags if f.startswith("missing_")]
    if not flags or (not consistency_issues and not missing_issues):
        out["summary"] = "Metadata present; no inconsistency detected. Metadata does not prove authenticity or identity."
    else:
        parts = []
        if missing_issues:
            parts.append("missing/incomplete metadata: " + ", ".join(missing_issues))
        if consistency_issues:
            parts.append("inconsistencies: " + ", ".join(consistency_issues))
        out["summary"] = "; ".join(parts) + ". Metadata cannot establish uploader identity or current location."
    return out


def strip_gps(out: dict) -> dict:
    """Remove full GPS values before storing or displaying."""
    copy = dict(out)
    copy.pop("gps_full", None)
    return copy
