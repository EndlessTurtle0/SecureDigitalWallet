"""Reverse image search (secondary): SerpApi Google Lens engine with local image upload.

Flow (SerpApi Image API, 2026): POST https://serpapi.com/image (multipart field `image`, max 500 KB)
-> image_id (valid 10 minutes) -> GET https://serpapi.com/search.json?engine=google_lens&image_id=...
Free plan: 250 searches/month. Requires SERPAPI_KEY and explicit consent.
"""
from __future__ import annotations

import io
from pathlib import Path

import requests
from PIL import Image

from .. import config
from .base import Candidate, ConnectorError, USER_AGENT, categorize_domain, domain_of, social_page_url

DESCRIPTION = "Reverse image search — SerpApi Google Lens (free plan 250 searches/month)"
DEFAULT_LIMIT = 25
UPLOAD_ENDPOINT = "https://serpapi.com/image"
SEARCH_ENDPOINT = "https://serpapi.com/search.json"
MAX_UPLOAD_BYTES = 500 * 1024


def _prepare_upload(path: str) -> tuple[bytes, str]:
    data = Path(path).read_bytes()
    if len(data) <= MAX_UPLOAD_BYTES and Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        return data, Path(path).name
    # Resize to a JPEG under 500 KB
    image = Image.open(io.BytesIO(data)).convert("RGB")
    for size in (1024, 800, 640, 480, 320):
        buffer = io.BytesIO()
        copy = image.copy()
        copy.thumbnail((size, size))
        copy.save(buffer, format="JPEG", quality=80)
        if buffer.tell() <= MAX_UPLOAD_BYTES:
            return buffer.getvalue(), "query.jpg"
    raise ConnectorError("Could not compress the query image under SerpApi's 500 KB upload limit")


def collect(ctx) -> list[Candidate]:
    api_key = config.get("SERPAPI_KEY")
    if not api_key:
        raise ConnectorError("SERPAPI_KEY is not set in .env")
    if not ctx.consent:
        raise ConnectorError("consent not given to send the query image to SerpApi")

    payload, filename = _prepare_upload(ctx.query_path)
    try:
        upload = requests.post(
            UPLOAD_ENDPOINT,
            files={"image": (filename, payload, "image/jpeg")},
            data={"api_key": api_key},
            headers={"User-Agent": USER_AGENT},
            timeout=30,
        )
    except requests.RequestException as exc:
        raise ConnectorError(f"SerpApi upload failed: {exc}") from exc
    if upload.status_code != 200:
        raise ConnectorError(f"SerpApi upload HTTP {upload.status_code}: {upload.text[:160]}")
    image_id = upload.json().get("image_id")
    if not image_id:
        raise ConnectorError("SerpApi upload returned no image_id")

    try:
        response = requests.get(
            SEARCH_ENDPOINT,
            params={"engine": "google_lens", "image_id": image_id, "type": "visual_matches",
                    "api_key": api_key, "hl": "en"},
            headers={"User-Agent": USER_AGENT},
            timeout=30,
        )
    except requests.RequestException as exc:
        raise ConnectorError(f"SerpApi search failed: {exc}") from exc
    if response.status_code != 200:
        raise ConnectorError(f"SerpApi search HTTP {response.status_code}: {response.text[:160]}")

    data = response.json()
    out: list[Candidate] = []
    seen: set[str] = set()
    for match in data.get("visual_matches", []):
        image_url = match.get("image") or match.get("thumbnail") or ""
        page_url = match.get("link") or ""
        if not image_url or image_url in seen:
            continue
        seen.add(image_url)
        out.append(Candidate(
            category=categorize_domain(page_url or image_url),
            source_api="serpapi",
            source_label="Reverse image search — SerpApi Google Lens",
            download_url=image_url,
            page_url=page_url,
            url=social_page_url(page_url, image_url),
            note=f"{match.get('source') or domain_of(page_url)} — {match.get('title') or ''}".strip(" —"),
        ))
        if len(out) >= ctx.limit:
            break
    return out
