"""Reverse image search (primary): Google Cloud Vision Web Detection.

Free tier: first 1,000 units/month. Accepts image bytes (base64), so local private images work.
Returns matching image URLs and the pages that contain them. Results on social domains are tagged
social_media, all other domains are tagged surface_web.
"""
from __future__ import annotations

import base64
from pathlib import Path

import requests

from .. import config
from .base import Candidate, ConnectorError, USER_AGENT, categorize_domain, domain_of, social_page_url

DESCRIPTION = "Reverse image search — Google Cloud Vision Web Detection (free tier 1,000/month)"
DEFAULT_LIMIT = 30
ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"


def collect(ctx) -> list[Candidate]:
    api_key = config.get("GOOGLE_VISION_API_KEY")
    if not api_key:
        raise ConnectorError("GOOGLE_VISION_API_KEY is not set in .env")
    if not ctx.consent:
        raise ConnectorError("consent not given to send the query image to Google Vision")

    content = base64.b64encode(Path(ctx.query_path).read_bytes()).decode("ascii")
    body = {
        "requests": [{
            "image": {"content": content},
            "features": [{"type": "WEB_DETECTION", "maxResults": int(ctx.limit)}],
        }]
    }
    try:
        response = requests.post(f"{ENDPOINT}?key={api_key}", json=body, timeout=30,
                                 headers={"User-Agent": USER_AGENT})
    except requests.RequestException as exc:
        raise ConnectorError(f"Google Vision request failed: {exc}") from exc
    if response.status_code != 200:
        message = ""
        try:
            message = response.json().get("error", {}).get("message", "")
        except ValueError:
            pass
        raise ConnectorError(f"Google Vision HTTP {response.status_code}: {message[:160]}")

    payload = response.json()
    responses = payload.get("responses") or [{}]
    web = responses[0].get("webDetection") or {}
    if responses[0].get("error"):
        raise ConnectorError("Google Vision error: " + str(responses[0]["error"].get("message", ""))[:160])

    out: list[Candidate] = []
    seen: set[str] = set()

    def add(download_url: str, page_url: str, note: str) -> None:
        if not download_url or download_url in seen or len(out) >= ctx.limit:
            return
        seen.add(download_url)
        page = page_url or ""
        page_category = categorize_domain(page or download_url)
        candidate = Candidate(
            category=page_category,
            source_api="google_vision",
            source_label="Reverse image search — Google Vision Web Detection",
            download_url=download_url,
            page_url=page,
            url=social_page_url(page, download_url),
            note=note,
        )
        out.append(candidate)

    # Pages that contain the image (full or partial matches)
    for page in web.get("pagesWithMatchingImages", []):
        page_url = page.get("url") or ""
        image_url = ""
        for group in ("fullMatchingImages", "partialMatchingImages"):
            items = page.get(group) or []
            if items:
                image_url = items[0].get("url") or ""
                break
        if image_url:
            add(image_url, page_url, f"page match ({domain_of(page_url)})")

    # Standalone full and partial matching images
    for group, label in (("fullMatchingImages", "full match"), ("partialMatchingImages", "partial match")):
        for item in web.get(group, []):
            add(item.get("url") or "", "", label)

    # Visually similar images (may be below the similarity threshold -> no-match)
    for item in web.get("visuallySimilarImages", []):
        add(item.get("url") or "", "", "visually similar (reverse search)")

    return out
