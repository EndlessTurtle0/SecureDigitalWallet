"""Surface web connector: Openverse API (Creative Commons licensed images)."""
from __future__ import annotations

import requests

from .base import Candidate, ConnectorError, USER_AGENT

DESCRIPTION = "Openverse public API — Creative Commons licensed images from Flickr, Wikimedia and others"
DEFAULT_LIMIT = 15
ENDPOINT = "https://api.openverse.org/v1/images/"


def collect(ctx) -> list[Candidate]:
    keyword = (ctx.keyword or "portrait").strip()
    params = {"q": keyword, "page_size": min(int(ctx.limit), 20)}
    try:
        response = requests.get(ENDPOINT, params=params, headers={"User-Agent": USER_AGENT}, timeout=20)
    except requests.RequestException as exc:
        raise ConnectorError(f"Openverse request failed: {exc}") from exc
    if response.status_code != 200:
        raise ConnectorError(f"Openverse HTTP {response.status_code}")

    out: list[Candidate] = []
    for item in response.json().get("results", []):
        image_url = item.get("url")
        if not image_url:
            continue
        out.append(Candidate(
            category="surface_web",
            source_api="openverse",
            source_label=f"Openverse · {item.get('source') or 'library'}",
            download_url=image_url,
            page_url=item.get("foreign_landing_url") or "",
            url=item.get("foreign_landing_url") or image_url,
            dataset_id=item.get("id") or "",
            license=item.get("license") or "",
            note=item.get("title") or "",
        ))
        if len(out) >= ctx.limit:
            break
    return out
