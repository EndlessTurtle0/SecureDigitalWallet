"""Deep web connector: Internet Archive (authorized public repository, not in normal search indexes)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import requests

from .base import Candidate, ConnectorError, USER_AGENT

DESCRIPTION = "Internet Archive (archive.org) — authorized public repository"
DEFAULT_LIMIT = 6
SEARCH = "https://archive.org/advancedsearch.php"
METADATA = "https://archive.org/metadata/{identifier}"
MAX_FILE_BYTES = 12 * 1024 * 1024


def collect(ctx) -> list[Candidate]:
    keyword = (ctx.keyword or "photograph").strip()
    query = f'mediatype:(image) AND ({keyword})'
    params = {
        "q": query,
        "fl[]": "identifier",
        "rows": str(min(int(ctx.limit) * 3, 30)),
        "output": "json",
    }
    try:
        response = requests.get(SEARCH, params=params, headers={"User-Agent": USER_AGENT}, timeout=(5, 12))
    except requests.RequestException as exc:
        raise ConnectorError(f"Internet Archive request failed: {exc}") from exc
    if response.status_code != 200:
        raise ConnectorError(f"Internet Archive HTTP {response.status_code}")

    identifiers = [doc["identifier"] for doc in response.json().get("response", {}).get("docs", []) if doc.get("identifier")]

    def _meta(identifier: str):
        try:
            meta_resp = requests.get(METADATA.format(identifier=quote(identifier)), headers={"User-Agent": USER_AGENT}, timeout=(5, 10))
            if meta_resp.status_code != 200:
                return None
            return meta_resp.json().get("files", [])
        except (requests.RequestException, ValueError):
            return None

    out: list[Candidate] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        metas = list(pool.map(_meta, identifiers))
    for identifier, files in zip(identifiers, metas):
        if len(out) >= ctx.limit:
            break
        if not files:
            continue
        for file_info in files:
            name = file_info.get("name") or ""
            lower = name.lower()
            if not lower.endswith((".jpg", ".jpeg", ".png")):
                continue
            if "thumb" in lower:
                continue
            try:
                size = int(file_info.get("size") or 0)
            except ValueError:
                size = 0
            if size and size > MAX_FILE_BYTES:
                continue
            if len(out) >= ctx.limit:
                break
            out.append(Candidate(
                category="deep_web",
                source_api="archive_org",
                source_label="Internet Archive (authorized repository)",
                download_url=f"https://archive.org/download/{quote(identifier)}/{quote(name)}",
                page_url=f"https://archive.org/details/{identifier}",
                url=f"https://archive.org/details/{identifier}",
                dataset_id=f"{identifier}/{name}",
                note=file_info.get("format") or "",
            ))
            break
    return out
