"""Shared connector types and helpers."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from urllib.parse import urlparse

USER_AGENT = "CS426-SecureDigitalWallet/1.0 (student project; authorized scanning)"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}

SOCIAL_DOMAINS = {
    "instagram.com", "facebook.com", "fb.com", "fb.watch", "x.com", "twitter.com",
    "tiktok.com", "threads.net", "pinterest.com", "linkedin.com", "reddit.com",
    "youtube.com", "youtu.be", "snapchat.com",
}


class ConnectorError(Exception):
    """Raised when a source cannot be used (missing key, missing dataset, HTTP error...)."""


@dataclass
class Candidate:
    category: str
    source_api: str
    source_label: str
    download_url: str = ""
    page_url: str = ""
    url: str = ""
    dataset_id: str = ""
    local_path: str = ""
    source_type: str = "real"
    license: str = ""
    note: str = ""

    def key(self) -> str:
        return self.download_url or self.local_path or self.url

    def to_dict(self) -> dict:
        return asdict(self)


def domain_of(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def categorize_domain(url: str) -> str:
    host = domain_of(url)
    for domain in SOCIAL_DOMAINS:
        if host == domain or host.endswith("." + domain):
            return "social_media"
    return "surface_web"


def social_page_url(page_url: str, download_url: str = "") -> str:
    """Canonical reference shown to the user: prefer the page URL over a raw CDN link."""
    return page_url or download_url
