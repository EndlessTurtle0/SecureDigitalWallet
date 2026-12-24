"""Social media connector: Instagram demo account via the official Meta API only.

Routes:
  A. Own media        GET {base}/me/media  (the demo Creator/Business account's own posts)
  B. Business Discovery  GET {base}/{ig_user_id}?fields=business_discovery.username(<user>){media{...}}
     (other public Creator/Business accounts; needs app roles in dev mode, App Review in production)
No unofficial automation or scraping is used. Personal accounts have no API route.
"""
from __future__ import annotations

import requests

from .. import config
from .base import Candidate, ConnectorError, USER_AGENT

DESCRIPTION = "Instagram demo account — official API (own media + business discovery of professional accounts)"
DEFAULT_LIMIT = 30
MEDIA_FIELDS = "id,media_type,media_url,permalink,timestamp"


def collect(ctx) -> list[Candidate]:
    token = config.get("IG_DEMO_ACCESS_TOKEN")
    if not token:
        raise ConnectorError("IG_DEMO_ACCESS_TOKEN is not set (official Instagram API token for the demo Creator/Business account)")
    base = config.get("IG_API_BASE", "https://graph.instagram.com/v23.0").rstrip("/")
    out: list[Candidate] = []
    seen: set[str] = set()

    def add_media(media, label):
        for item in media or []:
            if item.get("media_type") not in ("IMAGE", "CAROUSEL_ALBUM"):
                continue
            url = item.get("media_url")
            if not url or url in seen:
                continue
            seen.add(url)
            out.append(Candidate(
                category="social_media",
                source_api="instagram_api",
                source_label=label,
                download_url=url,
                page_url=item.get("permalink") or "",
                url=item.get("permalink") or url,
                dataset_id=item.get("id") or "",
                note=item.get("timestamp") or "",
            ))

    # Route A: own media
    try:
        resp = requests.get(f"{base}/me/media",
                            params={"fields": MEDIA_FIELDS, "limit": int(ctx.limit), "access_token": token},
                            headers={"User-Agent": USER_AGENT}, timeout=25)
    except requests.RequestException as exc:
        raise ConnectorError(f"Instagram API request failed: {exc}") from exc
    if resp.status_code != 200:
        raise ConnectorError(f"Instagram API HTTP {resp.status_code}: {resp.text[:160]}")
    add_media(resp.json().get("data"), "Instagram demo account — own media (official API)")

    # Route B: Business Discovery for other professional accounts (optional)
    usernames = [u.strip().lstrip("@") for u in (config.get("IG_DISCOVERY_USERNAMES") or "").split(",") if u.strip()]
    ig_user_id = config.get("IG_DEMO_USER_ID")
    if usernames and ig_user_id:
        for username in usernames:
            fields = f"business_discovery.username({username}){{media.limit({min(int(ctx.limit), 25)}){{{MEDIA_FIELDS}}}}}"
            try:
                disc = requests.get(f"{base}/{ig_user_id}", params={"fields": fields, "access_token": token},
                                    headers={"User-Agent": USER_AGENT}, timeout=25)
            except requests.RequestException as exc:
                raise ConnectorError(f"Instagram business discovery failed: {exc}") from exc
            if disc.status_code != 200:
                raise ConnectorError(f"Instagram business discovery HTTP {disc.status_code}: {disc.text[:160]}")
            media = (disc.json().get("business_discovery") or {}).get("media", {}).get("data")
            add_media(media, f"Instagram business discovery @{username} (official API)")
            if len(out) >= ctx.limit:
                break

    return out[: ctx.limit]
