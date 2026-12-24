"""Connector registry: scope definitions, validation and dispatch.

Categories (the four supported source categories):
  surface_web, social_media, deep_web, dark_web
"""
from __future__ import annotations

from . import archive_org, dataset_sources, google_vision, instagram_api, openverse, serpapi
from .base import Candidate, ConnectorError

CATEGORIES = [
    ("surface_web", "Surface web"),
    ("social_media", "Social media"),
    ("deep_web", "Deep web"),
    ("dark_web", "Dark web"),
]
CATEGORY_LABELS = dict(CATEGORIES)

# id -> spec. Every source is listed in the Custom Scan panel.
SOURCES = [
    {
        "id": "google_vision", "category": "surface_web",
        "label": "Reverse image search — Google Vision Web Detection (open web + social hits)",
        "type": "real", "consent": True, "env": "GOOGLE_VISION_API_KEY",
        "collect": google_vision.collect, "limit": google_vision.DEFAULT_LIMIT,
        "description": google_vision.DESCRIPTION,
    },
    {
        "id": "serpapi", "category": "surface_web",
        "label": "Reverse image search — SerpApi Google Lens (open web + social hits)",
        "type": "real", "consent": True, "env": "SERPAPI_KEY",
        "collect": serpapi.collect, "limit": serpapi.DEFAULT_LIMIT,
        "description": serpapi.DESCRIPTION,
    },
    {
        "id": "openverse", "category": "surface_web",
        "label": "Openverse — public Creative Commons image library",
        "type": "real", "consent": False, "env": None,
        "collect": openverse.collect, "limit": openverse.DEFAULT_LIMIT,
        "description": openverse.DESCRIPTION,
    },
    {
        "id": "social_dataset", "category": "social_media",
        "label": "Social media — public labelled dataset snapshot",
        "type": "real", "consent": False, "env": None,
        "collect": dataset_sources.collect_social, "limit": 40,
        "description": "Local snapshot of a public social-media image dataset (data/datasets/social)",
    },
    {
        "id": "instagram_api", "category": "social_media",
        "label": "Instagram demo account — official API (own media / business discovery)",
        "type": "real", "consent": False, "env": "IG_DEMO_ACCESS_TOKEN",
        "collect": instagram_api.collect, "limit": instagram_api.DEFAULT_LIMIT,
        "description": instagram_api.DESCRIPTION,
    },
    {
        "id": "manual_capture", "category": "social_media",
        "label": "Instagram manual capture — public posts saved with the demo account",
        "type": "real", "consent": False, "env": None,
        "collect": dataset_sources.collect_manual_capture, "limit": 40,
        "description": "Images from public posts saved manually via the demo account (data/datasets/manual_capture)",
    },
    {
        "id": "archive_org", "category": "deep_web",
        "label": "Internet Archive — authorized non-indexed repository",
        "type": "real", "consent": False, "env": None,
        "collect": archive_org.collect, "limit": archive_org.DEFAULT_LIMIT,
        "description": archive_org.DESCRIPTION,
    },
    {
        "id": "local_corpus", "category": "deep_web",
        "label": "Local approved corpus — non-indexed repository folder",
        "type": "real", "consent": False, "env": None,
        "collect": dataset_sources.collect_local_corpus, "limit": 40,
        "description": "Approved non-indexed corpus stored in data/datasets/local_corpus",
    },
    {
        "id": "dark_dataset", "category": "dark_web",
        "label": "Dark web — approved threat-intelligence dataset",
        "type": "real", "consent": False, "env": None,
        "collect": dataset_sources.collect_dark_dataset, "limit": 40,
        "description": "Instructor-approved dark-web threat-intelligence dataset (data/datasets/dark)",
    },
    {
        "id": "simulated_onion", "category": "dark_web",
        "label": "Dark web — simulated .onion resource (labelled SIMULATED)",
        "type": "simulated", "consent": False, "env": None,
        "collect": dataset_sources.collect_simulated_onion, "limit": 20,
        "description": "Simulated Tor resource used for lawful testing (data/datasets/simulated_onion)",
    },
]
SOURCES_BY_ID = {spec["id"]: spec for spec in SOURCES}
REVERSE_SEARCH_IDS = {"google_vision", "serpapi"}
REVERSE_CATEGORIES = {"surface_web", "social_media"}


def validate_scope(mode: str, selected_ids: list[str]) -> tuple[list[str], list[str]]:
    """Return (valid source ids, errors). General Scan uses every source; Custom Scan needs a valid selection."""
    errors: list[str] = []
    if mode == "general":
        return [spec["id"] for spec in SOURCES], errors
    if mode != "custom":
        return [], [f"Unknown scan mode: {mode}"]
    valid: list[str] = []
    for source_id in selected_ids or []:
        if source_id not in SOURCES_BY_ID:
            errors.append(f"Unknown source: {source_id}")
        elif source_id not in valid:
            valid.append(source_id)
    if not valid and not errors:
        errors.append("Select at least one source for a Custom Scan.")
    return valid, errors


def allowed_categories(source_ids: list[str]) -> set[str]:
    return {SOURCES_BY_ID[sid]["category"] for sid in source_ids if sid in SOURCES_BY_ID}


def allowed_categories_for_source(source_id: str, scope_categories: set[str]) -> set[str]:
    """Reverse-search results are restricted to the surface/social categories inside the selected scope."""
    if source_id in REVERSE_SEARCH_IDS:
        return scope_categories & REVERSE_CATEGORIES
    spec = SOURCES_BY_ID.get(source_id)
    return {spec["category"]} & scope_categories if spec else set()


__all__ = [
    "Candidate", "ConnectorError", "CATEGORIES", "CATEGORY_LABELS", "SOURCES", "SOURCES_BY_ID",
    "REVERSE_SEARCH_IDS", "validate_scope", "allowed_categories", "allowed_categories_for_source",
]
