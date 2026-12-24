"""Connectors that read local dataset folders (real labelled datasets + labelled simulated resource)."""
from __future__ import annotations

from pathlib import Path

from .. import config
from .manifest import collect_dataset


def _folder(name: str) -> Path:
    return config.DATA_DIR / "datasets" / name


# --- Social media: public labelled dataset snapshot -----------------------------------------
def collect_social(args) -> list:
    return collect_dataset(args, _folder("social"), category="social_media", source_api="social_dataset",
                           source_label="Social media — public labelled dataset snapshot")


# --- Social media: Instagram manual capture (demo account, public posts, saved by the owner) -
def collect_manual_capture(args) -> list:
    return collect_dataset(args, _folder("manual_capture"), category="social_media", source_api="manual_capture",
                           source_label="Social media — Instagram manual capture (demo account, public posts)")


# --- Deep web: local approved non-indexed corpus --------------------------------------------
def collect_local_corpus(args) -> list:
    items = collect_dataset(args, _folder("local_corpus"), category="deep_web", source_api="local_corpus",
                            source_label="Deep web — local approved non-indexed corpus")
    if not items:
        from .base import ConnectorError
        raise ConnectorError("Local approved corpus is empty (data/datasets/local_corpus)")
    return items


# --- Dark web: approved threat-intelligence dataset -----------------------------------------
def collect_dark_dataset(args) -> list:
    from .base import ConnectorError
    items = collect_dataset(args, _folder("dark"), category="dark_web", source_api="dark_dataset",
                            source_label="Dark web — approved threat-intelligence dataset")
    if not items:
        raise ConnectorError("Approved dark-web dataset not found (data/datasets/dark). Place the instructor-approved dataset there.")
    return items


# --- Dark web: simulated .onion resource (clearly labelled simulated) ------------------------
def collect_simulated_onion(args) -> list:
    from .base import ConnectorError
    items = collect_dataset(args, _folder("simulated_onion"), category="dark_web", source_api="simulated_onion",
                            source_label="Dark web — simulated .onion resource (SIMULATED, not live Tor)",
                            source_type="simulated", simulated=True)
    if not items:
        raise ConnectorError("Simulated .onion resource is empty (data/datasets/simulated_onion). Run scripts/fetch_datasets.py.")
    return items
