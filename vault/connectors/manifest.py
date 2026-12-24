"""Shared reader for dataset folders (manifest.csv or plain image folders)."""
from __future__ import annotations

import csv
from pathlib import Path

from .base import Candidate, ConnectorError, IMAGE_EXTS


def collect_dataset(ctx, folder: Path, *, category: str, source_api: str, source_label: str,
                    source_type: str = "real", simulated: bool = False) -> list[Candidate]:
    """Read candidates from <folder>/manifest.csv (columns: path,url,post_ref,label,license)
    or, when no manifest exists, from image files found in the folder."""
    if not folder.exists():
        raise ConnectorError(f"Dataset folder not found: {folder.relative_to(folder.parents[2]) if len(folder.parents) > 2 else folder}")

    candidates: list[Candidate] = []
    manifest = folder / "manifest.csv"

    if manifest.exists():
        with open(manifest, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rel = (row.get("path") or "").strip()
                if not rel:
                    continue
                path = (folder / rel).resolve()
                if not path.exists():
                    continue
                url = (row.get("url") or "").strip() or (row.get("post_ref") or "").strip()
                if simulated and not url:
                    url = f"http://{path.stem}.simulated.onion/media/{path.name}"
                candidates.append(Candidate(
                    category=category,
                    source_api=source_api,
                    source_label=source_label,
                    url=url or f"dataset:{folder.name}/{rel}",
                    page_url=(row.get("post_ref") or "").strip(),
                    dataset_id=f"{folder.name}/{rel}",
                    local_path=str(path),
                    source_type=source_type,
                    license=(row.get("license") or "").strip(),
                    note=(row.get("label") or "").strip(),
                ))
                if len(candidates) >= ctx.limit:
                    break
        return candidates

    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = path.relative_to(folder).as_posix()
        url = f"http://{path.stem}.simulated.onion/media/{path.name}" if simulated else f"dataset:{folder.name}/{rel}"
        candidates.append(Candidate(
            category=category,
            source_api=source_api,
            source_label=source_label,
            url=url,
            dataset_id=f"{folder.name}/{rel}",
            local_path=str(path.resolve()),
            source_type=source_type,
            note="simulated .onion resource (not live Tor)" if simulated else "",
        ))
        if len(candidates) >= ctx.limit:
            break
    return candidates
