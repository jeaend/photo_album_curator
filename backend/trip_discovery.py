from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .db import get_setting, list_projects
from .photos_reader import get_photosdb

_TRIP_NAME_RE = re.compile(
    r"^(?P<trip>.+)_(?P<start>\d{4}-\d{2}-\d{2})_(?P<end>\d{4}-\d{2}-\d{2})$"
)
_IMAGE_EXTS = {".jpg", ".jpeg", ".heic", ".heif", ".png", ".tif", ".tiff", ".webp"}


def parse_trip_name_dates(folder_or_album_name: str) -> dict[str, str] | None:
    """Parse '<Trip_Name>_YYYY-MM-DD_YYYY-MM-DD' into {trip_slug, trip_display, start_date, end_date}."""
    name = (folder_or_album_name or "").strip()
    if not name or name.lower().startswith("full_year_"):
        return None
    m = _TRIP_NAME_RE.match(name)
    if not m:
        return None
    trip_raw = m.group("trip").strip("_- ")
    start = m.group("start")
    end = m.group("end")
    if not trip_raw:
        return None
    try:
        ds = datetime.strptime(start, "%Y-%m-%d")
        de = datetime.strptime(end, "%Y-%m-%d")
    except ValueError:
        return None
    if ds > de:
        return None
    return {
        "name": name,
        "trip_slug": trip_raw,
        "trip_display": re.sub(r"[_]+", " ", trip_raw).strip(),
        "start_date": start,
        "end_date": end,
    }


def _overlaps_year(start_date: str, end_date: str, year: str) -> bool:
    if not start_date or not end_date or len(year) != 4:
        return False
    return start_date[:4] <= year <= end_date[:4]


def _clamp_to_year(start_date: str, end_date: str, year: str) -> tuple[str, str] | None:
    if not _overlaps_year(start_date, end_date, year):
        return None
    s = max(start_date[:10], f"{year}-01-01")
    e = min(end_date[:10], f"{year}-12-31")
    return (s, e) if s <= e else None


def _export_base_dirs(default_exports_dir: Path) -> list[Path]:
    bases: list[Path] = []
    seen: set[str] = set()
    custom = get_setting("export_base_dir")
    for raw in (custom, str(default_exports_dir)):
        if not raw:
            continue
        p = Path(raw).expanduser()
        try:
            key = str(p.resolve())
        except Exception:
            key = str(p)
        if key not in seen:
            seen.add(key)
            bases.append(p)
    return bases


def _count_images_in_dir(folder: Path) -> int:
    try:
        return sum(1 for f in folder.iterdir() if f.is_file() and f.suffix.lower() in _IMAGE_EXTS)
    except Exception:
        return 0


def discover_trips_for_year(
    year: str,
    *,
    default_exports_dir: Path,
    exclude_project_id: str | None = None,
    include_photos_albums: bool = True,
    include_album_photo_uuids: bool = False,
) -> list[dict[str, Any]]:
    """
    Discover trips overlapping `year` across three sources:
      1. Active trip projects in SQLite DB
      2. Export folders matching <export_base>/<year>/<Trip_Name>_<YYYY-MM-DD>_<YYYY-MM-DD>/
      3. Apple Photos albums matching <Trip_Name>_<YYYY-MM-DD>_<YYYY-MM-DD> inside folder <year>

    Returns a merged, deduplicated list sorted by start_date ascending.
    """
    year = str(year).strip()[:4]
    if len(year) != 4 or not year.isdigit():
        return []

    merged: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _upsert_entry(
        *,
        name: str,
        trip_slug: str,
        trip_display: str,
        start_date: str,
        end_date: str,
        source: str,
        project_id: str | None = None,
        export_path: str | None = None,
        file_count: int | None = None,
        album_photo_count: int | None = None,
        album_photo_uuids: list[str] | None = None,
    ) -> None:
        clamped = _clamp_to_year(start_date, end_date, year)
        if not clamped:
            return
        key = (start_date[:10], end_date[:10], trip_slug.lower())
        entry = merged.get(key)
        if entry is None:
            entry = {
                "name": name,
                "trip_slug": trip_slug,
                "trip_display": trip_display,
                "start_date": start_date[:10],
                "end_date": end_date[:10],
                "clamped_start": clamped[0],
                "clamped_end": clamped[1],
                "sources": [],
                "project_id": project_id,
                "export_paths": [],
                "file_count": 0,
                "album_photo_count": 0,
                "album_photo_uuids": [],
            }
            merged[key] = entry
        if source not in entry["sources"]:
            entry["sources"].append(source)
        if project_id and not entry["project_id"]:
            entry["project_id"] = project_id
            # Prefer canonical DB project name when present
            entry["name"] = name
            entry["trip_slug"] = trip_slug
            entry["trip_display"] = trip_display
        if export_path and export_path not in entry["export_paths"]:
            entry["export_paths"].append(export_path)
        if file_count is not None:
            entry["file_count"] = max(entry["file_count"], file_count)
        if album_photo_count is not None:
            entry["album_photo_count"] = max(entry["album_photo_count"], album_photo_count)
        if album_photo_uuids:
            existing = set(entry["album_photo_uuids"])
            for u in album_photo_uuids:
                if u not in existing:
                    entry["album_photo_uuids"].append(u)
                    existing.add(u)

    # 1. Active DB trip projects
    for p in list_projects():
        if p.get("type") != "trip":
            continue
        if exclude_project_id and p.get("id") == exclude_project_id:
            continue
        start = (p.get("start_date") or "")[:10]
        end = (p.get("end_date") or "")[:10]
        if not start or not end or not _overlaps_year(start, end, year):
            continue
        raw_name = str(p.get("name") or p.get("id") or "Trip")
        parsed = parse_trip_name_dates(raw_name)
        if parsed:
            trip_slug = parsed["trip_slug"]
            trip_display = parsed["trip_display"]
        else:
            trip_slug = raw_name
            trip_display = re.sub(r"[_]+", " ", raw_name).strip()
        _upsert_entry(
            name=raw_name,
            trip_slug=trip_slug,
            trip_display=trip_display,
            start_date=start,
            end_date=end,
            source="project",
            project_id=p.get("id"),
        )

    # 2. Export folders on disk: <base>/<year>/ and <base>/<year-1>/ (for cross-year trips)
    prev_year = str(int(year) - 1)
    for base in _export_base_dirs(default_exports_dir):
        for y_dir_name in (year, prev_year):
            year_dir = base / y_dir_name
            if not year_dir.is_dir():
                continue
            try:
                children = sorted(year_dir.iterdir(), key=lambda x: x.name)
            except Exception:
                continue
            for child in children:
                if not child.is_dir() or child.name.startswith("."):
                    continue
                parsed = parse_trip_name_dates(child.name)
                if not parsed:
                    continue
                if not _overlaps_year(parsed["start_date"], parsed["end_date"], year):
                    continue
                _upsert_entry(
                    name=parsed["name"],
                    trip_slug=parsed["trip_slug"],
                    trip_display=parsed["trip_display"],
                    start_date=parsed["start_date"],
                    end_date=parsed["end_date"],
                    source="export_folder",
                    export_path=str(child),
                    file_count=_count_images_in_dir(child),
                )

    # 3. Apple Photos albums matching <Trip_Name>_YYYY-MM-DD_YYYY-MM-DD inside <year> (or top-level)
    if include_photos_albums:
        try:
            db = get_photosdb()
            for album in db.album_info:
                title = getattr(album, "title", None) or ""
                parsed = parse_trip_name_dates(title)
                if not parsed:
                    continue
                if not _overlaps_year(parsed["start_date"], parsed["end_date"], year):
                    continue
                folders = list(getattr(album, "folder_names", None) or [])
                # Accept if inside the year (or prev_year) folder, or top-level (no folder)
                if folders and (year not in folders and prev_year not in folders):
                    continue
                uuids: list[str] = []
                photo_count = 0
                try:
                    album_photos = getattr(album, "photos", None) or []
                    photo_count = len(album_photos)
                    if include_album_photo_uuids:
                        uuids = [getattr(ph, "uuid", None) for ph in album_photos if getattr(ph, "uuid", None)]
                except Exception:
                    pass
                _upsert_entry(
                    name=parsed["name"],
                    trip_slug=parsed["trip_slug"],
                    trip_display=parsed["trip_display"],
                    start_date=parsed["start_date"],
                    end_date=parsed["end_date"],
                    source="photos_album",
                    album_photo_count=photo_count,
                    album_photo_uuids=uuids,
                )
        except Exception:
            # Photos DB may be unavailable without Full Disk Access; filesystem + DB trips still work.
            pass

    results = list(merged.values())
    results.sort(key=lambda r: (r["start_date"], r["end_date"], r["name"].lower()))
    if not include_album_photo_uuids:
        for r in results:
            r.pop("album_photo_uuids", None)
    return results
