from __future__ import annotations

import io
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageOps

from .db import THUMB_DIR, ensure_app_dirs

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    # HEIC support is optional at import time; thumbnail generation will fail gracefully per-photo.
    pass


@dataclass
class ScopeConfig:
    start_date: str | None = None
    end_date: str | None = None
    center_lat: float | None = None
    center_lon: float | None = None
    radius_km: float | None = None
    home_lat: float | None = None
    home_lon: float | None = None
    home_radius_km: float | None = None
    exclude_home: bool = False
    include_missing_gps: bool = True
    travel_buffer_days: int = 0
    exclude_date_ranges: list[tuple[str, str]] | None = None  # ISO date/datetime strings
    exclude_screenshots: bool = False
    exclude_favorites: bool = False
    library_filter: str = "both"  # "both" | "personal" | "shared"


def _parse_iso(dt: str | datetime | None) -> datetime | None:
    if dt is None:
        return None
    if isinstance(dt, datetime):
        return dt
    # Accept date-only or full ISO strings.
    try:
        if len(dt) == 10:
            return datetime.fromisoformat(dt + "T00:00:00")
        return datetime.fromisoformat(dt.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def classify_orientation(width: int | None, height: int | None) -> str | None:
    if not width or not height:
        return None
    ratio = width / height
    if 0.95 <= ratio <= 1.05:
        return "square"
    return "landscape" if width > height else "portrait"


def ensure_thumb_path(uuid: str) -> Path:
    ensure_app_dirs()
    return THUMB_DIR / f"{uuid}.jpg"


def get_photosdb():
    # Imported lazily so the module can be imported on non-mac dev machines for partial work.
    import osxphotos  # type: ignore

    return osxphotos.PhotosDB()


def _photo_to_dict(info: Any) -> dict[str, Any]:
    # osxphotos.PhotoInfo exposes attributes; we normalize defensively.
    lat = getattr(info, "latitude", None)
    lon = getattr(info, "longitude", None)
    width = getattr(info, "width", None)
    height = getattr(info, "height", None)
    dt = getattr(info, "date", None)
    if isinstance(dt, datetime):
        taken_at = dt.replace(tzinfo=None).isoformat()
    else:
        taken_at = None
    place = None
    place_obj = getattr(info, "place", None)
    if place_obj is not None:
        # place may have names like address_str or name
        place = getattr(place_obj, "name", None) or getattr(place_obj, "address_str", None) or str(place_obj)
    return {
        "uuid": getattr(info, "uuid", None),
        "filename": getattr(info, "original_filename", None) or getattr(info, "filename", None) or "unknown",
        "taken_at": taken_at,
        "lat": lat,
        "lon": lon,
        "place_name": place,
        "width": width,
        "height": height,
        "orientation": classify_orientation(width, height),
        "is_screenshot": bool(getattr(info, "screenshot", False)),
        "is_favorite": bool(getattr(info, "favorite", False)),
        "is_shared_library": bool(getattr(info, "shared_library", False)),
        "path": getattr(info, "path", None),
        "ismissing": bool(getattr(info, "ismissing", False)),
        "iscloudasset": bool(getattr(info, "iscloudasset", False)),
    }


def query_photos(scope: ScopeConfig) -> list[dict[str, Any]]:
    """Query Apple Photos via osxphotos and apply scope filters. Never includes videos."""
    db = get_photosdb()
    # HARD GUARDRAIL: Never touch videos (still photos only).
    photos = list(db.photos(images=True, movies=False))
    start = _parse_iso(scope.start_date)
    end = _parse_iso(scope.end_date)
    if end is not None:
        # Treat end_date as inclusive day.
        if len(scope.end_date or "") == 10:
            end = end + timedelta(days=1) - timedelta(seconds=1)
    if start is not None and scope.travel_buffer_days:
        start = start - timedelta(days=scope.travel_buffer_days)
    if end is not None and scope.travel_buffer_days:
        end = end + timedelta(days=scope.travel_buffer_days)

    excluded_ranges: list[tuple[datetime, datetime]] = []
    for rng in (scope.exclude_date_ranges or []):
        if not rng or len(rng) != 2:
            continue
        rs = _parse_iso(rng[0])
        re = _parse_iso(rng[1])
        if not rs or not re:
            continue
        if len((rng[0] or "")) == 10:
            rs = rs.replace(hour=0, minute=0, second=0, microsecond=0)
        if len((rng[1] or "")) == 10:
            re = re.replace(hour=23, minute=59, second=59, microsecond=999999)
        excluded_ranges.append((rs, re))

    lib_filter = (scope.library_filter or "both").lower()
    out: list[dict[str, Any]] = []
    for p in photos:
        # Double-check: never include videos or already-trashed items.
        if getattr(p, "ismovie", False) or not getattr(p, "isphoto", True) or getattr(p, "intrash", False):
            continue
        item = _photo_to_dict(p)
        taken = _parse_iso(item.get("taken_at"))

        # Date filter
        if start and (taken is None or taken < start):
            continue
        if end and (taken is None or taken > end):
            continue
        # Exclude specific date ranges (used by yearly scan to skip trip-covered dates)
        if taken and any(rs <= taken <= re for rs, re in excluded_ranges):
            continue

        # Library & flag filters
        if lib_filter == "personal" and item.get("is_shared_library"):
            continue
        if lib_filter == "shared" and not item.get("is_shared_library"):
            continue
        if scope.exclude_screenshots and item.get("is_screenshot"):
            continue
        if scope.exclude_favorites and item.get("is_favorite"):
            continue

        lat, lon = item.get("lat"), item.get("lon")
        has_gps = lat is not None and lon is not None

        # Location filter (if configured)
        if scope.center_lat is not None and scope.center_lon is not None and scope.radius_km is not None:
            if has_gps:
                dist = haversine_km(lat, lon, scope.center_lat, scope.center_lon)
                if dist > scope.radius_km:
                    continue
            else:
                # Missing GPS fallback: include only if inside date window and toggle is on
                if not (scope.include_missing_gps and start and end and taken and start <= taken <= end):
                    continue

        # Optional home exclusion
        if scope.exclude_home and has_gps and scope.home_lat is not None and scope.home_lon is not None:
            home_r = scope.home_radius_km or 5.0
            if haversine_km(lat, lon, scope.home_lat, scope.home_lon) <= home_r:
                continue

        item.pop("path", None)
        item.pop("ismissing", None)
        item.pop("iscloudasset", None)
        out.append(item)

    # Stable sort by date
    out.sort(key=lambda x: (x.get("taken_at") or "", x.get("uuid") or ""))
    return out


def export_thumbnail(uuid: str, max_size: int = 400) -> str | None:
    """Generate (or reuse) a cached JPEG thumbnail for a photo UUID. Returns path or None."""
    dest = ensure_thumb_path(uuid)
    if dest.exists() and dest.stat().st_size > 0:
        return str(dest)

    try:
        import osxphotos  # type: ignore

        db = osxphotos.PhotosDB()
        matches = [p for p in db.photos(uuid=[uuid])]
        if not matches:
            return None
        info = matches[0]

        # Prefer local path; for cloud-only assets osxphotos may expose a preview path.
        src = getattr(info, "path", None)
        if not src or not Path(src).exists():
            # Try osxphotos path_edited or preview derivation paths if available.
            preview = getattr(info, "path_derivatives", None)
            if preview:
                # path_derivatives may be a list of paths
                for cand in preview:
                    if cand and Path(cand).exists():
                        src = cand
                        break
        if not src or not Path(src).exists():
            # As a last resort, attempt to export via osxphotos export (may materialize/download depending on settings).
            # We keep this conservative: export only the thumbnail-sized derivative to temp then resize.
            tmp_dir = THUMB_DIR / "_tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            try:
                exported = info.export(str(tmp_dir), use_photos_export=True, timeout=30, overwrite=True)
                if exported:
                    src = exported[0]
            except Exception:
                src = None
        if not src or not Path(src).exists():
            return None

        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            im.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            im.save(dest, format="JPEG", quality=85, optimize=True)
        return str(dest)
    except Exception:
        return None
