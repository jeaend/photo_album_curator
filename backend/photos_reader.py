from __future__ import annotations

import io
import math
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageOps

from .db import APP_DIR, THUMB_DIR, ensure_app_dirs

PREVIEW_DIR = APP_DIR / "previews"
_LOCAL_PATH_CACHE: dict[str, str] = {}
_PATH_CACHE_WARMED = False
_PATH_CACHE_LOCK = threading.Lock()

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


def ensure_preview_path(uuid: str) -> Path:
    ensure_app_dirs()
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    return PREVIEW_DIR / f"{uuid}.jpg"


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
    edited_path = getattr(info, "path_edited", None) if getattr(info, "hasadjustments", False) else None
    orig_path = getattr(info, "path", None)
    best_local = edited_path if (edited_path and Path(edited_path).exists()) else orig_path
    uid = getattr(info, "uuid", None)
    if uid and best_local and Path(best_local).exists():
        _LOCAL_PATH_CACHE[uid] = best_local
    return {
        "uuid": uid,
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
        "path": best_local,
        "ismissing": bool(getattr(info, "ismissing", False)),
        "iscloudasset": bool(getattr(info, "iscloudasset", False)),
    }


def _is_excluded_photo(p: Any) -> bool:
    """Exclude videos, trashed/hidden items, iCloud Shared Album copies, and unsaved Messages items."""
    if (
        getattr(p, "ismovie", False)
        or not getattr(p, "isphoto", True)
        or getattr(p, "intrash", False)
        or getattr(p, "hidden", False)
    ):
        return True
    # iCloud Shared Album copies (p.shared=True, distinct from iCloud Shared Photo Library
    # p.shared_library=True) are compressed 2048px copies outside the user's main Library.
    if getattr(p, "shared", False):
        return True
    # Unsaved "Shared with You" (Messages) assets are not in the Apple Photos library
    # and cannot be added to albums or deleted via Apple Photos.
    if getattr(p, "syndicated", False) and not getattr(p, "saved_to_library", False):
        return True
    return False


def query_photos(scope: ScopeConfig, *, active_uuids_out: set[str] | None = None) -> list[dict[str, Any]]:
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
        # Double-check: never include videos, hidden/trashed photos, or unsaved Messages syndicated items.
        if _is_excluded_photo(p):
            continue
        if active_uuids_out is not None:
            p_uid = getattr(p, "uuid", None)
            if p_uid:
                active_uuids_out.add(p_uid)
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


def get_active_photo_uuids(
    *,
    album_names_to_inspect: list[str] | None = None,
) -> set[str] | tuple[set[str], dict[str, set[str]]]:
    """Return all active (non-trash, non-hidden, non-video) photo UUIDs in Apple Photos and refresh the local path cache.
    If album_names_to_inspect is provided, returns (active_uuids, {album_name: set_of_uuids_in_album}).
    """
    global _PATH_CACHE_WARMED
    active: set[str] = set()
    fresh_paths: dict[str, str] = {}
    db = get_photosdb()
    for info in db.photos(images=True, movies=False):
        if _is_excluded_photo(info):
            continue
        uid = getattr(info, "uuid", None)
        if not uid:
            continue
        active.add(uid)
        edited = getattr(info, "path_edited", None) if getattr(info, "hasadjustments", False) else None
        src = edited if (edited and Path(edited).exists()) else getattr(info, "path", None)
        if not src or not Path(src).exists():
            preview = getattr(info, "path_derivatives", None)
            if preview:
                for cand in preview:
                    if cand and Path(cand).exists():
                        src = cand
                        break
        if src and Path(src).exists():
            fresh_paths[uid] = src
    with _PATH_CACHE_LOCK:
        _LOCAL_PATH_CACHE.clear()
        _LOCAL_PATH_CACHE.update(fresh_paths)
        _PATH_CACHE_WARMED = True

    if album_names_to_inspect is None:
        return active

    target_set = set(album_names_to_inspect)
    album_members: dict[str, set[str]] = {name: set() for name in target_set}
    try:
        for album in db.album_info:
            title = getattr(album, "title", None)
            if title in target_set:
                for ph in (getattr(album, "photos", None) or []):
                    u = getattr(ph, "uuid", None)
                    if u and u in active:
                        album_members[title].add(u)
    except Exception:
        pass
    return active, album_members


def _warm_local_path_cache() -> None:
    """Populate _LOCAL_PATH_CACHE once per process from PhotosDB so previews/thumbs are instant."""
    global _PATH_CACHE_WARMED
    with _PATH_CACHE_LOCK:
        if _PATH_CACHE_WARMED:
            return
        try:
            db = get_photosdb()
            for info in db.photos(images=True, movies=False):
                uid = getattr(info, "uuid", None)
                if not uid:
                    continue
                edited = getattr(info, "path_edited", None) if getattr(info, "hasadjustments", False) else None
                src = edited if (edited and Path(edited).exists()) else getattr(info, "path", None)
                if not src or not Path(src).exists():
                    preview = getattr(info, "path_derivatives", None)
                    if preview:
                        for cand in preview:
                            if cand and Path(cand).exists():
                                src = cand
                                break
                if src and Path(src).exists():
                    _LOCAL_PATH_CACHE[uid] = src
        except Exception:
            pass
        _PATH_CACHE_WARMED = True


def _resolve_local_image_src(uuid: str) -> str | None:
    """Resolve the best local source image path for a photo UUID (fast-path via cache)."""
    cached_src = _LOCAL_PATH_CACHE.get(uuid)
    if cached_src and Path(cached_src).exists():
        return cached_src

    if not _PATH_CACHE_WARMED:
        _warm_local_path_cache()
        cached_src = _LOCAL_PATH_CACHE.get(uuid)
        if cached_src and Path(cached_src).exists():
            return cached_src

    try:
        db = get_photosdb()
        matches = [p for p in db.photos(uuid=[uuid])]
        if not matches:
            return None
        info = matches[0]
        edited = getattr(info, "path_edited", None) if getattr(info, "hasadjustments", False) else None
        src = edited if (edited and Path(edited).exists()) else getattr(info, "path", None)
        if not src or not Path(src).exists():
            preview = getattr(info, "path_derivatives", None)
            if preview:
                for cand in preview:
                    if cand and Path(cand).exists():
                        src = cand
                        break
        if not src or not Path(src).exists():
            tmp_dir = THUMB_DIR / "_tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            try:
                exported = info.export(str(tmp_dir), use_photos_export=True, timeout=30, overwrite=True)
                if exported:
                    src = exported[0]
            except Exception:
                src = None
        if src and Path(src).exists():
            _LOCAL_PATH_CACHE[uuid] = src
            return src
    except Exception:
        return None
    return None


def _render_resized_jpeg(uuid: str, dest: Path, max_size: int, quality: int = 85) -> str | None:
    if dest.exists() and dest.stat().st_size > 0:
        return str(dest)
    src = _resolve_local_image_src(uuid)
    if not src or not Path(src).exists():
        return None
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            im.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            im.save(dest, format="JPEG", quality=quality, optimize=True)
        return str(dest)
    except Exception:
        return None


def export_thumbnail(uuid: str, max_size: int = 400) -> str | None:
    """Generate (or reuse) a cached 400px JPEG thumbnail for a photo UUID. Returns path or None."""
    return _render_resized_jpeg(uuid, ensure_thumb_path(uuid), max_size=max_size, quality=85)


def export_preview(uuid: str, max_size: int = 1200) -> str | None:
    """Generate (or reuse) a cached high-res JPEG preview for the big review card. Returns path or None."""
    return _render_resized_jpeg(uuid, ensure_preview_path(uuid), max_size=max_size, quality=88)
