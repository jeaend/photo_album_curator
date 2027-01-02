from __future__ import annotations

import asyncio
import json
import queue
import subprocess
import threading
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Generator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from .analyzer import ClipEmbedder, analyze_photo_file, assign_clusters, cosine_similarity, _parse_iso
from .db import (
    THUMB_DIR,
    assign_project_photo,
    bulk_set_declutter_status,
    delete_photos_by_uuids,
    delete_project,
    ensure_app_dirs,
    get_conn,
    get_declutter_later_uuids,
    get_declutter_trash_uuids,
    get_declutter_year_summary,
    get_photo,
    get_project,
    get_project_photo_uuids,
    get_trip_lookup,
    init_db,
    list_cached_photo_uuids,
    list_declutter_photos,
    list_project_photos,
    list_projects,
    mark_declutter_synced,
    mark_project_photos_synced,
    reconcile_removed_from_declutter_albums,
    record_declutter_scanned_range,
    row_to_dict,
    get_setting,
    set_declutter_stack_winner,
    set_declutter_status,
    set_setting,
    reject_stack_losers,
    set_project_photo_big_print,
    set_project_photo_status,
    set_stack_winner,
    trash_declutter_stack_losers,
    update_project_targets,
    upsert_photo,
    upsert_project,
    utc_now,
)
from .photos_reader import (
    ScopeConfig,
    ensure_preview_path,
    ensure_thumb_path,
    export_preview,
    export_thumbnail,
    get_active_photo_uuids,
    query_photos,
)
from .photos_sync import album_exists, export_photos_to_folder, sync_album
from .recommender import recommend_print_target, trip_days, yearly_balance_summary
from .trip_discovery import discover_trips_for_year

app = FastAPI(title="Photo Curator", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000", "null"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
EXPORTS_DIR = Path(__file__).resolve().parent.parent / "exports"

# Lazy global embedder (loaded on first scan that needs it)
_embedder: ClipEmbedder | None = None
_embedder_lock = threading.Lock()


def get_embedder() -> ClipEmbedder:
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            _embedder = ClipEmbedder()
        return _embedder


@app.on_event("startup")
def _startup() -> None:
    ensure_app_dirs()
    init_db()


def _json_dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False)


def _sse(event: dict[str, Any]) -> str:
    return f"data: {_json_dumps(event)}\n\n"


def _slugify_name(name: str) -> str:
    """Slugify a display name while preserving hyphens (used for album/folder names)."""
    out = []
    for ch in name.strip():
        if ch.isalnum() or ch == "-":
            out.append(ch)
        elif ch in (" ", "_", "."):
            out.append("_")
    slug = "".join(out).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug[:80] or "Trip"


def _slugify(name: str) -> str:
    # Back-compat alias; prefer _slugify_name for user-facing names.
    return _slugify_name(name)


def _project_year(project: dict[str, Any]) -> str:
    start = project.get("start_date") or ""
    end = project.get("end_date") or ""
    for candidate in (start, end):
        if candidate and len(candidate) >= 4 and candidate[:4].isdigit():
            return candidate[:4]
    pid = project.get("id", "")
    for token in pid.replace("-", ":").split(":"):
        if len(token) == 4 and token.isdigit():
            return token
    return str(datetime.now().year)


def _project_album_name(project: dict[str, Any]) -> str:
    """Canonical name used for Photos album, export folder, and project display."""
    ptype = project.get("type")
    start = (project.get("start_date") or "")[:10]
    end = (project.get("end_date") or "")[:10]
    if ptype == "yearly":
        year = start[:4] or end[:4] or _project_year(project)
        return f"Full_Year_{year}"

    name = project.get("name") or project.get("id") or "Trip"
    display = name
    # Strip legacy prefixes like "Book - Trip: ..."
    for prefix in ("Book - Trip:", "Book -", "Trip:"):
        if display.lower().startswith(prefix.lower()):
            display = display[len(prefix):].strip()
    if ":" in display and display.lower().startswith("book"):
        display = display.split(":", 1)[1].strip()
    # If the stored name already looks like our canonical pattern, keep it.
    slug = _slugify_name(display)
    if not slug:
        slug = "Trip"
    # Avoid duplicating dates if already present.
    has_dates = bool(start and end and start in slug and end in slug)
    if has_dates:
        return slug
    parts = [slug]
    if start and end:
        parts.extend([start, end])
    elif start:
        parts.append(start)
    return "_".join(parts)


def _project_export_dir(project: dict[str, Any]) -> Path:
    """Build export dir as: <base>/<year>/<album_name>/ (base defaults to project exports/)."""
    base = Path(get_setting("export_base_dir") or EXPORTS_DIR).expanduser()
    year = _project_year(project)
    album = _project_album_name(project)
    return base / year / album


def _trip_date_ranges_for_year(year: str, *, exclude_project_id: str | None = None) -> list[tuple[str, str]]:
    """Return trip date ranges overlapping the given year from DB projects, export folders, and Photos albums."""
    discovered = discover_trips_for_year(
        year,
        default_exports_dir=EXPORTS_DIR,
        exclude_project_id=exclude_project_id,
        include_photos_albums=True,
    )
    seen: set[tuple[str, str]] = set()
    ranges: list[tuple[str, str]] = []
    for t in discovered:
        rng = (t["clamped_start"], t["clamped_end"])
        if rng not in seen:
            seen.add(rng)
            ranges.append(rng)
    return ranges


def _parse_scope_from_project(project: dict[str, Any], body: dict[str, Any] | None = None) -> ScopeConfig:
    body = body or {}
    exclude_date_ranges = None
    if project.get("type") == "yearly":
        year = _project_year(project)
        exclude_date_ranges = _trip_date_ranges_for_year(year, exclude_project_id=project.get("id"))
    return ScopeConfig(
        start_date=project.get("start_date"),
        end_date=project.get("end_date"),
        center_lat=project.get("center_lat"),
        center_lon=project.get("center_lon"),
        radius_km=project.get("radius_km"),
        home_lat=body.get("home_lat"),
        home_lon=body.get("home_lon"),
        home_radius_km=body.get("home_radius_km"),
        exclude_home=bool(body.get("exclude_home", False)),
        include_missing_gps=bool(body.get("include_missing_gps", True)),
        travel_buffer_days=int(body.get("travel_buffer_days", project.get("type") == "trip" and 1 or 0)),
        exclude_date_ranges=exclude_date_ranges,
    )


def _photo_payload(photo: dict[str, Any], project_id: str, *, progress_done: int, progress_total: int, replaces_winner_uuid: str | None = None) -> dict[str, Any]:
    return {
        "type": "photo_analyzed",
        "uuid": photo["uuid"],
        "filename": photo.get("filename"),
        "taken_at": photo.get("taken_at"),
        "place_name": photo.get("place_name"),
        "thumb_url": f"/api/photos/{photo['uuid']}/thumb",
        "sharpness": photo.get("sharpness"),
        "exposure_score": photo.get("exposure_score"),
        "quality_score": photo.get("quality_score"),
        "is_blurry": bool(photo.get("is_blurry")),
        "is_screenshot": bool(photo.get("is_screenshot")),
        "is_favorite": bool(photo.get("is_favorite")),
        "is_shared_library": bool(photo.get("is_shared_library")),
        "clutter_score": photo.get("clutter_score"),
        "clutter_label": photo.get("clutter_label"),
        "orientation": photo.get("orientation"),
        "width": photo.get("width"),
        "height": photo.get("height"),
        "cluster_id": photo.get("cluster_id"),
        "is_stack_winner": bool(photo.get("is_stack_winner")),
        "replaces_winner_uuid": replaces_winner_uuid,
        "status": photo.get("status", "unreviewed"),
        "big_print": bool(photo.get("big_print")),
        "source": photo.get("source"),
        "progress": {"done": progress_done, "total": progress_total},
    }


def _load_embedding_for_photo(photo_row: dict[str, Any] | None) -> Any:
    if not photo_row:
        return None
    blob = photo_row.get("embedding")
    if not blob:
        return None
    try:
        import numpy as np

        return np.frombuffer(blob, dtype=np.float32)
    except Exception:
        return None


def _cluster_incremental(
    photo: dict[str, Any],
    clusters: list[dict[str, Any]],
    *,
    similarity_threshold: float = 0.88,
    time_window_seconds: int = 120,
) -> str | None:
    """Assign photo to an existing in-memory cluster or create one. Updates photo in place."""

    emb = photo.get("embedding_vec")
    ts = _parse_iso(photo.get("taken_at"))
    if emb is not None and ts is not None:
        for cluster in clusters:
            rep_emb = cluster.get("rep_embedding")
            rep_time = cluster.get("rep_time")
            if rep_emb is None or rep_time is None:
                continue
            dt = abs((ts - rep_time).total_seconds())
            if dt > time_window_seconds:
                continue
            sim = cosine_similarity(emb, rep_emb)
            if sim >= similarity_threshold:
                photo["cluster_id"] = cluster["id"]
                cluster["members"].append(photo)
                # Winner is highest quality_score
                winner = max(cluster["members"], key=lambda p: (p.get("quality_score") or 0.0, p.get("sharpness") or 0.0))
                prev_winner = cluster.get("winner_uuid")
                cluster["winner_uuid"] = winner["uuid"]
                for m in cluster["members"]:
                    m["is_stack_winner"] = 1 if m["uuid"] == winner["uuid"] else 0
                photo["_replaces_winner_uuid"] = prev_winner if prev_winner != winner["uuid"] else None
                return photo["_replaces_winner_uuid"]
    # New cluster
    cid = f"stk_{uuid.uuid4().hex[:10]}"
    photo["cluster_id"] = cid
    photo["is_stack_winner"] = 1
    clusters.append({
        "id": cid,
        "members": [photo],
        "rep_embedding": emb,
        "rep_time": ts,
        "winner_uuid": photo["uuid"],
    })
    photo["_replaces_winner_uuid"] = None
    return None


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Frontend not found</h1><p>Expected frontend/index.html</p>", status_code=500)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/geocode")
def api_geocode(q: str = Query(..., min_length=1)) -> dict[str, Any]:
    """Search cities/places by name (checks local cached photo places first, then OpenStreetMap Nominatim)."""
    query = q.strip()
    if not query:
        return {"query": "", "results": []}

    results: list[dict[str, Any]] = []

    def _is_near_existing(lat: float, lon: float) -> bool:
        for r in results:
            if abs(r["lat"] - lat) < 0.05 and abs(r["lon"] - lon) < 0.05:
                return True
        return False

    # 1. Local cached photo places (instant & offline)
    try:
        conn = get_conn()
        try:
            rows = conn.execute(
                """
                SELECT place_name, AVG(lat) AS lat, AVG(lon) AS lon, COUNT(*) AS cnt
                FROM photos
                WHERE lat IS NOT NULL AND lon IS NOT NULL AND place_name IS NOT NULL
                  AND LOWER(place_name) LIKE ?
                GROUP BY place_name
                ORDER BY cnt DESC
                LIMIT 4
                """,
                (f"%{query.lower()}%",),
            ).fetchall()
        finally:
            conn.close()
        for r in rows:
            lat, lon = round(float(r["lat"]), 4), round(float(r["lon"]), 4)
            if not _is_near_existing(lat, lon):
                results.append({
                    "label": r["place_name"],
                    "lat": lat,
                    "lon": lon,
                    "source": "library",
                })
    except Exception:
        pass

    # 2. Worldwide city/place search via OpenStreetMap Nominatim (only sends the typed city name)
    try:
        params = urllib.parse.urlencode({
            "q": query,
            "format": "json",
            "limit": 6,
            "addressdetails": 0,
        })
        url = f"https://nominatim.openstreetmap.org/search?{params}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "PhotoBookCurator/0.1 (local macOS app)"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in data if isinstance(data, list) else []:
            try:
                lat = round(float(item["lat"]), 4)
                lon = round(float(item["lon"]), 4)
            except Exception:
                continue
            label = str(item.get("display_name") or "").strip()
            if not label or _is_near_existing(lat, lon):
                continue
            results.append({
                "label": label,
                "lat": lat,
                "lon": lon,
                "source": "osm",
            })
    except Exception:
        pass

    return {"query": query, "results": results[:8]}


@app.get("/api/projects")
def api_list_projects() -> list[dict[str, Any]]:
    return list_projects()


@app.get("/api/years/{year}/trips")
def api_discover_year_trips(
    year: str,
    include_photos_albums: bool = Query(True),
) -> dict[str, Any]:
    if len(year) != 4 or not year.isdigit():
        raise HTTPException(status_code=400, detail="year must be a 4-digit year (e.g. 2026)")
    trips = discover_trips_for_year(
        year,
        default_exports_dir=EXPORTS_DIR,
        include_photos_albums=include_photos_albums,
    )
    return {
        "year": year,
        "count": len(trips),
        "trips": trips,
    }


@app.post("/api/projects")
def api_upsert_project(payload: dict[str, Any]) -> dict[str, Any]:
    if not payload.get("type") or not payload.get("name"):
        raise HTTPException(status_code=400, detail="type and name are required")
    ptype = payload["type"]
    if ptype not in ("trip", "yearly"):
        raise HTTPException(status_code=400, detail="type must be 'trip' or 'yearly'")

    # Generate ID if missing
    if not payload.get("id"):
        if ptype == "trip":
            start = (payload.get("start_date") or "")[:10]
            slug = _slugify(payload.get("name", "trip"))[:40]
            payload["id"] = f"trip:{start}:{slug}:{uuid.uuid4().hex[:6]}"
        else:
            year = (payload.get("start_date") or "")[:4] or str(datetime.now().year)
            payload["id"] = f"yearly:{year}"

    # Normalize name to canonical album/export naming pattern.
    # Trip:   <Trip_Name>_YYYY-MM-DD_YYYY-MM-DD
    # Yearly: Full_Year_YYYY
    payload["name"] = _project_album_name(payload)

    # Compute suggested targets for trips if dates provided
    if ptype == "trip" and payload.get("start_date") and payload.get("end_date"):
        # unique_stacks unknown at creation; use day-based estimate only.
        days = trip_days(payload.get("start_date"), payload.get("end_date"))
        preset = payload.get("pacing_preset", "balanced")
        # rough initial estimate assuming ~60% unique stacks per photo-day * 10? keep conservative
        est_unique = max(10, days * 12)
        rec = recommend_print_target(
            start_date=payload.get("start_date"),
            end_date=payload.get("end_date"),
            unique_stacks=est_unique,
            pacing_preset=preset,
        )
        payload.setdefault("target_min", rec["target_min"])
        payload.setdefault("target_max", rec["target_max"])

    project = upsert_project(payload)
    return project


@app.get("/api/projects/{project_id}")
def api_get_project(project_id: str) -> dict[str, Any]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    # attach counts
    projects = [p for p in list_projects() if p["id"] == project_id]
    return projects[0] if projects else project


@app.patch("/api/projects/{project_id}")
def api_rename_project(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    new_name = str(payload.get("name") or "").strip()
    if not new_name:
        raise HTTPException(status_code=400, detail="name is required")
    updated_data = dict(project)
    updated_data["name"] = new_name
    updated_data["name"] = _project_album_name(updated_data)
    saved = upsert_project(updated_data)
    return {"ok": True, "project": saved}


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str) -> dict[str, Any]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    deleted = delete_project(project_id)
    return {"ok": deleted, "deleted_id": project_id, "name": project.get("name")}


@app.get("/api/projects/{project_id}/photos")
def api_get_project_photos(project_id: str, status: str | None = None) -> list[dict[str, Any]]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    rows = list_project_photos(project_id, status=status)
    # normalize for frontend
    out = []
    for r in rows:
        out.append({
            "uuid": r["photo_uuid"],
            "filename": r.get("filename"),
            "taken_at": r.get("taken_at"),
            "place_name": r.get("place_name"),
            "thumb_url": f"/api/photos/{r['photo_uuid']}/thumb",
            "sharpness": r.get("sharpness"),
            "exposure_score": r.get("exposure_score"),
            "quality_score": r.get("quality_score"),
            "is_blurry": bool(r.get("is_blurry")),
            "is_screenshot": bool(r.get("is_screenshot")),
            "is_favorite": bool(r.get("is_favorite")),
            "is_shared_library": bool(r.get("is_shared_library")),
            "clutter_score": r.get("clutter_score"),
            "clutter_label": r.get("clutter_label"),
            "orientation": r.get("orientation"),
            "width": r.get("width"),
            "height": r.get("height"),
            "cluster_id": r.get("cluster_id"),
            "is_stack_winner": bool(r.get("is_stack_winner")),
            "status": r.get("status"),
            "synced_status": r.get("synced_status"),
            "big_print": bool(r.get("big_print")),
            "source": r.get("source"),
        })
    return out


@app.get("/api/projects/{project_id}/balance")
def api_project_balance(project_id: str) -> dict[str, Any]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    rows = list_project_photos(project_id)
    return yearly_balance_summary(rows)


@app.patch("/api/projects/{project_id}/triage")
def api_triage(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    photo_uuid = payload.get("uuid") or payload.get("photo_uuid")
    status = payload.get("status")
    if not photo_uuid or not status:
        raise HTTPException(status_code=400, detail="uuid and status are required")
    if status not in ("keep", "maybe", "reject", "unreviewed"):
        raise HTTPException(status_code=400, detail="invalid status")
    row = set_project_photo_status(project_id, photo_uuid, status)
    auto_reject = payload.get("auto_reject_losers", True)
    rejected_losers = reject_stack_losers(project_id, photo_uuid) if (auto_reject and status in ("keep", "maybe", "reject")) else []
    return {
        "ok": True,
        "project_id": project_id,
        "photo_uuid": photo_uuid,
        "status": status,
        "row": row,
        "rejected_stack_losers": rejected_losers,
    }


@app.patch("/api/projects/{project_id}/big-print")
def api_set_big_print(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    photo_uuid = payload.get("uuid") or payload.get("photo_uuid")
    if not photo_uuid or "big_print" not in payload:
        raise HTTPException(status_code=400, detail="uuid and big_print are required")
    big_print = bool(payload.get("big_print"))
    row = set_project_photo_big_print(project_id, photo_uuid, big_print)
    return {
        "ok": True,
        "project_id": project_id,
        "photo_uuid": photo_uuid,
        "big_print": big_print,
        "row": row,
    }


@app.post("/api/projects/{project_id}/stack-winner")
def api_stack_winner(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    cluster_id = payload.get("cluster_id")
    winner_uuid = payload.get("winner_uuid") or payload.get("uuid")
    if not cluster_id or not winner_uuid:
        raise HTTPException(status_code=400, detail="cluster_id and winner_uuid are required")
    set_stack_winner(project_id, cluster_id, winner_uuid)
    return {"ok": True, "project_id": project_id, "cluster_id": cluster_id, "winner_uuid": winner_uuid}


@app.post("/api/projects/{project_id}/targets")
def api_update_targets(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    target_min = payload.get("target_min")
    target_max = payload.get("target_max")
    pacing = payload.get("pacing_preset")
    if pacing:
        # update pacing preset too
        project["pacing_preset"] = pacing
        upsert_project(project)
    if target_min is not None or target_max is not None:
        update_project_targets(project_id, target_min, target_max)
    return {"ok": True, "project": get_project(project_id)}


@app.post("/api/projects/{project_id}/sync-photos")
def api_sync_photos(project_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    payload = payload or {}
    status_filter = payload.get("status", "keep")
    album_name = payload.get("album_name") or _project_album_name(project)
    folder_name = payload.get("folder_name") or _project_year(project)
    force = bool(payload.get("force", False))

    # If the album already exists in Photos, only sync newly decided items (preserves manual removals in Photos).
    # If the album does not exist yet (or was deleted in Photos), rebuild it with all kept photos.
    exists = False if force else album_exists(album_name, folder_name=folder_name)
    uuids = get_project_photo_uuids(project_id, status=status_filter, unsynced_only=exists)
    result = sync_album(album_name, uuids, folder_name=folder_name)
    added_uuids = result.get("added_uuids") or []
    if added_uuids:
        mark_project_photos_synced(project_id, added_uuids, status_filter)
    result["project_id"] = project_id
    result["status_filter"] = status_filter
    result["rebuilt"] = not exists
    result["already_synced"] = exists and len(uuids) == 0
    return result


@app.post("/api/projects/{project_id}/export")
def api_export(project_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    payload = payload or {}
    status_filter = payload.get("status", "keep")
    rows = list_project_photos(project_id, status=status_filter)
    uuids = [r["photo_uuid"] for r in rows]
    photo_records = {r["photo_uuid"]: r for r in rows}
    dest_dir = payload.get("dest_dir")
    if not dest_dir:
        dest_dir = str(_project_export_dir(project))
    trip_by_photo_uuid = None
    trip_projects = None
    if project.get("type") == "yearly":
        trip_by_photo_uuid, trip_projects = get_trip_lookup()
        # Also include trips discovered from export folders (<base>/<year>/...) and Apple Photos albums
        # so deleted trip projects still get their trip name on yearly exports.
        year = _project_year(project)
        discovered = discover_trips_for_year(
            year,
            default_exports_dir=EXPORTS_DIR,
            include_photos_albums=True,
            include_album_photo_uuids=True,
        )
        known_ids = {t.get("id") for t in trip_projects}
        known_keys = {
            ((t.get("start_date") or "")[:10], (t.get("end_date") or "")[:10], (t.get("name") or "").lower())
            for t in trip_projects
        }
        extra_trips: list[dict[str, Any]] = []
        for dt_entry in discovered:
            synth_trip = {
                "id": dt_entry.get("project_id") or f"discovered:{dt_entry['name']}",
                "type": "trip",
                "name": dt_entry["name"],
                "start_date": dt_entry["start_date"],
                "end_date": dt_entry["end_date"],
            }
            for album_uid in dt_entry.get("album_photo_uuids") or []:
                trip_by_photo_uuid.setdefault(album_uid, synth_trip)
            key = (dt_entry["start_date"], dt_entry["end_date"], dt_entry["name"].lower())
            if synth_trip["id"] not in known_ids and key not in known_keys:
                extra_trips.append(synth_trip)
                known_keys.add(key)
        if extra_trips:
            trip_projects = list(trip_projects) + extra_trips
            trip_projects.sort(
                key=lambda t: (
                    (datetime.fromisoformat(t["end_date"][:10]) - datetime.fromisoformat(t["start_date"][:10])).days
                    if t.get("start_date") and t.get("end_date")
                    else 999999
                )
            )
    result = export_photos_to_folder(
        uuids,
        dest_dir,
        project=project,
        photo_records=photo_records,
        trip_by_photo_uuid=trip_by_photo_uuid,
        trip_projects=trip_projects,
    )
    big_print_uuids = [r["photo_uuid"] for r in rows if r.get("big_print")]
    if big_print_uuids:
        big_dir = str(Path(dest_dir) / "big_prints")
        big_res = export_photos_to_folder(
            big_print_uuids,
            big_dir,
            project=project,
            photo_records=photo_records,
            trip_by_photo_uuid=trip_by_photo_uuid,
            trip_projects=trip_projects,
        )
        result["big_print_copied"] = int(big_res.get("copied") or 0)
        result["big_print_dir"] = big_dir
    else:
        result["big_print_copied"] = 0
    result["project_id"] = project_id
    result["status_filter"] = status_filter
    result["album_name"] = _project_album_name(project)
    result["folder_structure"] = "exports/<year>/<album_name>/ (same name as Photos album)"
    return result


@app.get("/api/photos/{photo_uuid}/thumb")
def api_photo_thumb(photo_uuid: str) -> FileResponse:
    thumb = ensure_thumb_path(photo_uuid)
    if not thumb.exists():
        # Try to generate on demand
        path = export_thumbnail(photo_uuid)
        if not path or not Path(path).exists():
            raise HTTPException(status_code=404, detail="Thumbnail not available")
        thumb = Path(path)
    return FileResponse(str(thumb), media_type="image/jpeg")


@app.get("/api/photos/{photo_uuid}/preview")
def api_photo_preview(photo_uuid: str) -> FileResponse:
    preview = ensure_preview_path(photo_uuid)
    if not preview.exists():
        path = export_preview(photo_uuid)
        if path and Path(path).exists():
            preview = Path(path)
        else:
            # Graceful fallback to cached thumbnail if original isn't locally available
            thumb = ensure_thumb_path(photo_uuid)
            if not thumb.exists():
                tpath = export_thumbnail(photo_uuid)
                if not tpath or not Path(tpath).exists():
                    raise HTTPException(status_code=404, detail="Preview not available")
                thumb = Path(tpath)
            return FileResponse(str(thumb), media_type="image/jpeg")
    return FileResponse(str(preview), media_type="image/jpeg")


@app.get("/api/scan-stream")
def api_scan_stream(
    project_id: str = Query(...),
    include_missing_gps: bool = Query(True),
    exclude_home: bool = Query(False),
    travel_buffer_days: int = Query(1),
    home_lat: float | None = Query(None),
    home_lon: float | None = Query(None),
    home_radius_km: float | None = Query(None),
    resume: bool = Query(True),
):
    project = get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    scope = _parse_scope_from_project(project, {
        "include_missing_gps": include_missing_gps,
        "exclude_home": exclude_home,
        "travel_buffer_days": travel_buffer_days,
        "home_lat": home_lat,
        "home_lon": home_lon,
        "home_radius_km": home_radius_km,
    })

    def generate() -> Generator[str, None, None]:
        try:
            yield _sse({"type": "status", "message": "Querying Apple Photos library...", "project_id": project_id})
            active_uuids: set[str] = set()
            candidates = query_photos(scope, active_uuids_out=active_uuids)
            if active_uuids:
                stale = [u for u in list_cached_photo_uuids() if u not in active_uuids]
                if stale:
                    delete_photos_by_uuids(stale)
            total = len(candidates)
            if project.get("type") == "yearly" and scope.exclude_date_ranges:
                yield _sse({"type": "status", "message": f"Found {total} photos in scope (excluding {len(scope.exclude_date_ranges)} trip date range(s) from projects, exports & Photos)", "total": total})
            else:
                yield _sse({"type": "status", "message": f"Found {total} photos in scope", "total": total})

            # Preload existing analyzed rows for caching.
            conn = get_conn()
            try:
                existing_rows = conn.execute("SELECT * FROM photos").fetchall()
                existing = {r["uuid"]: dict(r) for r in existing_rows}
                pp_rows = conn.execute(
                    "SELECT photo_uuid, status, is_stack_winner, source, COALESCE(big_print, 0) AS big_print FROM project_photos WHERE project_id = ?",
                    (project_id,),
                ).fetchall()
                existing_project_photos = {r["photo_uuid"]: dict(r) for r in pp_rows}
            finally:
                conn.close()

            clusters: list[dict[str, Any]] = []
            clusters_by_id: dict[str, dict[str, Any]] = {}

            def _seed_cluster_from_row(row: dict[str, Any], pp: dict[str, Any] | None = None) -> None:
                cid = row.get("cluster_id")
                if not cid or cid in clusters_by_id:
                    # still count winner if known
                    if cid and pp and pp.get("is_stack_winner"):
                        clusters_by_id.setdefault(cid, {"id": cid, "members": [], "rep_embedding": None, "rep_time": None, "winner_uuid": row.get("uuid")})
                    return
                emb = _load_embedding_for_photo(row)
                ts = _parse_iso(row.get("taken_at"))
                cluster = {
                    "id": cid,
                    "members": [{"uuid": row.get("uuid"), "taken_at": row.get("taken_at"), "quality_score": row.get("quality_score"), "sharpness": row.get("sharpness"), "embedding_vec": emb}],
                    "rep_embedding": emb,
                    "rep_time": ts,
                    "winner_uuid": row.get("uuid") if (pp or {}).get("is_stack_winner") else None,
                }
                clusters.append(cluster)
                clusters_by_id[cid] = cluster

            # Seed clusters from photos already assigned to this project so resume/dedup stays stable.
            candidate_uuids = {c["uuid"] for c in candidates}
            for puuid, pp in existing_project_photos.items():
                row = existing.get(puuid)
                if row:
                    _seed_cluster_from_row(row, pp)
            # also seed from any analyzed candidate photo that already has a cluster (even if not in project_photos)
            for item in candidates:
                row = existing.get(item["uuid"])
                if row and row.get("cluster_id") and row.get("embedding"):
                    _seed_cluster_from_row(row, existing_project_photos.get(item["uuid"]))

            done = 0
            kept_unique_stacks = set()
            # count existing winners for recommendation
            for puuid, pp in existing_project_photos.items():
                if pp.get("is_stack_winner"):
                    row = existing.get(puuid) or {}
                    if row.get("cluster_id"):
                        kept_unique_stacks.add(row.get("cluster_id"))
                    else:
                        kept_unique_stacks.add(f"photo:{puuid}")
            embedder = None
            embedder_error = None

            for item in candidates:
                photo_uuid = item["uuid"]
                existing_pp = existing_project_photos.get(photo_uuid)
                if resume and existing_pp:
                    done += 1
                    # Skip already-scanned project photos (resume). Emit occasional progress so UI doesn't look frozen.
                    if done == total or done % 25 == 0:
                        yield _sse({"type": "status", "message": f"Resuming scan... skipped {done}/{total} already-scanned photos", "progress": {"done": done, "total": total}})
                    continue
                cached = existing.get(photo_uuid)
                thumb_path = None
                analysis: dict[str, Any] = {}

                # Ensure thumbnail (needed for analysis and UI)
                thumb_path = export_thumbnail(photo_uuid)
                if not thumb_path:
                    # Still emit a placeholder event so UI can show progress
                    done += 1
                    yield _sse({
                        "type": "photo_error",
                        "uuid": photo_uuid,
                        "filename": item.get("filename"),
                        "message": "Could not generate thumbnail (missing or cloud-only asset not available)",
                        "progress": {"done": done, "total": total},
                    })
                    continue

                # Use cached analysis when available
                if cached and cached.get("analyzed_at"):
                    analysis = {
                        "sharpness": cached.get("sharpness"),
                        "exposure_score": cached.get("exposure_score"),
                        "quality_score": cached.get("quality_score"),
                        "is_blurry": bool(cached.get("is_blurry")),
                        "width": cached.get("width") or item.get("width"),
                        "height": cached.get("height") or item.get("height"),
                        "orientation": cached.get("orientation") or item.get("orientation"),
                    }
                    embedding_vec = _load_embedding_for_photo(cached)
                else:
                    try:
                        analysis = analyze_photo_file(thumb_path)
                    except Exception as e:
                        analysis = {
                            "sharpness": None,
                            "exposure_score": None,
                            "quality_score": 0.0,
                            "is_blurry": False,
                            "width": item.get("width"),
                            "height": item.get("height"),
                            "orientation": item.get("orientation"),
                        }
                    # Embedding
                    embedding_vec = None
                    try:
                        if embedder is None:
                            embedder = get_embedder()
                        embedding_vec = embedder.embed_image(thumb_path)
                    except Exception as e:
                        embedder_error = str(e)
                        embedding_vec = None

                photo_record: dict[str, Any] = {
                    **item,
                    **analysis,
                    # Always keep real Apple Photos full-res dimensions rather than 400px thumbnail size
                    "width": item.get("width") or analysis.get("width"),
                    "height": item.get("height") or analysis.get("height"),
                    "thumb_path": thumb_path,
                    "analyzed_at": utc_now(),
                }
                if embedding_vec is not None:
                    photo_record["embedding"] = ClipEmbedder.to_blob(embedding_vec)
                    photo_record["embedding_vec"] = embedding_vec
                else:
                    # preserve existing embedding blob if any
                    if cached and cached.get("embedding"):
                        photo_record["embedding"] = cached.get("embedding")
                        photo_record["embedding_vec"] = _load_embedding_for_photo(cached)

                # Incremental clustering
                replaces = _cluster_incremental(photo_record, clusters)

                # Persist photo
                upsert_photo(photo_record)

                # Assign to project (preserve existing status on conflict in DB; also preserve in emitted payload)
                source = "scan"
                if project.get("type") == "yearly":
                    # Mark as in_between by default; trip_highlight seeding can be layered later.
                    source = "in_between"
                existing_status = (existing_pp or {}).get("status") or "unreviewed"
                assign_project_photo(
                    project_id,
                    photo_uuid,
                    status=existing_status,
                    source=source,
                    is_stack_winner=int(photo_record.get("is_stack_winner") or 0),
                )
                photo_record["status"] = existing_status
                photo_record["big_print"] = bool((existing_pp or {}).get("big_print"))

                if photo_record.get("is_stack_winner"):
                    kept_unique_stacks.add(photo_record.get("cluster_id"))

                done += 1
                payload = _photo_payload(
                    photo_record,
                    project_id,
                    progress_done=done,
                    progress_total=total,
                    replaces_winner_uuid=photo_record.get("_replaces_winner_uuid"),
                )
                # include current recommendation (updates as unique stacks become known)
                if project.get("type") == "trip":
                    rec = recommend_print_target(
                        start_date=project.get("start_date"),
                        end_date=project.get("end_date"),
                        unique_stacks=len(kept_unique_stacks),
                        pacing_preset=project.get("pacing_preset") or "balanced",
                    )
                    payload["recommendation"] = rec
                yield _sse(payload)

            # Final recommendation/update
            if project.get("type") == "trip":
                rec = recommend_print_target(
                    start_date=project.get("start_date"),
                    end_date=project.get("end_date"),
                    unique_stacks=len(kept_unique_stacks),
                    pacing_preset=project.get("pacing_preset") or "balanced",
                )
                # Persist targets if not manually overridden
                if not project.get("target_override"):
                    update_project_targets(project_id, rec["target_min"], rec["target_max"])
                yield _sse({"type": "complete", "project_id": project_id, "total": total, "analyzed": done, "recommendation": rec, "embedder_error": embedder_error})
            else:
                yield _sse({"type": "complete", "project_id": project_id, "total": total, "analyzed": done, "embedder_error": embedder_error})

        except Exception as e:
            yield _sse({"type": "error", "message": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    })


@app.get("/api/export-location")
def api_get_export_location() -> dict[str, Any]:
    return {"base_dir": get_setting("export_base_dir"), "default_dir": str(EXPORTS_DIR)}


@app.post("/api/export-location/pick")
def api_pick_export_location() -> dict[str, Any]:
    """Open a native macOS Finder folder picker and save the chosen base for future exports."""
    script = """
tell application "Finder"
    activate
    set chosenFolder to choose folder with prompt "Choose base folder for photo book exports"
    return POSIX path of chosenFolder
end tell
"""
    proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr.strip() or proc.stdout.strip())
        if "cancel" in err.lower() or "-128" in err:
            return {"cancelled": True, "base_dir": get_setting("export_base_dir")}
        raise HTTPException(status_code=500, detail=f"Folder picker failed: {err}")
    chosen = proc.stdout.strip().rstrip("/")
    if not chosen:
        return {"cancelled": True, "base_dir": get_setting("export_base_dir")}
    set_setting("export_base_dir", chosen)
    return {"cancelled": False, "base_dir": chosen}


@app.delete("/api/export-location")
def api_reset_export_location() -> dict[str, Any]:
    set_setting("export_base_dir", None)
    return {"base_dir": None, "default_dir": str(EXPORTS_DIR)}


# ---------- Declutter mode (separate from photo book projects) ----------

DECLUTTER_ALBUM_NAME = "Curator - To Delete"
DECLUTTER_LATER_ALBUM_NAME = "Curator - Save for Later"


def _declutter_photo_payload(row: dict[str, Any]) -> dict[str, Any]:
    uid = row.get("uuid") or row.get("photo_uuid")
    return {
        "uuid": uid,
        "filename": row.get("filename"),
        "taken_at": row.get("taken_at"),
        "place_name": row.get("place_name"),
        "thumb_url": f"/api/photos/{uid}/thumb",
        "sharpness": row.get("sharpness"),
        "exposure_score": row.get("exposure_score"),
        "quality_score": row.get("quality_score"),
        "is_blurry": bool(row.get("is_blurry")),
        "is_screenshot": bool(row.get("is_screenshot")),
        "is_favorite": bool(row.get("is_favorite")),
        "is_shared_library": bool(row.get("is_shared_library")),
        "clutter_score": row.get("clutter_score"),
        "clutter_label": row.get("clutter_label") or ("screenshot" if row.get("is_screenshot") else "photo"),
        "cluster_id": row.get("cluster_id"),
        "is_stack_winner": bool(row.get("is_stack_winner", True)),
        "stack_size": int(row.get("stack_size") or 1),
        "orientation": row.get("orientation"),
        "width": row.get("width"),
        "height": row.get("height"),
        "status": row.get("status") or "unreviewed",
    }


def _declutter_pending_counts() -> dict[str, int]:
    pending_trash = len(get_declutter_trash_uuids(unsynced_only=True))
    pending_later = len(get_declutter_later_uuids(unsynced_only=True))
    return {
        "total_staged_all": pending_trash,
        "total_later_all": pending_later,
        "pending_sync_all": pending_trash + pending_later,
    }


@app.get("/api/declutter/year-summary")
def api_declutter_year_summary(year: str = Query(...)) -> dict[str, Any]:
    if len(year) != 4 or not year.isdigit():
        raise HTTPException(status_code=400, detail="year must be a 4-digit year")
    summary = get_declutter_year_summary(year)
    return {
        "year": year,
        "months": summary["months"],
        "weeks": summary["weeks"],
        "scanned_ranges": summary["scanned_ranges"],
    }


@app.get("/api/declutter/photos")
def api_declutter_photos(
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
    library: str = Query("both"),
    include_favorites: bool = Query(False),
) -> dict[str, Any]:
    rows = list_declutter_photos(
        start_date=start_date,
        end_date=end_date,
        library_filter=library,
        exclude_favorites=not include_favorites,
    )
    return {
        "photos": [_declutter_photo_payload(r) for r in rows],
        **_declutter_pending_counts(),
        "album_name": DECLUTTER_ALBUM_NAME,
        "later_album_name": DECLUTTER_LATER_ALBUM_NAME,
    }


@app.patch("/api/declutter/triage")
def api_declutter_triage(payload: dict[str, Any]) -> dict[str, Any]:
    photo_uuid = payload.get("uuid") or payload.get("photo_uuid")
    status = payload.get("status")
    if not photo_uuid or not status:
        raise HTTPException(status_code=400, detail="uuid and status are required")
    if status not in ("keep", "trash", "later", "unreviewed"):
        raise HTTPException(status_code=400, detail="status must be keep, trash, later, or unreviewed")
    row = set_declutter_status(photo_uuid, status)
    auto_trash = payload.get("auto_reject_losers", True)
    trashed_losers = trash_declutter_stack_losers(photo_uuid) if (auto_trash and status in ("keep", "later", "trash")) else []
    return {
        "ok": True,
        "photo_uuid": photo_uuid,
        "status": status,
        "row": row,
        "trashed_stack_losers": trashed_losers,
        **_declutter_pending_counts(),
    }


@app.post("/api/declutter/stack-winner")
def api_declutter_stack_winner(payload: dict[str, Any]) -> dict[str, Any]:
    cluster_id = payload.get("cluster_id")
    winner_uuid = payload.get("winner_uuid") or payload.get("uuid")
    if not cluster_id or not winner_uuid:
        raise HTTPException(status_code=400, detail="cluster_id and winner_uuid are required")
    trashed_losers = set_declutter_stack_winner(cluster_id, winner_uuid)
    return {
        "ok": True,
        "cluster_id": cluster_id,
        "winner_uuid": winner_uuid,
        "trashed_stack_losers": trashed_losers,
        **_declutter_pending_counts(),
    }


@app.post("/api/declutter/bulk-triage")
def api_declutter_bulk_triage(payload: dict[str, Any]) -> dict[str, Any]:
    uuids = payload.get("uuids") or []
    status = payload.get("status")
    if not isinstance(uuids, list) or not status:
        raise HTTPException(status_code=400, detail="uuids (list) and status are required")
    if status not in ("keep", "trash", "later", "unreviewed"):
        raise HTTPException(status_code=400, detail="status must be keep, trash, later, or unreviewed")
    clean_uuids = [str(u) for u in uuids if u]
    updated = bulk_set_declutter_status(clean_uuids, status)
    return {
        "ok": True,
        "updated": updated,
        "status": status,
        **_declutter_pending_counts(),
    }


@app.post("/api/photos/prune-deleted")
def api_prune_deleted_photos() -> dict[str, Any]:
    """Sync deletions and manual album removals from Apple Photos back into local cache & Declutter."""
    cached = list_cached_photo_uuids()
    if not cached:
        return {
            "ok": True,
            "removed": 0,
            "rescued_from_trash": 0,
            "resolved_from_later": 0,
            "remaining": 0,
            "total_staged_all": 0,
            "total_later_all": 0,
            "pending_sync_all": 0,
        }
    active, album_members = get_active_photo_uuids(
        album_names_to_inspect=[DECLUTTER_ALBUM_NAME, DECLUTTER_LATER_ALBUM_NAME]
    )
    stale = [u for u in cached if u not in active]
    removed = delete_photos_by_uuids(stale) if stale else 0
    reconciled = reconcile_removed_from_declutter_albums(
        trash_album_uuids=album_members.get(DECLUTTER_ALBUM_NAME, set()),
        later_album_uuids=album_members.get(DECLUTTER_LATER_ALBUM_NAME, set()),
    )
    return {
        "ok": True,
        "removed": removed,
        "rescued_from_trash": reconciled["rescued_from_trash"],
        "resolved_from_later": reconciled["resolved_from_later"],
        "remaining": max(0, len(cached) - removed),
        **_declutter_pending_counts(),
    }


@app.post("/api/declutter/sync-photos")
def api_declutter_sync_photos(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Stage unsynced declutter trash and/or save-for-later photos into personal Apple Photos albums. Never touches videos."""
    payload = payload or {}
    target = str(payload.get("target") or "both").strip().lower()
    if target not in ("both", "trash", "later"):
        raise HTTPException(status_code=400, detail="target must be 'both', 'trash', or 'later'")
    scope_mode = payload.get("scope", "all")
    start_date = payload.get("start_date") if scope_mode == "timeframe" else None
    end_date = payload.get("end_date") if scope_mode == "timeframe" else None
    library = payload.get("library", "both") if scope_mode == "timeframe" else "both"
    unsynced_only = bool(payload.get("unsynced_only", True))

    trash_album = str(payload.get("trash_album_name") or payload.get("album_name") or DECLUTTER_ALBUM_NAME).strip() or DECLUTTER_ALBUM_NAME
    later_album = str(payload.get("later_album_name") or DECLUTTER_LATER_ALBUM_NAME).strip() or DECLUTTER_LATER_ALBUM_NAME

    if target == "trash":
        uuids = get_declutter_trash_uuids(start_date=start_date, end_date=end_date, library_filter=library, unsynced_only=unsynced_only)
        result = sync_album(trash_album, uuids, folder_name=None, verify_not_movie=True)
        added_uuids = result.get("added_uuids") or []
        if added_uuids:
            mark_declutter_synced(added_uuids, "trash")
        result["scope"] = scope_mode
        result["target"] = target
        result.update(_declutter_pending_counts())
        return result

    if target == "later":
        uuids = get_declutter_later_uuids(start_date=start_date, end_date=end_date, library_filter=library, unsynced_only=unsynced_only)
        result = sync_album(later_album, uuids, folder_name=None, verify_not_movie=True)
        added_uuids = result.get("added_uuids") or []
        if added_uuids:
            mark_declutter_synced(added_uuids, "later")
        result["scope"] = scope_mode
        result["target"] = target
        result.update(_declutter_pending_counts())
        return result

    # target == "both": sync both albums in one request
    trash_uuids = get_declutter_trash_uuids(start_date=start_date, end_date=end_date, library_filter=library, unsynced_only=unsynced_only)
    later_uuids = get_declutter_later_uuids(start_date=start_date, end_date=end_date, library_filter=library, unsynced_only=unsynced_only)
    trash_res = sync_album(trash_album, trash_uuids, folder_name=None, verify_not_movie=True)
    later_res = sync_album(later_album, later_uuids, folder_name=None, verify_not_movie=True)
    if trash_res.get("added_uuids"):
        mark_declutter_synced(trash_res["added_uuids"], "trash")
    if later_res.get("added_uuids"):
        mark_declutter_synced(later_res["added_uuids"], "later")
    skipped_movies = int(trash_res.get("skipped_movies") or 0) + int(later_res.get("skipped_movies") or 0)
    skipped_unavailable = int(trash_res.get("skipped_unavailable") or 0) + int(later_res.get("skipped_unavailable") or 0)
    not_found = len(trash_res.get("not_found_uuids") or []) + len(later_res.get("not_found_uuids") or [])
    return {
        "ok": True,
        "scope": scope_mode,
        "target": "both",
        "trash": trash_res,
        "later": later_res,
        "trash_added": int(trash_res.get("added_reported") or 0),
        "later_added": int(later_res.get("added_reported") or 0),
        "trash_album": trash_album,
        "later_album": later_album,
        "skipped_movies": skipped_movies,
        "skipped_unavailable": skipped_unavailable,
        "not_found": not_found,
        **_declutter_pending_counts(),
    }


@app.get("/api/declutter/scan-stream")
def api_declutter_scan_stream(
    start_date: str = Query(...),
    end_date: str = Query(...),
    library: str = Query("both"),
    include_favorites: bool = Query(False),
):
    """Stream still-photo clutter analysis for a timeframe (never touches videos; skips Favorites by default)."""
    scope = ScopeConfig(
        start_date=start_date,
        end_date=end_date,
        library_filter=library,
        exclude_favorites=not include_favorites,
    )

    def generate() -> Generator[str, None, None]:
        try:
            yield _sse({
                "type": "status",
                "message": f"Scanning still photos ({start_date} to {end_date}) — videos excluded...",
            })
            active_uuids: set[str] = set()
            candidates = query_photos(scope, active_uuids_out=active_uuids)
            pruned_count = 0
            if active_uuids:
                stale = [u for u in list_cached_photo_uuids() if u not in active_uuids]
                if stale:
                    pruned_count = delete_photos_by_uuids(stale)
            total = len(candidates)
            msg = f"Found {total} still photo(s) in {start_date} to {end_date}"
            if pruned_count:
                msg += f" (pruned {pruned_count} deleted from Apple Photos)"
            yield _sse({
                "type": "status",
                "message": msg,
                "total": total,
                "pruned": pruned_count,
            })

            conn = get_conn()
            try:
                existing_rows = conn.execute("SELECT * FROM photos").fetchall()
                existing = {r["uuid"]: dict(r) for r in existing_rows}
                dd_rows = conn.execute("SELECT photo_uuid, status, is_stack_winner FROM declutter_decisions").fetchall()
                existing_decisions = {r["photo_uuid"]: dict(r) for r in dd_rows}
            finally:
                conn.close()

            clusters: list[dict[str, Any]] = []
            clusters_by_id: dict[str, dict[str, Any]] = {}

            def _seed_declutter_cluster(row: dict[str, Any]) -> None:
                cid = row.get("cluster_id")
                if not cid:
                    return
                emb = _load_embedding_for_photo(row)
                ts = _parse_iso(row.get("taken_at"))
                member = {
                    "uuid": row.get("uuid"),
                    "taken_at": row.get("taken_at"),
                    "quality_score": row.get("quality_score"),
                    "sharpness": row.get("sharpness"),
                    "embedding_vec": emb,
                }
                if cid in clusters_by_id:
                    c = clusters_by_id[cid]
                    if not any(m["uuid"] == member["uuid"] for m in c["members"]):
                        c["members"].append(member)
                    return
                cluster = {
                    "id": cid,
                    "members": [member],
                    "rep_embedding": emb,
                    "rep_time": ts,
                    "winner_uuid": row.get("uuid"),
                }
                clusters.append(cluster)
                clusters_by_id[cid] = cluster

            # Seed clusters from already-clustered candidate photos so duplicate stacks stay stable
            for item in candidates:
                row = existing.get(item["uuid"])
                if row and row.get("cluster_id") and row.get("embedding"):
                    _seed_declutter_cluster(row)

            done = 0
            embedder = None
            embedder_error = None

            for item in candidates:
                photo_uuid = item["uuid"]
                cached = existing.get(photo_uuid)
                thumb_path = export_thumbnail(photo_uuid)
                if not thumb_path:
                    done += 1
                    yield _sse({
                        "type": "photo_error",
                        "uuid": photo_uuid,
                        "filename": item.get("filename"),
                        "message": "Thumbnail not available (cloud-only asset)",
                        "progress": {"done": done, "total": total},
                    })
                    continue

                if cached and cached.get("analyzed_at"):
                    analysis = {
                        "sharpness": cached.get("sharpness"),
                        "exposure_score": cached.get("exposure_score"),
                        "quality_score": cached.get("quality_score"),
                        "is_blurry": bool(cached.get("is_blurry")),
                        "width": cached.get("width") or item.get("width"),
                        "height": cached.get("height") or item.get("height"),
                        "orientation": cached.get("orientation") or item.get("orientation"),
                    }
                    embedding_vec = _load_embedding_for_photo(cached)
                else:
                    try:
                        analysis = analyze_photo_file(thumb_path)
                    except Exception:
                        analysis = {
                            "sharpness": None,
                            "exposure_score": None,
                            "quality_score": 0.0,
                            "is_blurry": False,
                            "width": item.get("width"),
                            "height": item.get("height"),
                            "orientation": item.get("orientation"),
                        }
                    embedding_vec = None
                    try:
                        if embedder is None:
                            embedder = get_embedder()
                        embedding_vec = embedder.embed_image(thumb_path)
                    except Exception as e:
                        embedder_error = str(e)
                        embedding_vec = None

                is_ss = bool(item.get("is_screenshot"))
                is_blur = bool(analysis.get("is_blurry"))
                if cached and cached.get("clutter_score") is not None and not is_ss:
                    clutter = {
                        "clutter_score": cached.get("clutter_score"),
                        "clutter_label": cached.get("clutter_label") or "photo",
                    }
                else:
                    try:
                        if is_ss:
                            clutter = {"clutter_score": 96.0, "clutter_label": "screenshot"}
                        else:
                            if embedder is None:
                                embedder = get_embedder()
                            if embedding_vec is None:
                                embedding_vec = embedder.embed_image(thumb_path)
                            clutter = embedder.score_clutter(
                                embedding_vec,
                                is_screenshot=is_ss,
                                is_blurry=is_blur,
                            )
                    except Exception as e:
                        embedder_error = str(e)
                        clutter = {
                            "clutter_score": 68.0 if is_blur else 15.0,
                            "clutter_label": "blurry" if is_blur else "photo",
                        }

                # Ensure screenshots still have an embedding for near-duplicate clustering
                if embedding_vec is None and not (cached and cached.get("embedding")):
                    try:
                        if embedder is None:
                            embedder = get_embedder()
                        embedding_vec = embedder.embed_image(thumb_path)
                    except Exception as e:
                        embedder_error = str(e)

                photo_record: dict[str, Any] = {
                    **item,
                    **analysis,
                    **clutter,
                    # Always keep real Apple Photos full-res dimensions rather than 400px thumbnail size
                    "width": item.get("width") or analysis.get("width"),
                    "height": item.get("height") or analysis.get("height"),
                    "thumb_path": thumb_path,
                    "analyzed_at": (cached or {}).get("analyzed_at") or utc_now(),
                }
                if embedding_vec is not None:
                    photo_record["embedding"] = ClipEmbedder.to_blob(embedding_vec)
                    photo_record["embedding_vec"] = embedding_vec
                elif cached and cached.get("embedding"):
                    photo_record["embedding"] = cached.get("embedding")
                    photo_record["embedding_vec"] = _load_embedding_for_photo(cached)

                # Reuse existing cluster_id if already seeded, otherwise run incremental duplicate clustering
                replaces_winner = None
                if cached and cached.get("cluster_id") and cached["cluster_id"] in clusters_by_id:
                    cid = cached["cluster_id"]
                    c = clusters_by_id[cid]
                    photo_record["cluster_id"] = cid
                    winner = max(c["members"], key=lambda p: (p.get("quality_score") or 0.0, p.get("sharpness") or 0.0))
                    c["winner_uuid"] = winner["uuid"]
                    photo_record["is_stack_winner"] = 1 if photo_uuid == winner["uuid"] else 0
                    photo_record["stack_size"] = len(c["members"])
                else:
                    replaces_winner = _cluster_incremental(photo_record, clusters)
                    cid = photo_record.get("cluster_id")
                    if cid and cid not in clusters_by_id:
                        clusters_by_id[cid] = clusters[-1]
                    photo_record["stack_size"] = len(clusters_by_id[cid]["members"]) if cid in clusters_by_id else 1

                # Respect explicit manual winner override from declutter_decisions if present
                dd_row = existing_decisions.get(photo_uuid) or {}
                if dd_row.get("is_stack_winner") == 1:
                    photo_record["is_stack_winner"] = 1

                upsert_photo(photo_record)
                photo_record["status"] = dd_row.get("status") or "unreviewed"

                done += 1
                payload = _declutter_photo_payload(photo_record)
                payload["type"] = "declutter_photo"
                payload["replaces_winner_uuid"] = replaces_winner
                payload["progress"] = {"done": done, "total": total}
                yield _sse(payload)

            record_declutter_scanned_range(start_date, end_date)
            yield _sse({
                "type": "complete",
                "total": total,
                "analyzed": done,
                "embedder_error": embedder_error,
                **_declutter_pending_counts(),
            })
        except Exception as e:
            yield _sse({"type": "error", "message": str(e)})

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    })


# Convenience: serve frontend assets if any are added later
@app.get("/assets/{path:path}")
def assets(path: str):
    file_path = FRONTEND_DIR / path
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(str(file_path))
