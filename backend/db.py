from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

APP_DIR = Path.home() / ".photo_curator"
DB_PATH = APP_DIR / "cache.sqlite"
THUMB_DIR = APP_DIR / "thumbnails"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_app_dirs() -> None:
    APP_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)


def get_conn() -> sqlite3.Connection:
    ensure_app_dirs()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def db_session() -> Iterator[sqlite3.Connection]:
    conn = get_conn()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with db_session() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS photos (
                uuid            TEXT PRIMARY KEY,
                filename        TEXT NOT NULL,
                taken_at        TEXT,
                lat             REAL,
                lon             REAL,
                place_name      TEXT,
                width           INTEGER,
                height          INTEGER,
                orientation     TEXT,
                sharpness       REAL,
                exposure_score  REAL,
                quality_score   REAL,
                is_blurry       INTEGER DEFAULT 0,
                is_screenshot   INTEGER DEFAULT 0,
                is_favorite     INTEGER DEFAULT 0,
                is_shared_library INTEGER DEFAULT 0,
                clutter_score   REAL,
                clutter_label   TEXT,
                embedding       BLOB,
                cluster_id      TEXT,
                thumb_path      TEXT,
                analyzed_at     TEXT
            );

            CREATE TABLE IF NOT EXISTS projects (
                id              TEXT PRIMARY KEY,
                type            TEXT NOT NULL,
                name            TEXT NOT NULL,
                start_date      TEXT,
                end_date        TEXT,
                center_lat      REAL,
                center_lon      REAL,
                radius_km       REAL,
                pacing_preset   TEXT DEFAULT 'balanced',
                target_min      INTEGER,
                target_max      INTEGER,
                target_override INTEGER
            );

            CREATE TABLE IF NOT EXISTS project_photos (
                project_id      TEXT NOT NULL,
                photo_uuid      TEXT NOT NULL,
                status          TEXT NOT NULL,
                is_stack_winner INTEGER DEFAULT 0,
                source          TEXT,
                updated_at      TEXT,
                PRIMARY KEY (project_id, photo_uuid),
                FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
                FOREIGN KEY (photo_uuid) REFERENCES photos(uuid) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS declutter_decisions (
                photo_uuid      TEXT PRIMARY KEY,
                status          TEXT NOT NULL,
                updated_at      TEXT,
                FOREIGN KEY (photo_uuid) REFERENCES photos(uuid) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS declutter_scanned_ranges (
                start_date      TEXT NOT NULL,
                end_date        TEXT NOT NULL,
                scanned_at      TEXT,
                PRIMARY KEY (start_date, end_date)
            );

            CREATE TABLE IF NOT EXISTS settings (
                key             TEXT PRIMARY KEY,
                value           TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_photos_taken_at ON photos(taken_at);
            CREATE INDEX IF NOT EXISTS idx_photos_cluster_id ON photos(cluster_id);
            CREATE INDEX IF NOT EXISTS idx_project_photos_project ON project_photos(project_id);
            CREATE INDEX IF NOT EXISTS idx_project_photos_status ON project_photos(project_id, status);
            CREATE INDEX IF NOT EXISTS idx_declutter_status ON declutter_decisions(status);
            """
        )
        # Lightweight migration for existing databases missing new photo columns
        existing_cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(photos)").fetchall()
        }
        migrations = [
            ("is_screenshot", "INTEGER DEFAULT 0"),
            ("is_favorite", "INTEGER DEFAULT 0"),
            ("is_shared_library", "INTEGER DEFAULT 0"),
            ("clutter_score", "REAL"),
            ("clutter_label", "TEXT"),
        ]
        for col, col_def in migrations:
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE photos ADD COLUMN {col} {col_def}")
        dd_cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(declutter_decisions)").fetchall()
        }
        if "is_stack_winner" not in dd_cols:
            conn.execute("ALTER TABLE declutter_decisions ADD COLUMN is_stack_winner INTEGER")
        if "synced_status" not in dd_cols:
            conn.execute("ALTER TABLE declutter_decisions ADD COLUMN synced_status TEXT")
        pp_cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(project_photos)").fetchall()
        }
        if "synced_status" not in pp_cols:
            conn.execute("ALTER TABLE project_photos ADD COLUMN synced_status TEXT")
        if "big_print" not in pp_cols:
            conn.execute("ALTER TABLE project_photos ADD COLUMN big_print INTEGER DEFAULT 0")


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {k: row[k] for k in row.keys()}


def upsert_project(data: dict[str, Any]) -> dict[str, Any]:
    now = utc_now()
    fields = {
        "id": data["id"],
        "type": data["type"],
        "name": data["name"],
        "start_date": data.get("start_date"),
        "end_date": data.get("end_date"),
        "center_lat": data.get("center_lat"),
        "center_lon": data.get("center_lon"),
        "radius_km": data.get("radius_km"),
        "pacing_preset": data.get("pacing_preset", "balanced"),
        "target_min": data.get("target_min"),
        "target_max": data.get("target_max"),
        "target_override": data.get("target_override"),
    }
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO projects (id, type, name, start_date, end_date, center_lat, center_lon, radius_km,
                                  pacing_preset, target_min, target_max, target_override)
            VALUES (:id, :type, :name, :start_date, :end_date, :center_lat, :center_lon, :radius_km,
                    :pacing_preset, :target_min, :target_max, :target_override)
            ON CONFLICT(id) DO UPDATE SET
                type=excluded.type,
                name=excluded.name,
                start_date=excluded.start_date,
                end_date=excluded.end_date,
                center_lat=excluded.center_lat,
                center_lon=excluded.center_lon,
                radius_km=excluded.radius_km,
                pacing_preset=excluded.pacing_preset,
                target_min=excluded.target_min,
                target_max=excluded.target_max,
                target_override=excluded.target_override
            """,
            fields,
        )
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (fields["id"],)).fetchone()
    return row_to_dict(row)  # type: ignore[return-value]


def list_projects() -> list[dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY start_date DESC, name ASC").fetchall()
        projects = [row_to_dict(r) for r in rows]
        for p in projects:
            pid = p["id"]
            counts = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN status='keep' THEN 1 ELSE 0 END) AS keep_count,
                    SUM(CASE WHEN status='maybe' THEN 1 ELSE 0 END) AS maybe_count,
                    SUM(CASE WHEN status='reject' THEN 1 ELSE 0 END) AS reject_count,
                    COUNT(*) AS total_count
                FROM project_photos WHERE project_id = ?
                """,
                (pid,),
            ).fetchone()
            p["progress"] = row_to_dict(counts)
        return projects  # type: ignore[return-value]


def get_project(project_id: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return row_to_dict(row)


def delete_project(project_id: str) -> bool:
    """Remove a project and its project_photos rows from the local DB only.
    Leaves shared photos analysis cache, thumbnails, exported folders, and Apple Photos albums untouched.
    """
    with db_session() as conn:
        cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        return cur.rowcount > 0


def upsert_photo(photo: dict[str, Any]) -> None:
    def _opt_bool_int(val: Any) -> int | None:
        if val is None:
            return None
        return 1 if val else 0

    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO photos (
                uuid, filename, taken_at, lat, lon, place_name, width, height, orientation,
                sharpness, exposure_score, quality_score, is_blurry,
                is_screenshot, is_favorite, is_shared_library, clutter_score, clutter_label,
                embedding, cluster_id, thumb_path, analyzed_at
            ) VALUES (
                :uuid, :filename, :taken_at, :lat, :lon, :place_name, :width, :height, :orientation,
                :sharpness, :exposure_score, :quality_score, :is_blurry,
                :is_screenshot, :is_favorite, :is_shared_library, :clutter_score, :clutter_label,
                :embedding, :cluster_id, :thumb_path, :analyzed_at
            )
            ON CONFLICT(uuid) DO UPDATE SET
                filename=excluded.filename,
                taken_at=excluded.taken_at,
                lat=excluded.lat,
                lon=excluded.lon,
                place_name=excluded.place_name,
                width=excluded.width,
                height=excluded.height,
                orientation=excluded.orientation,
                sharpness=COALESCE(excluded.sharpness, photos.sharpness),
                exposure_score=COALESCE(excluded.exposure_score, photos.exposure_score),
                quality_score=COALESCE(excluded.quality_score, photos.quality_score),
                is_blurry=COALESCE(excluded.is_blurry, photos.is_blurry),
                is_screenshot=COALESCE(excluded.is_screenshot, photos.is_screenshot),
                is_favorite=COALESCE(excluded.is_favorite, photos.is_favorite),
                is_shared_library=COALESCE(excluded.is_shared_library, photos.is_shared_library),
                clutter_score=COALESCE(excluded.clutter_score, photos.clutter_score),
                clutter_label=COALESCE(excluded.clutter_label, photos.clutter_label),
                embedding=COALESCE(excluded.embedding, photos.embedding),
                cluster_id=COALESCE(excluded.cluster_id, photos.cluster_id),
                thumb_path=COALESCE(excluded.thumb_path, photos.thumb_path),
                analyzed_at=COALESCE(excluded.analyzed_at, photos.analyzed_at)
            """,
            {
                "uuid": photo["uuid"],
                "filename": photo.get("filename"),
                "taken_at": photo.get("taken_at"),
                "lat": photo.get("lat"),
                "lon": photo.get("lon"),
                "place_name": photo.get("place_name"),
                "width": photo.get("width"),
                "height": photo.get("height"),
                "orientation": photo.get("orientation"),
                "sharpness": photo.get("sharpness"),
                "exposure_score": photo.get("exposure_score"),
                "quality_score": photo.get("quality_score"),
                "is_blurry": _opt_bool_int(photo.get("is_blurry")),
                "is_screenshot": _opt_bool_int(photo.get("is_screenshot")),
                "is_favorite": _opt_bool_int(photo.get("is_favorite")),
                "is_shared_library": _opt_bool_int(photo.get("is_shared_library")),
                "clutter_score": photo.get("clutter_score"),
                "clutter_label": photo.get("clutter_label"),
                "embedding": photo.get("embedding"),
                "cluster_id": photo.get("cluster_id"),
                "thumb_path": photo.get("thumb_path"),
                "analyzed_at": photo.get("analyzed_at"),
            },
        )


def get_photo(uuid: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM photos WHERE uuid = ?", (uuid,)).fetchone()
        return row_to_dict(row)


def get_photos_by_uuids(uuids: list[str]) -> dict[str, dict[str, Any]]:
    if not uuids:
        return {}
    placeholders = ",".join("?" for _ in uuids)
    with db_session() as conn:
        rows = conn.execute(f"SELECT * FROM photos WHERE uuid IN ({placeholders})", uuids).fetchall()
        return {r["uuid"]: row_to_dict(r) for r in rows}  # type: ignore[return-value]


def list_cached_photo_uuids() -> list[str]:
    with db_session() as conn:
        rows = conn.execute("SELECT uuid FROM photos").fetchall()
        return [r["uuid"] for r in rows]


def delete_photos_by_uuids(uuids: list[str]) -> int:
    """Remove deleted Apple Photos UUIDs from local DB (cascading to declutter & projects) and clear cached thumbs/previews."""
    if not uuids:
        return 0
    removed = 0
    chunk_size = 500
    with db_session() as conn:
        for i in range(0, len(uuids), chunk_size):
            chunk = uuids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            cur = conn.execute(f"DELETE FROM photos WHERE uuid IN ({placeholders})", chunk)
            removed += cur.rowcount

    preview_dir = APP_DIR / "previews"
    for uid in uuids:
        for path in (THUMB_DIR / f"{uid}.jpg", preview_dir / f"{uid}.jpg"):
            try:
                if path.exists():
                    path.unlink()
            except Exception:
                pass
    return removed


def assign_project_photo(project_id: str, photo_uuid: str, *, status: str = "unreviewed", source: str | None = None, is_stack_winner: int = 0) -> None:
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO project_photos (project_id, photo_uuid, status, is_stack_winner, source, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(project_id, photo_uuid) DO UPDATE SET
                source=COALESCE(excluded.source, project_photos.source),
                is_stack_winner=CASE WHEN excluded.is_stack_winner IS NULL THEN project_photos.is_stack_winner ELSE excluded.is_stack_winner END,
                updated_at=excluded.updated_at
            """,
            (project_id, photo_uuid, status, is_stack_winner, source, utc_now()),
        )


def set_project_photo_status(project_id: str, photo_uuid: str, status: str) -> dict[str, Any] | None:
    with db_session() as conn:
        exists = conn.execute(
            "SELECT 1 FROM project_photos WHERE project_id=? AND photo_uuid=?", (project_id, photo_uuid)
        ).fetchone()
        if not exists:
            conn.execute(
                "INSERT INTO project_photos (project_id, photo_uuid, status, updated_at) VALUES (?, ?, ?, ?)",
                (project_id, photo_uuid, status, utc_now()),
            )
        else:
            conn.execute(
                "UPDATE project_photos SET status=?, updated_at=? WHERE project_id=? AND photo_uuid=?",
                (status, utc_now(), project_id, photo_uuid),
            )
        row = conn.execute(
            "SELECT * FROM project_photos WHERE project_id=? AND photo_uuid=?",
            (project_id, photo_uuid),
        ).fetchone()
        return row_to_dict(row)


def set_project_photo_big_print(project_id: str, photo_uuid: str, big_print: bool) -> dict[str, Any] | None:
    val = 1 if big_print else 0
    with db_session() as conn:
        exists = conn.execute(
            "SELECT 1 FROM project_photos WHERE project_id=? AND photo_uuid=?", (project_id, photo_uuid)
        ).fetchone()
        if not exists:
            conn.execute(
                "INSERT INTO project_photos (project_id, photo_uuid, status, big_print, updated_at) VALUES (?, ?, 'unreviewed', ?, ?)",
                (project_id, photo_uuid, val, utc_now()),
            )
        else:
            conn.execute(
                "UPDATE project_photos SET big_print=?, updated_at=? WHERE project_id=? AND photo_uuid=?",
                (val, utc_now(), project_id, photo_uuid),
            )
        row = conn.execute(
            "SELECT * FROM project_photos WHERE project_id=? AND photo_uuid=?",
            (project_id, photo_uuid),
        ).fetchone()
        return row_to_dict(row)


def set_stack_winner(project_id: str, cluster_id: str, winner_uuid: str) -> None:
    """Make winner_uuid the stack representative and auto-reject remaining unreviewed members."""
    with db_session() as conn:
        conn.execute(
            """
            UPDATE project_photos
            SET is_stack_winner = CASE WHEN photo_uuid = ? THEN 1 ELSE 0 END,
                status = CASE
                    WHEN photo_uuid = ? THEN status
                    WHEN status = 'unreviewed' THEN 'reject'
                    ELSE status
                END,
                updated_at = ?
            WHERE project_id = ? AND photo_uuid IN (
                SELECT uuid FROM photos WHERE cluster_id = ?
            )
            """,
            (winner_uuid, winner_uuid, utc_now(), project_id, cluster_id),
        )


def reject_stack_losers(project_id: str, winner_uuid: str) -> list[str]:
    """Auto-reject unreviewed non-winner members of the winner's stack (preserves explicitly kept/maybe photos)."""
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT p.cluster_id FROM photos p
            JOIN project_photos pp ON pp.photo_uuid = p.uuid
            WHERE pp.project_id = ? AND pp.photo_uuid = ? AND pp.is_stack_winner = 1
            """,
            (project_id, winner_uuid),
        ).fetchone()
        if not row or not row["cluster_id"]:
            return []
        others = conn.execute(
            """
            SELECT p.uuid FROM photos p
            JOIN project_photos pp ON pp.photo_uuid = p.uuid
            WHERE pp.project_id = ? AND p.cluster_id = ? AND p.uuid != ? AND pp.status = 'unreviewed'
            """,
            (project_id, row["cluster_id"], winner_uuid),
        ).fetchall()
        uuids = [r["uuid"] for r in others]
        if uuids:
            placeholders = ",".join("?" for _ in uuids)
            conn.execute(
                f"UPDATE project_photos SET status='reject', updated_at=? WHERE project_id=? AND photo_uuid IN ({placeholders})",
                [utc_now(), project_id, *uuids],
            )
        return uuids


def list_project_photos(project_id: str, status: str | None = None) -> list[dict[str, Any]]:
    with db_session() as conn:
        if status:
            rows = conn.execute(
                """
                SELECT pp.*, p.filename, p.taken_at, p.lat, p.lon, p.place_name, p.width, p.height, p.orientation,
                       p.sharpness, p.exposure_score, p.quality_score, p.is_blurry,
                       p.is_screenshot, p.is_favorite, p.is_shared_library, p.clutter_score, p.clutter_label,
                       p.cluster_id, p.thumb_path
                FROM project_photos pp
                JOIN photos p ON p.uuid = pp.photo_uuid
                WHERE pp.project_id = ? AND pp.status = ?
                ORDER BY p.taken_at ASC
                """,
                (project_id, status),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT pp.*, p.filename, p.taken_at, p.lat, p.lon, p.place_name, p.width, p.height, p.orientation,
                       p.sharpness, p.exposure_score, p.quality_score, p.is_blurry,
                       p.is_screenshot, p.is_favorite, p.is_shared_library, p.clutter_score, p.clutter_label,
                       p.cluster_id, p.thumb_path
                FROM project_photos pp
                JOIN photos p ON p.uuid = pp.photo_uuid
                WHERE pp.project_id = ?
                ORDER BY p.taken_at ASC
                """,
                (project_id,),
            ).fetchall()
        return [row_to_dict(r) for r in rows]  # type: ignore[return-value]


def get_project_photo_uuids(
    project_id: str,
    status: str | None = None,
    *,
    unsynced_only: bool = False,
) -> list[str]:
    rows = list_project_photos(project_id, status=status)
    if unsynced_only:
        rows = [r for r in rows if (r.get("synced_status") or "") != (r.get("status") or "")]
    return [r["photo_uuid"] for r in rows]


def mark_project_photos_synced(project_id: str, photo_uuids: list[str], status: str) -> int:
    """Record that these project photos have been synced to Apple Photos for `status`."""
    if not photo_uuids:
        return 0
    updated = 0
    chunk_size = 500
    with db_session() as conn:
        for i in range(0, len(photo_uuids), chunk_size):
            chunk = photo_uuids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            cur = conn.execute(
                f"UPDATE project_photos SET synced_status = ? WHERE project_id = ? AND status = ? AND photo_uuid IN ({placeholders})",
                [status, project_id, status, *chunk],
            )
            updated += cur.rowcount
    return updated


def get_trip_lookup() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Return (photo_uuid -> trip project, list of trip projects sorted narrowest date range first)."""
    with db_session() as conn:
        trip_rows = conn.execute(
            "SELECT * FROM projects WHERE type = 'trip' ORDER BY start_date ASC, name ASC"
        ).fetchall()
        trips = [row_to_dict(r) for r in trip_rows]
        trips_by_id = {t["id"]: t for t in trips if t}

        def _range_len(t: dict[str, Any]) -> int:
            s = (t.get("start_date") or "")[:10]
            e = (t.get("end_date") or "")[:10]
            try:
                return (datetime.fromisoformat(e) - datetime.fromisoformat(s)).days
            except Exception:
                return 999999

        sorted_trips = sorted([t for t in trips if t], key=_range_len)

        # Prefer kept membership over maybe/unreviewed/reject if a photo appears in multiple trips
        status_rank = {"keep": 0, "maybe": 1, "unreviewed": 2, "reject": 3}
        pp_rows = conn.execute(
            """
            SELECT pp.photo_uuid, pp.project_id, pp.status
            FROM project_photos pp
            JOIN projects pr ON pr.id = pp.project_id
            WHERE pr.type = 'trip'
            """
        ).fetchall()

        best_rank: dict[str, int] = {}
        photo_to_trip: dict[str, dict[str, Any]] = {}
        for r in pp_rows:
            uid = r["photo_uuid"]
            trip = trips_by_id.get(r["project_id"])
            if not trip:
                continue
            rank = status_rank.get(r["status"], 4)
            if uid not in best_rank or rank < best_rank[uid]:
                best_rank[uid] = rank
                photo_to_trip[uid] = trip

        return photo_to_trip, sorted_trips


def update_project_targets(project_id: str, target_min: int | None, target_max: int | None) -> None:
    with db_session() as conn:
        conn.execute(
            "UPDATE projects SET target_min=?, target_max=? WHERE id=?",
            (target_min, target_max, project_id),
        )


def get_setting(key: str) -> str | None:
    with db_session() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None


def set_setting(key: str, value: str | None) -> None:
    with db_session() as conn:
        if value is None:
            conn.execute("DELETE FROM settings WHERE key = ?", (key,))
        else:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )


# ---------- Declutter mode helpers ----------

def set_declutter_status(photo_uuid: str, status: str) -> dict[str, Any] | None:
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO declutter_decisions (photo_uuid, status, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(photo_uuid) DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at
            """,
            (photo_uuid, status, utc_now()),
        )
        row = conn.execute(
            "SELECT * FROM declutter_decisions WHERE photo_uuid = ?", (photo_uuid,)
        ).fetchone()
        return row_to_dict(row)


def bulk_set_declutter_status(photo_uuids: list[str], status: str) -> int:
    if not photo_uuids:
        return 0
    now = utc_now()
    with db_session() as conn:
        conn.executemany(
            """
            INSERT INTO declutter_decisions (photo_uuid, status, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(photo_uuid) DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at
            """,
            [(u, status, now) for u in photo_uuids],
        )
    return len(photo_uuids)


def _last_completed_local_date() -> str:
    return (datetime.now().date() - timedelta(days=1)).isoformat()


def record_declutter_scanned_range(start_date: str, end_date: str) -> None:
    if not start_date or not end_date:
        return
    s = start_date[:10]
    # Only record completed past days so scanning an in-progress month/week never
    # permanently marks today or future dates as "scanned".
    e = min(end_date[:10], _last_completed_local_date())
    if s > e:
        return
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO declutter_scanned_ranges (start_date, end_date, scanned_at)
            VALUES (?, ?, ?)
            ON CONFLICT(start_date, end_date) DO UPDATE SET scanned_at=excluded.scanned_at
            """,
            (s, e, utc_now()),
        )


def list_declutter_scanned_ranges(year: str) -> list[tuple[str, str]]:
    year = str(year).strip()[:4]
    if len(year) != 4 or not year.isdigit():
        return []
    cutoff = _last_completed_local_date()
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT start_date, end_date
            FROM declutter_scanned_ranges
            WHERE end_date >= ? AND start_date <= ?
            """,
            (f"{year}-01-01", f"{year}-12-31"),
        ).fetchall()
        out: list[tuple[str, str]] = []
        for r in rows:
            s = r["start_date"]
            e = min(r["end_date"], cutoff)
            if s <= e:
                out.append((s, e))
        return out


def get_declutter_year_summary(year: str) -> dict[str, Any]:
    """Return per-month ('01'..'12') and per-week ('0'..'4') declutter review counts + scanned ranges for a year."""
    year = str(year).strip()[:4]
    months: dict[str, dict[str, int]] = {}
    weeks: dict[str, dict[str, dict[str, int]]] = {}
    if len(year) != 4 or not year.isdigit():
        return {"months": months, "weeks": weeks, "scanned_ranges": []}
    scanned_ranges = list_declutter_scanned_ranges(year)
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT SUBSTR(p.taken_at, 6, 2) AS month,
                   CAST((CAST(SUBSTR(p.taken_at, 9, 2) AS INTEGER) - 1) / 7 AS INTEGER) AS week_idx,
                   COUNT(*) AS total,
                   SUM(CASE WHEN COALESCE(dd.status, 'unreviewed') = 'keep' THEN 1 ELSE 0 END) AS kept,
                   SUM(CASE WHEN COALESCE(dd.status, 'unreviewed') = 'later' THEN 1 ELSE 0 END) AS later,
                   SUM(CASE WHEN COALESCE(dd.status, 'unreviewed') = 'trash' THEN 1 ELSE 0 END) AS trash,
                   SUM(CASE WHEN COALESCE(dd.status, 'unreviewed') = 'unreviewed' THEN 1 ELSE 0 END) AS unreviewed
            FROM photos p
            LEFT JOIN declutter_decisions dd ON dd.photo_uuid = p.uuid
            WHERE p.analyzed_at IS NOT NULL
              AND p.taken_at >= ?
              AND p.taken_at <= ?
              AND COALESCE(p.is_favorite, 0) = 0
            GROUP BY SUBSTR(p.taken_at, 6, 2), week_idx
            """,
            (f"{year}-01-01T00:00:00", f"{year}-12-31T23:59:59.999999"),
        ).fetchall()
        for r in rows:
            m = r["month"]
            w_idx = r["week_idx"]
            if not m or w_idx is None:
                continue
            total = int(r["total"] or 0)
            kept = int(r["kept"] or 0)
            later = int(r["later"] or 0)
            trash = int(r["trash"] or 0)
            unrev = int(r["unreviewed"] or 0)
            reviewed = total - unrev

            weeks.setdefault(m, {})[str(w_idx)] = {
                "total": total,
                "kept": kept,
                "later": later,
                "trash": trash,
                "unreviewed": unrev,
                "reviewed": reviewed,
            }
            agg = months.setdefault(
                m,
                {"total": 0, "kept": 0, "later": 0, "trash": 0, "unreviewed": 0, "reviewed": 0},
            )
            agg["total"] += total
            agg["kept"] += kept
            agg["later"] += later
            agg["trash"] += trash
            agg["unreviewed"] += unrev
            agg["reviewed"] += reviewed
    return {"months": months, "weeks": weeks, "scanned_ranges": scanned_ranges}


def list_declutter_photos(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    library_filter: str = "both",
    exclude_favorites: bool = True,
) -> list[dict[str, Any]]:
    clauses: list[str] = ["p.analyzed_at IS NOT NULL"]
    params: list[Any] = []
    if start_date:
        clauses.append("p.taken_at >= ?")
        params.append(start_date[:10] + "T00:00:00")
    if end_date:
        clauses.append("p.taken_at <= ?")
        params.append(end_date[:10] + "T23:59:59.999999")
    lf = (library_filter or "both").lower()
    if lf == "personal":
        clauses.append("COALESCE(p.is_shared_library, 0) = 0")
    elif lf == "shared":
        clauses.append("COALESCE(p.is_shared_library, 0) = 1")
    if exclude_favorites:
        clauses.append("COALESCE(p.is_favorite, 0) = 0")

    where_sql = " AND ".join(clauses)
    with db_session() as conn:
        rows = conn.execute(
            f"""
            SELECT p.uuid, p.filename, p.taken_at, p.place_name, p.width, p.height, p.orientation,
                   p.sharpness, p.exposure_score, p.quality_score, p.is_blurry,
                   COALESCE(p.is_screenshot, 0) AS is_screenshot,
                   COALESCE(p.is_favorite, 0) AS is_favorite,
                   COALESCE(p.is_shared_library, 0) AS is_shared_library,
                   p.clutter_score, p.clutter_label, p.cluster_id, p.thumb_path,
                   COALESCE(dd.status, 'unreviewed') AS status,
                   dd.is_stack_winner AS dd_is_stack_winner
            FROM photos p
            LEFT JOIN declutter_decisions dd ON dd.photo_uuid = p.uuid
            WHERE {where_sql}
            ORDER BY COALESCE(p.clutter_score, 0) DESC, p.taken_at DESC
            """,
            params,
        ).fetchall()
        items = [row_to_dict(r) for r in rows]  # type: ignore[misc]

    # Resolve stack sizes and winners per cluster_id within the returned set
    by_cluster: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        if not item:
            continue
        cid = item.get("cluster_id")
        if cid:
            by_cluster.setdefault(cid, []).append(item)
        else:
            item["stack_size"] = 1
            item["is_stack_winner"] = True

    for cid, members in by_cluster.items():
        size = len(members)
        explicit = [m for m in members if m.get("dd_is_stack_winner") == 1]
        if explicit:
            winner_uuid = explicit[0]["uuid"]
        else:
            winner = max(members, key=lambda m: (m.get("quality_score") or 0.0, m.get("sharpness") or 0.0))
            winner_uuid = winner["uuid"]
        for m in members:
            m["stack_size"] = size
            m["is_stack_winner"] = (m["uuid"] == winner_uuid)
            m.pop("dd_is_stack_winner", None)

    for item in items:
        if item:
            item.pop("dd_is_stack_winner", None)
    return items  # type: ignore[return-value]


def set_declutter_stack_winner(cluster_id: str, winner_uuid: str) -> list[str]:
    """Make winner_uuid the stack representative in Declutter and auto-stage remaining unreviewed non-favorite members as 'trash'."""
    now = utc_now()
    trashed: list[str] = []
    with db_session() as conn:
        members = conn.execute(
            """
            SELECT p.uuid, COALESCE(p.is_favorite, 0) AS is_favorite,
                   COALESCE(dd.status, 'unreviewed') AS status
            FROM photos p
            LEFT JOIN declutter_decisions dd ON dd.photo_uuid = p.uuid
            WHERE p.cluster_id = ?
            """,
            (cluster_id,),
        ).fetchall()
        if not members:
            return []
        for m in members:
            uid = m["uuid"]
            cur_status = m["status"] or "unreviewed"
            if uid == winner_uuid:
                conn.execute(
                    """
                    INSERT INTO declutter_decisions (photo_uuid, status, is_stack_winner, updated_at)
                    VALUES (?, ?, 1, ?)
                    ON CONFLICT(photo_uuid) DO UPDATE SET is_stack_winner=1, updated_at=excluded.updated_at
                    """,
                    (uid, cur_status, now),
                )
            else:
                # Never auto-trash Favorites or photos you already explicitly marked keep/later
                if m["is_favorite"] or cur_status != "unreviewed":
                    conn.execute(
                        """
                        INSERT INTO declutter_decisions (photo_uuid, status, is_stack_winner, updated_at)
                        VALUES (?, ?, 0, ?)
                        ON CONFLICT(photo_uuid) DO UPDATE SET is_stack_winner=0, updated_at=excluded.updated_at
                        """,
                        (uid, cur_status, now),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO declutter_decisions (photo_uuid, status, is_stack_winner, updated_at)
                        VALUES (?, 'trash', 0, ?)
                        ON CONFLICT(photo_uuid) DO UPDATE SET status='trash', is_stack_winner=0, updated_at=excluded.updated_at
                        """,
                        (uid, now),
                    )
                    trashed.append(uid)
    return trashed


def trash_declutter_stack_losers(winner_uuid: str) -> list[str]:
    """When a Declutter stack winner is decided, auto-stage remaining unreviewed non-favorite members as 'trash'."""
    now = utc_now()
    trashed: list[str] = []
    with db_session() as conn:
        row = conn.execute(
            "SELECT cluster_id FROM photos WHERE uuid = ?", (winner_uuid,)
        ).fetchone()
        if not row or not row["cluster_id"]:
            return []
        cid = row["cluster_id"]
        members = conn.execute(
            """
            SELECT p.uuid, COALESCE(p.is_favorite, 0) AS is_favorite,
                   p.quality_score, p.sharpness,
                   COALESCE(dd.status, 'unreviewed') AS status,
                   dd.is_stack_winner
            FROM photos p
            LEFT JOIN declutter_decisions dd ON dd.photo_uuid = p.uuid
            WHERE p.cluster_id = ?
            """,
            (cid,),
        ).fetchall()
        if len(members) <= 1:
            return []
        # Confirm winner_uuid is actually the effective stack winner (not a loser being edited individually)
        explicit = [m for m in members if m["is_stack_winner"] == 1]
        if explicit:
            eff_winner = explicit[0]["uuid"]
        else:
            best = max(members, key=lambda m: (m["quality_score"] or 0.0, m["sharpness"] or 0.0))
            eff_winner = best["uuid"]
        if eff_winner != winner_uuid:
            return []

        conn.execute(
            "UPDATE declutter_decisions SET is_stack_winner = 1, updated_at = ? WHERE photo_uuid = ?",
            (now, winner_uuid),
        )
        for m in members:
            uid = m["uuid"]
            if uid == winner_uuid or m["is_favorite"] or (m["status"] or "unreviewed") != "unreviewed":
                continue
            conn.execute(
                """
                INSERT INTO declutter_decisions (photo_uuid, status, is_stack_winner, updated_at)
                VALUES (?, 'trash', 0, ?)
                ON CONFLICT(photo_uuid) DO UPDATE SET status='trash', is_stack_winner=0, updated_at=excluded.updated_at
                """,
                (uid, now),
            )
            trashed.append(uid)
    return trashed


def get_declutter_uuids_by_status(
    status: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    library_filter: str = "both",
    exclude_favorites: bool = False,
    unsynced_only: bool = False,
) -> list[str]:
    clauses: list[str] = ["dd.status = ?"]
    params: list[Any] = [status]
    if unsynced_only:
        clauses.append("COALESCE(dd.synced_status, '') != dd.status")
    if exclude_favorites:
        clauses.append("COALESCE(p.is_favorite, 0) = 0")
    if start_date:
        clauses.append("p.taken_at >= ?")
        params.append(start_date[:10] + "T00:00:00")
    if end_date:
        clauses.append("p.taken_at <= ?")
        params.append(end_date[:10] + "T23:59:59.999999")
    lf = (library_filter or "both").lower()
    if lf == "personal":
        clauses.append("COALESCE(p.is_shared_library, 0) = 0")
    elif lf == "shared":
        clauses.append("COALESCE(p.is_shared_library, 0) = 1")

    where_sql = " AND ".join(clauses)
    with db_session() as conn:
        rows = conn.execute(
            f"""
            SELECT dd.photo_uuid
            FROM declutter_decisions dd
            JOIN photos p ON p.uuid = dd.photo_uuid
            WHERE {where_sql}
            ORDER BY p.taken_at ASC
            """,
            params,
        ).fetchall()
        return [r["photo_uuid"] for r in rows]


def get_declutter_trash_uuids(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    library_filter: str = "both",
    unsynced_only: bool = False,
) -> list[str]:
    return get_declutter_uuids_by_status(
        "trash",
        start_date=start_date,
        end_date=end_date,
        library_filter=library_filter,
        exclude_favorites=True,
        unsynced_only=unsynced_only,
    )


def get_declutter_later_uuids(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    library_filter: str = "both",
    unsynced_only: bool = False,
) -> list[str]:
    return get_declutter_uuids_by_status(
        "later",
        start_date=start_date,
        end_date=end_date,
        library_filter=library_filter,
        exclude_favorites=False,
        unsynced_only=unsynced_only,
    )


def reconcile_removed_from_declutter_albums(
    *,
    trash_album_uuids: set[str],
    later_album_uuids: set[str],
) -> dict[str, int]:
    """
    Two-way sync from Apple Photos albums back into declutter_decisions:
    If a photo was previously synced to 'Curator - To Delete' (status='trash', synced_status='trash')
    or 'Curator - Save for Later' (status='later', synced_status='later'), still exists in the library,
    and was removed from that album in Apple Photos, mark it as 'keep' (and clear synced_status).
    """
    now = utc_now()
    rescued_trash = 0
    resolved_later = 0
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT photo_uuid, status, synced_status
            FROM declutter_decisions
            WHERE (status = 'trash' AND synced_status = 'trash')
               OR (status = 'later' AND synced_status = 'later')
            """
        ).fetchall()
        for r in rows:
            uid = r["photo_uuid"]
            st = r["status"]
            if st == "trash" and uid not in trash_album_uuids:
                conn.execute(
                    "UPDATE declutter_decisions SET status = 'keep', synced_status = NULL, updated_at = ? WHERE photo_uuid = ?",
                    (now, uid),
                )
                rescued_trash += 1
            elif st == "later" and uid not in later_album_uuids:
                conn.execute(
                    "UPDATE declutter_decisions SET status = 'keep', synced_status = NULL, updated_at = ? WHERE photo_uuid = ?",
                    (now, uid),
                )
                resolved_later += 1
    return {"rescued_from_trash": rescued_trash, "resolved_from_later": resolved_later}


def mark_declutter_synced(photo_uuids: list[str], status: str) -> int:
    """Record that these declutter decisions have been synced to Apple Photos for `status`."""
    if not photo_uuids:
        return 0
    updated = 0
    chunk_size = 500
    with db_session() as conn:
        for i in range(0, len(photo_uuids), chunk_size):
            chunk = photo_uuids[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            cur = conn.execute(
                f"UPDATE declutter_decisions SET synced_status = ? WHERE status = ? AND photo_uuid IN ({placeholders})",
                [status, status, *chunk],
            )
            updated += cur.rowcount
    return updated
