from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable


def _quote_applescript_string(value: str) -> str:
    # Escape backslashes and double quotes for AppleScript string literal.
    return value.replace("\\", "\\\\").replace('"', '\\"')


def sync_album(album_name: str, uuids: list[str], folder_name: str | None = None) -> dict[str, object]:
    """Create/update a real Apple Photos album by UUID. Returns summary."""
    if not uuids:
        # Still ensure album exists? No-op is safer.
        return {"album": album_name, "folder": folder_name, "requested": 0, "synced": 0, "skipped": True}

    album = _quote_applescript_string(album_name)
    folder = _quote_applescript_string(folder_name) if folder_name else None
    quoted = ", ".join(f'"{_quote_applescript_string(u)}"' for u in uuids)

    if folder:
        script = f"""
    tell application \"Photos\"
        if not (exists folder \"{folder}\") then
            make new folder named \"{folder}\"
        end if
        set targetFolder to folder \"{folder}\"
        if not (exists album \"{album}\" of targetFolder) then
            make new album named \"{album}\" at targetFolder
        end if
        set targetAlbum to album \"{album}\" of targetFolder
        set addedCount to 0
        repeat with photoId in {{{quoted}}}
            try
                set matchedItems to (every media item whose id is photoId)
                if (count of matchedItems) is 0 then
                    set matchedItems to (every media item whose id begins with (photoId & \"/\" ))
                end if
                if (count of matchedItems) > 0 then
                    add {{item 1 of matchedItems}} to targetAlbum
                    set addedCount to addedCount + 1
                end if
            end try
        end repeat
        return addedCount
    end tell
    """
    else:
        script = f"""
    tell application \"Photos\"
        if not (exists album \"{album}\") then
            make new album named \"{album}\"
        end if
        set targetAlbum to album \"{album}\"
        set addedCount to 0
        repeat with photoId in {{{quoted}}}
            try
                set matchedItems to (every media item whose id is photoId)
                if (count of matchedItems) is 0 then
                    set matchedItems to (every media item whose id begins with (photoId & \"/\" ))
                end if
                if (count of matchedItems) > 0 then
                    add {{item 1 of matchedItems}} to targetAlbum
                    set addedCount to addedCount + 1
                end if
            end try
        end repeat
        return addedCount
    end tell
    """
    proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"AppleScript sync failed: {proc.stderr.strip() or proc.stdout.strip()}")
    # osascript returns the last expression; parse best-effort.
    added = None
    out = proc.stdout.strip()
    try:
        added = int(out)
    except Exception:
        added = None
    return {
        "album": album_name,
        "folder": folder_name,
        "requested": len(uuids),
        "added_reported": added,
        "stdout": out,
        "stderr": proc.stderr.strip(),
    }
def export_photos_to_folder(uuids: list[str], dest_dir: str) -> dict[str, object]:
    """
    Export/copy original files for the given UUIDs into dest_dir.
    Uses osxphotos to locate originals. Skips missing/cloud-only files it cannot resolve.
    """
    import osxphotos  # type: ignore

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    db = osxphotos.PhotosDB()
    copied = 0
    missing: list[str] = []
    errors: list[dict[str, str]] = []

    for uid in uuids:
        matches = list(db.photos(uuid=[uid]))
        if not matches:
            missing.append(uid)
            continue
        info = matches[0]
        src = getattr(info, "path", None)
        if not src or not Path(src).exists():
            # attempt to export via Photos
            try:
                exported = info.export(str(dest), use_photos_export=True, timeout=60, overwrite=True)
                if exported:
                    copied += 1
                    continue
            except Exception as e:
                errors.append({"uuid": uid, "error": str(e)})
                continue
            missing.append(uid)
            continue
        src_path = Path(src)
        # Avoid filename collisions by prefixing with UUID.
        out_name = f"{uid}_{src_path.name}"
        out_path = dest / out_name
        try:
            shutil.copy2(src_path, out_path)
            copied += 1
        except Exception as e:
            errors.append({"uuid": uid, "error": str(e)})

    return {
        "dest_dir": str(dest),
        "requested": len(uuids),
        "copied": copied,
        "missing": missing,
        "errors": errors,
    }
