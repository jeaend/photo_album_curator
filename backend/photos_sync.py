from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, ImageCms, ImageOps
from PIL.TiffImagePlugin import IFDRational

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    pass

_SRGB_ICC_BYTES: bytes | None = None
_DATE_SUFFIX_RE = re.compile(r"(?:_\d{4}-\d{2}-\d{2}){1,2}$")


def _slugify_filename_part(value: str, max_len: int = 24) -> str:
    """Turn a display label into a clean, backprint-friendly ASCII filename token."""
    normalized = unicodedata.normalize("NFKD", value or "")
    ascii_str = normalized.encode("ascii", "ignore").decode("ascii")
    out: list[str] = []
    for ch in ascii_str.strip():
        if ch.isalnum() or ch == "-":
            out.append(ch)
        elif ch in (" ", "_", ".", "/", ","):
            out.append("_")
    slug = "".join(out).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    if len(slug) <= max_len:
        return slug
    # Trim cleanly on a word boundary when possible so backprints don't cut mid-word
    cut = slug[: max_len + 1]
    for sep in ("_", "-"):
        idx = cut.rfind(sep)
        if idx >= max_len // 2:
            return cut[:idx].strip("_-")
    return slug[:max_len].strip("_-")


def _extract_trip_name(project: dict[str, Any] | None) -> tuple[str, str]:
    """Return (display_name, filename_slug) for a trip project, stripping date suffixes."""
    if not project:
        return ("", "")
    raw = str(project.get("name") or project.get("id") or "").strip()
    for prefix in ("Book - Trip:", "Book -", "Trip:"):
        if raw.lower().startswith(prefix.lower()):
            raw = raw[len(prefix):].strip()
    if ":" in raw and raw.lower().startswith("book"):
        raw = raw.split(":", 1)[1].strip()
    # Strip trailing _YYYY-MM-DD_YYYY-MM-DD or _YYYY-MM-DD added by _project_album_name
    cleaned = _DATE_SUFFIX_RE.sub("", raw).strip("_- ")
    if not cleaned:
        cleaned = "Trip"
    display = re.sub(r"[_]+", " ", cleaned).strip()
    slug = _slugify_filename_part(cleaned, max_len=24) or "Trip"
    return (display, slug)


def _first_nonempty(seq: Any) -> str | None:
    if not seq:
        return None
    if isinstance(seq, str):
        s = seq.strip()
        return s or None
    if isinstance(seq, (list, tuple)):
        for item in seq:
            if item and str(item).strip():
                return str(item).strip()
    return None


def _extract_place_details(info: Any, fallback_place_name: str | None = None) -> dict[str, str | None]:
    """Extract structured location parts from osxphotos PhotoInfo.place."""
    place = getattr(info, "place", None) if info is not None else None
    city = state = country = sublocation = full_name = None
    if place is not None:
        addr = getattr(place, "address", None)
        names = getattr(place, "names", None)
        city = (getattr(addr, "city", None) if addr else None) or _first_nonempty(getattr(names, "city", None) if names else None)
        state = (getattr(addr, "state_province", None) if addr else None) or _first_nonempty(getattr(names, "state_province", None) if names else None)
        country = (getattr(addr, "country", None) if addr else None) or _first_nonempty(getattr(names, "country", None) if names else None)
        sublocation = (
            _first_nonempty(getattr(names, "area_of_interest", None) if names else None)
            or (getattr(addr, "sub_locality", None) if addr else None)
            or _first_nonempty(getattr(names, "additional_city_info", None) if names else None)
        )
        full_name = getattr(place, "name", None) or getattr(place, "address_str", None)
    if not full_name and fallback_place_name:
        full_name = fallback_place_name

    # Concise place label for display and yearly filenames
    short_label = city or sublocation or state or country
    if not short_label and full_name:
        short_label = full_name.split(",")[0].strip()

    return {
        "city": city,
        "state": state,
        "country": country,
        "sublocation": sublocation,
        "full_name": full_name,
        "short_label": short_label,
    }


def _parse_photo_datetime(info: Any, fallback_iso: str | None = None) -> datetime | None:
    dt = getattr(info, "date", None) if info is not None else None
    if isinstance(dt, datetime):
        return dt.replace(tzinfo=None)
    if fallback_iso:
        try:
            if len(fallback_iso) == 10:
                return datetime.fromisoformat(fallback_iso + "T00:00:00")
            return datetime.fromisoformat(fallback_iso.replace("Z", "+00:00")).replace(tzinfo=None)
        except Exception:
            return None
    return None


def _get_srgb_icc_bytes() -> bytes:
    global _SRGB_ICC_BYTES
    if _SRGB_ICC_BYTES is None:
        profile = ImageCms.createProfile("sRGB")
        _SRGB_ICC_BYTES = ImageCms.ImageCmsProfile(profile).tobytes()
    return _SRGB_ICC_BYTES


def _convert_to_srgb(im: Image.Image, icc_bytes: bytes | None) -> Image.Image:
    """Convert image pixels to print-ready 8-bit RGB in sRGB color space."""
    if im.mode == "P":
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")

    alpha = None
    if im.mode == "RGBA":
        alpha = im.getchannel("A")
        im = im.convert("RGB")
    elif im.mode == "LA":
        alpha = im.getchannel("A")
        im = im.convert("RGB")

    if icc_bytes and im.mode in ("RGB", "CMYK"):
        try:
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            dst_profile = ImageCms.createProfile("sRGB")
            converted = ImageCms.profileToProfile(
                im,
                src_profile,
                dst_profile,
                renderingIntent=ImageCms.Intent.PERCEPTUAL,
                outputMode="RGB",
                flags=ImageCms.Flags.BLACKPOINTCOMPENSATION,
            )
            if converted is not None:
                im = converted
        except Exception:
            if im.mode != "RGB":
                im = im.convert("RGB")
    elif im.mode != "RGB":
        im = im.convert("RGB")

    if alpha is not None:
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=alpha)
        im = bg

    return im


def _decimal_to_dms_rationals(value: float) -> tuple[IFDRational, IFDRational, IFDRational]:
    val = abs(float(value))
    deg = int(val)
    rem_min = (val - deg) * 60.0
    minutes = int(rem_min)
    seconds = (rem_min - minutes) * 60.0
    return (
        IFDRational(deg, 1),
        IFDRational(minutes, 1),
        IFDRational(round(seconds * 10000), 10000),
    )


def _build_description_text(
    *,
    trip_display: str,
    place: dict[str, str | None],
    dt: datetime | None,
    photos_title: str | None,
    photos_description: str | None,
) -> str:
    """Build a concise, human-readable caption/description for print metadata."""
    parts: list[str] = []
    seen_lower: set[str] = set()

    def _add(text: str | None) -> None:
        if not text:
            return
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return
        low = cleaned.lower()
        if low in seen_lower:
            return
        if any(low in s for s in seen_lower):
            return
        seen_lower.add(low)
        parts.append(cleaned)

    _add(photos_title)
    _add(photos_description)

    # Compact place string: sublocation + city + state + country
    place_bits: list[str] = []
    for key in ("sublocation", "city", "state", "country"):
        val = place.get(key)
        if val and val.lower() not in {b.lower() for b in place_bits}:
            place_bits.append(val)
    place_str = ", ".join(place_bits) if place_bits else (place.get("full_name") or "")

    # Include trip name unless it's already verbatim inside the place string
    if trip_display and trip_display.lower() not in place_str.lower():
        _add(trip_display)
    _add(place_str)

    if dt is not None:
        _add(dt.strftime("%Y-%m-%d"))

    return " - ".join(parts)


def _build_exif_bytes(
    raw_im: Image.Image,
    *,
    width: int,
    height: int,
    dt: datetime | None,
    description: str,
    lat: float | None,
    lon: float | None,
) -> bytes:
    """Preserve camera EXIF while setting print-ready orientation, 300 DPI, sRGB, dates, caption, and GPS."""
    try:
        exif = raw_im.getexif()
    except Exception:
        exif = Image.Exif()

    # Orientation is baked into pixels by exif_transpose
    exif[0x0112] = 1  # Orientation = Normal
    exif[0x011A] = IFDRational(300, 1)  # XResolution = 300 DPI
    exif[0x011B] = IFDRational(300, 1)  # YResolution = 300 DPI
    exif[0x0128] = 2  # ResolutionUnit = inches

    ascii_desc = (
        unicodedata.normalize("NFKD", description).encode("ascii", "ignore").decode("ascii")
        if description
        else ""
    )
    if ascii_desc:
        exif[0x010E] = ascii_desc  # ImageDescription (ASCII per TIFF/EXIF spec)

    exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    exif_ifd[0xA001] = 1  # ColorSpace = sRGB
    exif_ifd[0xA002] = width  # ExifImageWidth
    exif_ifd[0xA003] = height  # ExifImageHeight

    if dt is not None:
        dt_str = dt.strftime("%Y:%m:%d %H:%M:%S")
        exif[0x0132] = dt_str  # DateTime
        exif_ifd[0x9003] = dt_str  # DateTimeOriginal
        exif_ifd[0x9004] = dt_str  # DateTimeDigitized

    if ascii_desc:
        exif_ifd[0x9286] = b"ASCII\x00\x00\x00" + ascii_desc.encode("ascii")  # UserComment

    if lat is not None and lon is not None:
        gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
        gps_ifd[1] = "N" if lat >= 0 else "S"
        gps_ifd[2] = _decimal_to_dms_rationals(lat)
        gps_ifd[3] = "E" if lon >= 0 else "W"
        gps_ifd[4] = _decimal_to_dms_rationals(lon)

    return exif.tobytes()


def _embed_iptc_xmp_lossless(
    jpeg_path: Path,
    *,
    title: str | None,
    description: str,
    place: dict[str, str | None],
    dt: datetime | None,
    keywords: list[str],
) -> None:
    """Losslessly inject IPTC, XMP, and EXIF text/date metadata into an exported JPEG via macOS ImageIO."""
    try:
        import objc  # type: ignore
        import Quartz  # type: ignore
        from Foundation import NSURL  # type: ignore
    except Exception:
        return

    tmp_out = jpeg_path.with_suffix(".meta_tmp.jpg")
    try:
        with objc.autorelease_pool():
            src_url = NSURL.fileURLWithPath_(str(jpeg_path))
            src = Quartz.CGImageSourceCreateWithURL(src_url, None)
            if not src:
                return
            img_type = Quartz.CGImageSourceGetType(src)
            existing_meta = Quartz.CGImageSourceCopyMetadataAtIndex(src, 0, None)
            meta = (
                Quartz.CGImageMetadataCreateMutableCopy(existing_meta)
                if existing_meta
                else Quartz.CGImageMetadataCreateMutable()
            )
            if not meta:
                del src
                return

            iptc_dict = Quartz.kCGImagePropertyIPTCDictionary
            exif_dict = Quartz.kCGImagePropertyExifDictionary

            def _set_iptc(key: Any, val: Any) -> None:
                if val:
                    Quartz.CGImageMetadataSetValueMatchingImageProperty(meta, iptc_dict, key, val)

            def _set_exif(key: Any, val: Any) -> None:
                if val:
                    Quartz.CGImageMetadataSetValueMatchingImageProperty(meta, exif_dict, key, val)

            if description:
                _set_iptc(Quartz.kCGImagePropertyIPTCCaptionAbstract, description)
                _set_exif(Quartz.kCGImagePropertyExifUserComment, description)
                Quartz.CGImageMetadataSetValueWithPath(meta, None, "dc:description", description)
            if title:
                _set_iptc(Quartz.kCGImagePropertyIPTCObjectName, title)
                Quartz.CGImageMetadataSetValueWithPath(meta, None, "dc:title", title)
            if place.get("city"):
                _set_iptc(Quartz.kCGImagePropertyIPTCCity, place["city"])
            if place.get("state"):
                _set_iptc(Quartz.kCGImagePropertyIPTCProvinceState, place["state"])
            if place.get("country"):
                _set_iptc(Quartz.kCGImagePropertyIPTCCountryPrimaryLocationName, place["country"])
            if place.get("sublocation"):
                _set_iptc(Quartz.kCGImagePropertyIPTCSubLocation, place["sublocation"])
            if dt is not None:
                dt_exif = dt.strftime("%Y:%m:%d %H:%M:%S")
                _set_iptc(Quartz.kCGImagePropertyIPTCDateCreated, dt.strftime("%Y%m%d"))
                _set_exif(Quartz.kCGImagePropertyExifDateTimeOriginal, dt_exif)
                _set_exif(Quartz.kCGImagePropertyExifDateTimeDigitized, dt_exif)
            if keywords:
                _set_iptc(Quartz.kCGImagePropertyIPTCKeywords, keywords)

            dst_url = NSURL.fileURLWithPath_(str(tmp_out))
            dst = Quartz.CGImageDestinationCreateWithURL(dst_url, img_type, 1, None)
            if not dst:
                del src
                return

            options = {
                Quartz.kCGImageDestinationMergeMetadata: True,
                Quartz.kCGImageDestinationMetadata: meta,
            }
            ok, _err = Quartz.CGImageDestinationCopyImageSource(dst, src, options, None)
            del dst
            del src
            if ok and tmp_out.exists() and tmp_out.stat().st_size > 0:
                tmp_out.replace(jpeg_path)
            elif tmp_out.exists():
                tmp_out.unlink()
    except Exception:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except Exception:
                pass


def _resolve_source_file(info: Any, tmp_dir: Path) -> tuple[Path | None, bool]:
    """Return (source_path, is_edited) preferring edited Apple Photos version when present."""
    has_edits = bool(getattr(info, "hasadjustments", False))
    if has_edits:
        edited_path = getattr(info, "path_edited", None)
        if edited_path and Path(edited_path).exists():
            return (Path(edited_path), True)
        try:
            exported = info.export(str(tmp_dir), edited=True, use_photos_export=True, timeout=60, overwrite=True)
            if exported and Path(exported[0]).exists():
                return (Path(exported[0]), True)
        except Exception:
            pass

    orig_path = getattr(info, "path", None)
    if orig_path and Path(orig_path).exists():
        return (Path(orig_path), False)
    try:
        exported = info.export(str(tmp_dir), edited=False, use_photos_export=True, timeout=60, overwrite=True)
        if exported and Path(exported[0]).exists():
            return (Path(exported[0]), False)
    except Exception:
        pass
    return (None, False)


def _export_single_image_to_print_jpeg(
    src_path: Path,
    out_path: Path,
    *,
    dt: datetime | None,
    title: str | None,
    description: str,
    place: dict[str, str | None],
    lat: float | None,
    lon: float | None,
    keywords: list[str],
    jpeg_quality: int = 95,
) -> None:
    """Convert a source image to a print-ready sRGB JPEG with EXIF/IPTC/XMP metadata."""
    with Image.open(src_path) as raw_im:
        icc_bytes = raw_im.info.get("icc_profile")
        transposed = ImageOps.exif_transpose(raw_im)
        rgb = _convert_to_srgb(transposed, icc_bytes)
        exif_bytes = _build_exif_bytes(
            raw_im,
            width=rgb.width,
            height=rgb.height,
            dt=dt,
            description=description,
            lat=lat,
            lon=lon,
        )
        srgb_icc = _get_srgb_icc_bytes()
        rgb.save(
            out_path,
            format="JPEG",
            quality=jpeg_quality,
            subsampling=0,
            optimize=True,
            dpi=(300, 300),
            icc_profile=srgb_icc,
            exif=exif_bytes,
        )

    _embed_iptc_xmp_lossless(
        out_path,
        title=title,
        description=description,
        place=place,
        dt=dt,
        keywords=keywords,
    )

    if dt is not None:
        try:
            ts = dt.timestamp()
            os.utime(out_path, (ts, ts))
        except Exception:
            pass


def _resolve_trip_for_photo(
    uid: str,
    dt: datetime | None,
    project: dict[str, Any] | None,
    trip_by_photo_uuid: dict[str, dict[str, Any]] | None,
    trip_projects: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Return the trip project this photo belongs to (for trip exports or yearly trip highlights)."""
    if (project or {}).get("type") == "trip":
        return project
    if (project or {}).get("type") == "yearly":
        if trip_by_photo_uuid and uid in trip_by_photo_uuid:
            return trip_by_photo_uuid[uid]
        if dt is not None and trip_projects:
            day = dt.strftime("%Y-%m-%d")
            for trip in trip_projects:
                start = (trip.get("start_date") or "")[:10]
                end = (trip.get("end_date") or "")[:10]
                if start and end and start <= day <= end:
                    return trip
    return None


def _build_export_filename(
    *,
    index: int,
    total: int,
    dt: datetime | None,
    project: dict[str, Any] | None,
    trip_slug: str,
    place: dict[str, str | None],
    used_names: set[str],
) -> str:
    """
    Build a concise, chronologically sortable filename suited for default printer backprints.
    - Trip photo (or yearly photo belonging to a trip): YYYY-MM-DD_<Trip_Name>_001.jpg
    - Yearly in-between photo:                          YYYY-MM-DD_<Location>_001.jpg (or YYYY-MM-DD_001.jpg)
    """
    pad = max(3, len(str(max(total, 1))))
    seq = f"{index:0{pad}d}"
    date_part = dt.strftime("%Y-%m-%d") if dt is not None else None

    if trip_slug:
        label = trip_slug
    else:
        label = _slugify_filename_part(place.get("short_label") or "", max_len=24)

    base_parts = [p for p in (date_part, label, seq) if p]
    if len(base_parts) == 1:
        # Neither date nor label available
        base_parts = ["Photo", seq]
    stem = "_".join(base_parts)
    candidate = f"{stem}.jpg"
    suffix = 2
    while candidate.lower() in used_names:
        candidate = f"{stem}_{suffix}.jpg"
        suffix += 1
    used_names.add(candidate.lower())
    return candidate


def _quote_applescript_string(value: str) -> str:
    # Escape backslashes and double quotes for AppleScript string literal.
    return value.replace("\\", "\\\\").replace('"', '\\"')


def album_exists(album_name: str, folder_name: str | None = None) -> bool:
    """Check whether an Apple Photos album (optionally inside a year folder) already exists."""
    album = _quote_applescript_string(album_name)
    if folder_name:
        folder = _quote_applescript_string(folder_name)
        script = f"""
    tell application "Photos"
        if not (exists folder "{folder}") then return "false"
        return (exists album "{album}" of folder "{folder}") as text
    end tell
    """
    else:
        script = f'tell application "Photos" to return (exists album "{album}") as text'
    try:
        proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=15)
        return proc.returncode == 0 and proc.stdout.strip().lower() == "true"
    except Exception:
        return False


def sync_album(
    album_name: str,
    uuids: list[str],
    folder_name: str | None = None,
    *,
    verify_not_movie: bool = False,
) -> dict[str, object]:
    """Create/update a real Apple Photos album by UUID. Returns summary."""
    skipped_movies = 0
    skipped_unavailable = 0
    if verify_not_movie and uuids:
        # HARD GUARDRAIL: Never add videos, hidden/trashed items, or unsaved syndicated items.
        import osxphotos  # type: ignore

        db = osxphotos.PhotosDB()
        by_uuid = {p.uuid: p for p in db.photos(uuid=list(uuids))}
        safe_uuids: list[str] = []
        for u in uuids:
            info = by_uuid.get(u)
            if (
                info is None
                or getattr(info, "intrash", False)
                or getattr(info, "hidden", False)
                or getattr(info, "shared", False)
                or (getattr(info, "syndicated", False) and not getattr(info, "saved_to_library", False))
            ):
                skipped_unavailable += 1
                continue
            if getattr(info, "ismovie", False) or not getattr(info, "isphoto", True):
                skipped_movies += 1
                continue
            safe_uuids.append(u)
        uuids = safe_uuids

    if not uuids:
        return {
            "album": album_name,
            "folder": folder_name,
            "requested": 0,
            "added_reported": 0,
            "added_uuids": [],
            "not_found_uuids": [],
            "synced": 0,
            "skipped": True,
            "skipped_movies": skipped_movies,
            "skipped_unavailable": skipped_unavailable,
        }

    album = _quote_applescript_string(album_name)
    folder = _quote_applescript_string(folder_name) if folder_name else None

    if folder:
        target_setup = f"""
        if not (exists folder "{folder}") then
            make new folder named "{folder}"
        end if
        set targetFolder to folder "{folder}"
        if not (exists album "{album}" of targetFolder) then
            make new album named "{album}" at targetFolder
        end if
        set targetAlbum to album "{album}" of targetFolder
        """
    else:
        target_setup = f"""
        if not (exists album "{album}") then
            make new album named "{album}"
        end if
        set targetAlbum to album "{album}"
        """

    # Direct O(1) lookup via `media item id "<UUID>/L0/001"` (fast & reliable in macOS Photos;
    # avoids slow/broken `every media item whose id begins with` full-library scans).
    # Batch in chunks of 50 so large albums stay fast and never hit AppleEvent timeouts.
    total_added = 0
    added_uuids: list[str] = []
    chunk_size = 50
    last_out = ""
    last_err = ""

    for i in range(0, len(uuids), chunk_size):
        chunk = uuids[i : i + chunk_size]
        quoted = ", ".join(f'"{_quote_applescript_string(u)}"' for u in chunk)
        script = f"""
    tell application "Photos"
        {target_setup}
        set itemsToAdd to {{}}
        set addedIds to {{}}
        repeat with photoId in {{{quoted}}}
            set foundItem to missing value
            try
                set foundItem to media item id (photoId & "/L0/001")
            on error
                try
                    set foundItem to media item id photoId
                end try
            end try
            if foundItem is not missing value then
                set end of itemsToAdd to foundItem
                set end of addedIds to (photoId as text)
            end if
        end repeat
        if (count of itemsToAdd) > 0 then
            add itemsToAdd to targetAlbum
        end if
        set AppleScript's text item delimiters to linefeed
        return addedIds as text
    end tell
    """
        proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"AppleScript sync failed: {proc.stderr.strip() or proc.stdout.strip()}")
        last_out = proc.stdout.strip()
        last_err = proc.stderr.strip()
        if last_out:
            chunk_added = [line.strip() for line in last_out.splitlines() if line.strip()]
            added_uuids.extend(chunk_added)
            total_added += len(chunk_added)

    added_set = set(added_uuids)
    not_found_uuids = [u for u in uuids if u not in added_set]
    return {
        "album": album_name,
        "folder": folder_name,
        "requested": len(uuids),
        "added_reported": total_added,
        "added_uuids": added_uuids,
        "not_found_uuids": not_found_uuids,
        "skipped_movies": skipped_movies,
        "skipped_unavailable": skipped_unavailable,
        "stdout": last_out,
        "stderr": last_err,
    }
def export_photos_to_folder(
    uuids: list[str],
    dest_dir: str,
    *,
    project: dict[str, Any] | None = None,
    photo_records: dict[str, dict[str, Any]] | None = None,
    trip_by_photo_uuid: dict[str, dict[str, Any]] | None = None,
    trip_projects: list[dict[str, Any]] | None = None,
    jpeg_quality: int = 95,
) -> dict[str, object]:
    """
    Export print-ready sRGB JPEGs for the given UUIDs into dest_dir.
    - Uses Apple Photos edited versions when available (falling back to originals / Photos export).
    - Converts HEIC/Display P3/etc. to high-quality sRGB JPEG (300 DPI, EXIF orientation baked in).
    - Embeds EXIF, GPS, IPTC, and XMP metadata (date, place, trip/project name, Photos caption).
    - Names files descriptively and chronologically for default printer filename backprints:
        Trip (or yearly photo from a trip): YYYY-MM-DD_<Trip_Name>_001.jpg
        Yearly in-between photo:            YYYY-MM-DD_<Location>_001.jpg (or YYYY-MM-DD_001.jpg)
    """
    import osxphotos  # type: ignore

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    db = osxphotos.PhotosDB()

    records = photo_records or {}

    photos_by_uuid: dict[str, Any] = {}
    if uuids:
        for p in db.photos(uuid=list(uuids)):
            photos_by_uuid[p.uuid] = p

    # Resolve ordering chronologically using Apple Photos' date (falling back to DB taken_at).
    ordered_items: list[tuple[str, Any, datetime | None]] = []
    missing: list[str] = []
    for uid in uuids:
        info = photos_by_uuid.get(uid)
        if info is None:
            missing.append(uid)
            continue
        rec = records.get(uid) or {}
        dt = _parse_photo_datetime(info, rec.get("taken_at"))
        ordered_items.append((uid, info, dt))

    ordered_items.sort(key=lambda item: (item[2] is None, item[2] or datetime.max, item[0]))

    copied = 0
    edited_used = 0
    exported_files: list[str] = []
    errors: list[dict[str, str]] = []
    used_names: set[str] = set()
    total_found = len(ordered_items)

    with tempfile.TemporaryDirectory(prefix="photo_curator_export_") as tmp_root:
        tmp_dir = Path(tmp_root)
        for idx, (uid, info, dt) in enumerate(ordered_items, start=1):
            rec = records.get(uid) or {}
            src_path, is_edited = _resolve_source_file(info, tmp_dir)
            if not src_path or not src_path.exists():
                missing.append(uid)
                continue

            matched_trip = _resolve_trip_for_photo(uid, dt, project, trip_by_photo_uuid, trip_projects)
            trip_display, trip_slug = _extract_trip_name(matched_trip) if matched_trip else ("", "")

            place = _extract_place_details(info, rec.get("place_name"))
            photos_title = getattr(info, "title", None) or None
            photos_desc = getattr(info, "description", None) or None
            lat = getattr(info, "latitude", None)
            lon = getattr(info, "longitude", None)
            if lat is None:
                lat = rec.get("lat")
            if lon is None:
                lon = rec.get("lon")

            out_name = _build_export_filename(
                index=idx,
                total=total_found,
                dt=dt,
                project=project,
                trip_slug=trip_slug,
                place=place,
                used_names=used_names,
            )

            # Non-image (e.g. movie) fallback: copy with descriptive stem + original suffix.
            if bool(getattr(info, "ismovie", False)):
                movie_name = Path(out_name).with_suffix(src_path.suffix or ".mov").name
                out_path = dest / movie_name
                try:
                    shutil.copy2(src_path, out_path)
                    copied += 1
                    if is_edited:
                        edited_used += 1
                    exported_files.append(movie_name)
                except Exception as e:
                    errors.append({"uuid": uid, "error": str(e)})
                continue

            description = _build_description_text(
                trip_display=trip_display,
                place=place,
                dt=dt,
                photos_title=photos_title,
                photos_description=photos_desc,
            )
            title = photos_title or trip_display or place.get("short_label") or None

            kw_raw: list[str] = []
            if trip_display:
                kw_raw.append(trip_display)
            elif (project or {}).get("type") == "yearly":
                year = (project or {}).get("start_date", "")[:4] or (dt.strftime("%Y") if dt else "")
                if year:
                    kw_raw.append(f"Full Year {year}")
            for k in (getattr(info, "keywords", None) or []):
                if k and str(k).strip():
                    kw_raw.append(str(k).strip())
            keywords: list[str] = []
            seen_kw: set[str] = set()
            for k in kw_raw:
                if k.lower() not in seen_kw:
                    seen_kw.add(k.lower())
                    keywords.append(k)

            out_path = dest / out_name
            try:
                _export_single_image_to_print_jpeg(
                    src_path,
                    out_path,
                    dt=dt,
                    title=title,
                    description=description,
                    place=place,
                    lat=lat,
                    lon=lon,
                    keywords=keywords,
                    jpeg_quality=jpeg_quality,
                )
                copied += 1
                if is_edited:
                    edited_used += 1
                exported_files.append(out_name)
            except Exception as e:
                errors.append({"uuid": uid, "error": str(e)})

    return {
        "dest_dir": str(dest),
        "requested": len(uuids),
        "copied": copied,
        "edited_used": edited_used,
        "format": "sRGB JPEG (300 DPI, EXIF/IPTC/XMP)",
        "files": exported_files,
        "missing": missing,
        "errors": errors,
    }
