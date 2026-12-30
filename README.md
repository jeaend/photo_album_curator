# Photo Book Curator (Local macOS)

A local, privacy-first macOS web app that reads from Apple Photos, scores and groups images, streams scan progress in real time, and writes curated real Apple Photos albums (plus optional print-ready folder exports).

## What it does

- **Trip projects**: filter by date range + optional location radius, score photos, collapse near-duplicates, and triage to a target print count.
- **Yearly book projects**: pick a year from a dropdown and scan only the days not already covered by trips (detected automatically from trip projects, exported `<year>/<Trip_Name>_<start>_<end>/` folders, and matching Apple Photos albums), balancing picks across months and sources.
- **Tinder-style triage**: one unreviewed stack winner at a time with quality badges and decision buttons; SSE-scanned photos appear in the grid below without stealing focus.
- **One-hand triage**: `→` keep, `←` reject, `↑` maybe, `↓` undo/step back.
- **Apple Photos sync**: creates/updates a year folder and a real Photos album inside it via AppleScript.
- **Export folders** (print-ready copy): `exports/<year>/<album_name>/`, using the same name as the Photos album.

## Project structure

```text
photo-curator/
  backend/
    main.py           # FastAPI app, REST + SSE endpoints
    db.py             # SQLite schema & CRUD helpers
    photos_reader.py  # osxphotos querying, scope filtering, thumbnails
    analyzer.py       # OpenCV sharpness/exposure + OpenCLIP clustering
    recommender.py    # Print-count suggestion & yearly balance logic
    photos_sync.py    # AppleScript folder/album creation & file export
  frontend/
    index.html        # Live scan UI, masonry grid, arrow-key triage
  exports/            # Created on export (gitignored)
  requirements.txt
```

Local cache (created automatically):

```text
~/.photo_curator/
  cache.sqlite
  thumbnails/         # 400px JPEG thumbnails keyed by Apple Photos UUID
```

## Setup (macOS)

### 1. Python environment

```bash
cd photo-curator
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Notes:
- `open-clip-torch` and `torch` are used for embeddings/duplicate clustering. First run may download model weights.
- If you don't want CLIP initially, you can still run scans; the app falls back (no embedding clustering) when embeddings fail.

### 2. macOS permissions

Grant **Full Disk Access** (or Photos access, depending on macOS version) to the terminal/app running Python so `osxphotos` can read:

`~/Pictures/Photos Library.photoslibrary`

System Settings → Privacy & Security → Full Disk Access.

Also allow Automation permission prompts when syncing albums to Photos (AppleScript / `osascript`).

### 3. Run

```bash
cd photo-curator
source .venv/bin/activate
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Open: http://127.0.0.1:8000

## Usage

1. Click **New project**.
2. Choose **Trip book** (date range + optional location radius) or **Yearly book** (year dropdown).
3. Click **Resume scan** to continue scanning only photos not yet scanned for this project, or **Fresh scan** to re-check the whole scope. Your keep/maybe/reject decisions are preserved.
4. Triage from the **Current photo** card at the top (one unreviewed stack winner at a time, with Keep / Maybe / Reject / Undo buttons or arrow keys). The full grid sits below when you scroll down; stack losers stay hidden everywhere. Click a stack badge to compare and swap the winner — choosing a winner, or deciding Keep/Maybe/Reject on the shown winner, automatically rejects all other photos in that stack.
5. Click **Sync to Photos** to create/update the year folder and album with kept photos.
6. Optionally click **Choose export spot…** to pick a base folder in Finder (saved locally for future exports). Click **Use default** to go back to `photo-curator/exports/`.
7. Click **Export folder** to export kept photos as print-ready sRGB JPEGs (with Apple Photos edits applied and EXIF/IPTC/XMP metadata embedded) to `<base>/<year>/<album_name>/`.

## Naming

Trip and yearly projects use one consistent name for the project, the Apple Photos album, and the export folder:

- **Trip project**: `<Trip_Name>_<YYYY-MM-DD>_<YYYY-MM-DD>`
  - example: `Trip_Name_2026-11-25_2026-12-13`
- **Yearly project**: `Full_Year_YYYY`
  - example: `Full_Year_2026`

In Apple Photos, albums live inside a folder named for the year (`YYYY`), e.g. `2026` → `Trip_Name_2026-11-25_2026-12-13` or `Full_Year_2026`.

Export folders follow the same pattern: `exports/2026/Trip_Name_2026-11-25_2026-12-13/` or `exports/2026/Full_Year_2026/`.

Exported files are print-ready sRGB JPEGs (300 DPI, Apple Photos edits applied, EXIF/IPTC/XMP date, location, and caption embedded) with concise, chronological filenames suited for default photo-lab filename backprints:
- **Trip** (and yearly photos belonging to a trip): `<YYYY-MM-DD>_<Trip_Name>_001.jpg` (e.g. `2026-12-25_PEC_Christmas_001.jpg`)
- **Yearly in-between**: `<YYYY-MM-DD>_<Location>_001.jpg` (e.g. `2026-04-12_San_Francisco_001.jpg`, or `2026-04-12_001.jpg` if no location)

## API (MVP)

- `GET /api/health` - health check
- `GET /api/projects` - list projects with progress
- `GET /api/years/{year}/trips` - discover trips overlapping a year across DB projects, export folders, and Apple Photos albums
- `POST /api/projects` - create/update project
- `GET /api/projects/{id}` - get project
- `PATCH /api/projects/{id}` - rename project (re-applies canonical date suffix)
- `DELETE /api/projects/{id}` - delete project from local curator DB (leaves exported folders & Photos albums untouched)
- `GET /api/projects/{id}/photos` - list project photos
- `GET /api/projects/{id}/balance` - yearly balance summary
- `GET /api/scan-stream?project_id=...&resume=true` - SSE scan stream
- `GET /api/photos/{uuid}/thumb` - cached thumbnail
- `PATCH /api/projects/{id}/triage` - set keep/maybe/reject/unreviewed
- `POST /api/projects/{id}/stack-winner` - override duplicate stack winner
- `POST /api/projects/{id}/targets` - update target range / pacing preset
- `POST /api/projects/{id}/sync-photos` - sync keep set to Apple Photos folder/album
- `GET /api/export-location` - get saved export base folder
- `POST /api/export-location/pick` - open Finder folder picker and save base folder
- `DELETE /api/export-location` - reset export base to default
- `POST /api/projects/{id}/export` - export keep set to folder

## Notes / guardrails

- Read-only access to Apple Photos library data (no file moves/deletes inside the Photos library).
- No photo uploads to external services.
- Thumbnails/analysis cache are stored locally in `~/.photo_curator/`.
- iCloud-optimized assets may not have local originals; thumbnail/export falls back where possible.
- Sync only adds kept photos to the album; un-keeping a photo later does not remove it automatically.

## Troubleshooting

- **No photos found**: confirm date range and location radius; try widening radius or disabling location filter. For yearly projects, verify trip date ranges aren't covering the whole year.
- **Thumbnails missing**: ensure Full Disk Access is granted; some cloud-only items may not be locally available.
- **Sync fails**: grant Automation permission for terminal -> Photos and make sure Photos app is installed/enabled.
- **CLIP slow on first run**: model weights download + first inference can take a while; subsequent runs use cached analysis.
