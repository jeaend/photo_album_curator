# Photo Book Curator (Local macOS)

A local, privacy-first macOS web app that reads from Apple Photos, scores and groups images, streams scan progress in real time, and writes curated real Apple Photos albums (plus optional print-ready folder exports).

## What it does

- **Declutter mode** (separate from photo books): pick a Month, Week, or Custom date range (with `◀ Prev` / `Next ▶` stepping) to find screenshots, OpenCLIP-detected random stuff/documents/labels, and blurry still photos. Never touches videos, protects Apple Photos Favorites, supports Personal/Shared Library filtering, and safely stages candidates into a **`Curator - To Delete`** Apple Photos album (never deletes files directly).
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
    main.py           # FastAPI app, Photo Books & Declutter REST + SSE endpoints
    db.py             # SQLite schema, migrations & CRUD helpers
    photos_reader.py  # osxphotos querying (still photos only), scope filtering, thumbnails
    analyzer.py       # OpenCV sharpness/exposure + OpenCLIP clustering & clutter scoring
    recommender.py    # Print-count suggestion & yearly balance logic
    trip_discovery.py # Trip discovery across DB projects, export folders & Photos albums
    photos_sync.py    # AppleScript album sync & print-ready sRGB JPEG export (EXIF/IPTC/XMP)
  frontend/
    index.html        # Photo Books & Declutter UI, masonry grid, arrow-key triage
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

### 1. Declutter mode (recommended first)

Switch to **Declutter** in the top-right header to thin out screenshots, random photos of stuff (receipts, labels, documents, objects), and blurry shots before curating photo books:

1. Pick a **Month**, **Week**, or **Custom** timeframe (use **◀ Prev** / **Next ▶** to step through the year).
2. Choose **Library** scope: **Both**, **Personal only**, or **Shared only**. Apple Photos **Favorites** are protected by default, and **videos are never included**.
3. Click **Scan timeframe** to stream local clutter scoring (screenshots + OpenCLIP text/product/object detection + blur).
4. Triage from the **Review candidate** card (sorted most likely clutter first): `→` **Keep in library**, `←` **Stage to delete**, `↓` **Undo**. On the **Screenshots** tab you can also bulk-stage all unreviewed screenshots in one click.
5. Click **Sync to "Curator - To Delete"** to add staged photos to a personal album in Apple Photos.
6. When ready in Apple Photos, open **Curator - To Delete** (set Photos' top-left library filter to **Both Libraries** if including shared photos), review once, and press **`⌘A`** then **`⌘⌫`** (**Command + Delete/Backspace key**, *not* `⌘D`) to move them to Recently Deleted.

### 2. Photo Books mode (Trip & Yearly projects)

1. Click **New project** and choose **Trip book** (date range + optional location radius) or **Yearly book** (year dropdown — shows detected trips from DB projects, export folders, and Apple Photos albums whose dates will be excluded).
2. Use **Rename** (trip projects) or **Delete** next to the project selector anytime; deleting a project only removes it from the local curator DB and leaves exported folders and Apple Photos albums untouched.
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
- `GET /api/declutter/photos` - list analyzed still photos in a timeframe with declutter status & clutter scores
- `GET /api/declutter/scan-stream` - SSE stream analyzing still photos in a timeframe for screenshots, random stuff, and blur (videos excluded)
- `PATCH /api/declutter/triage` - mark a photo `keep`, `trash`, or `unreviewed` in Declutter mode
- `POST /api/declutter/bulk-triage` - bulk-stage photos (e.g., all unreviewed screenshots in a timeframe)
- `POST /api/declutter/sync-photos` - stage `trash` photos into `Curator - To Delete` album in Apple Photos (verifies zero videos)

## Notes / guardrails

- **Still photos only (never touches videos)**: all queries enforce `movies=False` / `not ismovie`, and Declutter re-verifies zero videos before syncing to Apple Photos.
- **Read-only on Apple Photos**: no files are moved or deleted inside the Photos library. Declutter only stages candidates into a personal **`Curator - To Delete`** album; Apple Photos **Favorites** are protected by default.
- **iCloud Shared Photo Library**: `Curator - To Delete` is a personal album only you see. Deleting a Shared Library photo inside Apple Photos moves it to Recently Deleted for whoever originally added that photo.
- **Deleting a project is local-only**: removing a project only removes it from `~/.photo_curator/cache.sqlite` — Apple Photos albums, already-exported folders, and the shared thumbnail/analysis cache stay untouched.
- **100% local & private**: no photo uploads to external services. Thumbnails and analysis cache live in `~/.photo_curator/`.
- iCloud-optimized assets may not have local originals; thumbnail/export falls back where possible.
- Sync only adds photos to the target album; un-keeping or un-staging a photo later does not remove it from the Photos album automatically.

## Troubleshooting

- **No photos found**: confirm date range and location radius; try widening radius or disabling location filter. For yearly projects, verify trip date ranges aren't covering the whole year.
- **Thumbnails missing**: ensure Full Disk Access is granted; some cloud-only items may not be locally available.
- **Sync fails**: grant Automation permission for terminal -> Photos and make sure Photos app is installed/enabled.
- **CLIP slow on first run**: model weights download + first inference can take a while; subsequent runs use cached analysis.
