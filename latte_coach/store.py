"""
store.py — the local pour store: persistent, standalone, no backend.

Every pour saved in the app lands here as an image + a CSV row, so the
journal survives restarts and the training set grows on this machine.
(Optionally each save is also mirrored to Google Drive — see
``latte_coach.cloud`` — and ``import_pour`` brings those back.) The CSV doubles as the retraining history file:
its ``filename``/``label``/``rating``/score columns are exactly what
``latte_coach.model.retrain --history-csv`` expects, so retraining on
your own logged pours is just:

    python -m latte_coach.model.retrain \
        --history-csv data/journal/pours.csv --images-dir data/journal/images

Layout:
    data/journal/
        pours.csv           one row per saved pour
        images/<id>.jpg     the pour photo (also the training image)
        drills.csv          one row per logged Spout Trainer drill
"""
from __future__ import annotations

import csv
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from latte_coach.model.dataset import SCORE_COLUMNS

STORE_ROOT = Path("data/journal")

# Pour/drill ids are filenames: letters, digits, _ . - only, no leading dot.
# Anything else (e.g. "../x" arriving from a remote sheet) is refused so an
# id can never name a path outside the journal.
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
_FORMULA_PREFIX = ("=", "+", "-", "@", chr(9), chr(13))
_write_lock = threading.RLock()     # Streamlit sessions share one process


def safe_id(pour_id) -> Optional[str]:
    """``pour_id`` if it is a well-formed id, else None."""
    s = str(pour_id or "").strip()
    return s if _ID_RE.match(s) else None


def _cell(value):
    """A CSV-safe value: free text can never start a spreadsheet formula."""
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return value
    text = str(value).replace(chr(13), " ").replace(chr(10), " ")
    return "'" + text if text.startswith(_FORMULA_PREFIX) else text

# Superset of the journal fields (journal.FIELDS uses "design"; the training
# pipeline uses "label" — the store carries both so each consumer just works).
# ``count_poured`` is the barista's own tier / leaf count, asked (optionally)
# when a Tulip, Rosetta or Swan is saved: real element labels for the count
# benchmark (``latte_coach.model.benchmark.load_journal_counts``). A file
# with the older header is migrated on the next save (see ``_append``).
STORE_FIELDS = ["id", "filename", "timestamp", "barista", "design", "label",
                "rating", "overall", *SCORE_COLUMNS, "count_poured"]

# Spout Trainer drills: no photo, no scores — a route, how faithfully it was
# followed, the conditions (tempo, tracking mode), and — for drills played
# on the phone screen — the rhythm-game result.
DRILL_FIELDS = ["id", "timestamp", "barista", "design", "fidelity", "tracked",
                "tempo", "mode", "steps", "duration", "finished",
                "score", "combo", "accuracy", "grade", "wiggle_hz", "rhythm"]
_DRILL_FLOATS = ("fidelity", "tracked", "tempo", "duration", "accuracy",
                 "wiggle_hz", "rhythm")
_DRILL_INTS = ("steps", "score", "combo")

# Parsed CSVs keyed by (mtime, size): a rerun of the app reads the journal
# from memory; the store's own writers invalidate on write.
_READ_CACHE: Dict[str, Tuple[tuple, list]] = {}


def _read_cached(path: Path, parse) -> list:
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return []
    key = (st.st_mtime_ns, st.st_size)
    hit = _READ_CACHE.get(str(path))
    if hit is not None and hit[0] == key:
        return hit[1]
    rows = parse(path)
    _READ_CACHE[str(path)] = (key, rows)
    return rows


def _invalidate(path: Path) -> None:
    _READ_CACHE.pop(str(Path(path)), None)


def _csv_path(root: Path) -> Path:
    return Path(root) / "pours.csv"


def images_dir(root: Path = STORE_ROOT) -> Path:
    return Path(root) / "images"


def _existing_ids(root: Path) -> set:
    path = _csv_path(root)
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as fh:
        return {r.get("id", "") for r in csv.DictReader(fh)}


def _unique_id(ts: int, root: Path) -> str:
    """``<timestamp>_<nnn>``: the millisecond suffix makes ids unique per
    save, and a bump past any id already in the journal (or on disk)
    covers two saves in the same millisecond."""
    taken = _existing_ids(root)
    n = int(time.time() * 1000) % 1000
    for _ in range(1000):
        pour_id = f"{ts}_{n:03d}"
        if pour_id not in taken and not (images_dir(root) / f"{pour_id}.jpg").exists():
            return pour_id
        n = (n + 1) % 1000
    return f"{ts}_{int(time.time() * 1000) % 1000:03d}_{len(taken)}"


def save_pour(entry: dict, image_bgr=None, root: Path = STORE_ROOT) -> str:
    """Persist one journal entry (plus its photo) and return the pour id.

    ``entry`` is a journal-shaped dict (``journal.entry_from_results``);
    ``image_bgr`` is the analyzed OpenCV image, saved as the training photo.
    """
    root = Path(root)
    images_dir(root).mkdir(parents=True, exist_ok=True)
    ts = int(entry.get("timestamp") or time.time())

    encoded = None
    if image_bgr is not None:
        import cv2
        ok, buf = cv2.imencode(".jpg", image_bgr)
        if ok:
            encoded = buf.tobytes()

    # Choosing the id and appending the row happen under one lock, so two
    # sessions saving at the same instant can never be handed the same id.
    with _write_lock:
        pour_id = _unique_id(ts, root)
        filename = ""
        if encoded is not None:
            filename = f"{pour_id}.jpg"
            (images_dir(root) / filename).write_bytes(encoded)
        row = {f: "" for f in STORE_FIELDS}
        row.update({k: _cell(v) for k, v in entry.items() if k in STORE_FIELDS})
        row.update({"id": pour_id, "filename": filename, "timestamp": ts,
                    "label": _cell(entry.get("design", ""))})
        _append(_csv_path(root), STORE_FIELDS, row)
    return pour_id


def _append(path: Path, fields: List[str], row: dict) -> None:
    """Append one CSV row, serialised across the process's threads. A file
    written with an older, shorter header is rewritten once with the
    current columns (missing cells empty) so new columns are never lost."""
    with _write_lock:
        new_file = not path.exists()
        if not new_file:
            _migrate_header(path, fields)
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        _invalidate(path)


def _migrate_header(path: Path, fields: List[str]) -> bool:
    """Rewrite ``path`` with ``fields`` as its header when the stored header
    differs (atomically, next to the file). Returns True when rewritten."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        if header == fields:
            return False
        rows = list(reader)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({f: r.get(f, "") or "" for f in fields})
    os.replace(tmp, path)
    return True


def import_pour(pour_id: str, entry: dict, image_bytes: Optional[bytes] = None,
                root: Path = STORE_ROOT, check_duplicate: bool = True) -> str:
    """Add a pour that already has an id and an encoded photo (e.g. pulled
    from the Drive backup). Skips silently if the id is already present
    (``check_duplicate=False`` when the caller has already deduplicated)."""
    if safe_id(pour_id) is None:
        raise ValueError(f"refusing malformed pour id {pour_id!r}")
    root = Path(root)
    images_dir(root).mkdir(parents=True, exist_ok=True)
    path = _csv_path(root)
    if check_duplicate and path.exists():
        with path.open(newline="", encoding="utf-8") as fh:
            if any(r.get("id") == pour_id for r in csv.DictReader(fh)):
                return pour_id
    filename = ""
    if image_bytes:
        filename = f"{pour_id}.jpg"
        (images_dir(root) / filename).write_bytes(image_bytes)
    row = {f: "" for f in STORE_FIELDS}
    row.update({k: _cell(v) for k, v in entry.items() if k in STORE_FIELDS})
    try:
        ts = int(float(entry.get("timestamp") or 0)) or int(time.time())
    except (TypeError, ValueError):
        ts = int(time.time())
    row.update({"id": pour_id, "filename": filename, "timestamp": ts,
                "label": _cell(entry.get("design", ""))})
    _append(path, STORE_FIELDS, row)
    return pour_id


def _parse_entries(path: Path) -> List[dict]:
    from latte_coach.journal import _coerce

    out = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            entry = _coerce(row)
            if entry is None:
                continue
            entry["id"] = row.get("id", "")
            entry["filename"] = row.get("filename", "")
            out.append(entry)
    return sorted(out, key=lambda e: e["timestamp"])


def load_entries(root: Path = STORE_ROOT) -> List[dict]:
    """All saved pours as journal-shaped entries (plus ``id``/``filename``),
    oldest first. Missing/corrupt rows are skipped, never raised. Cached
    until the file changes; callers get their own copies of the rows."""
    return [dict(e) for e in _read_cached(_csv_path(root), _parse_entries)]


def image_path(pour_id: str, root: Path = STORE_ROOT) -> Optional[Path]:
    """Path to a saved pour's photo, or None if it has none."""
    if safe_id(pour_id) is None:
        return None
    p = images_dir(root) / f"{pour_id}.jpg"
    return p if p.exists() else None


def delete_pour(pour_id: str, root: Path = STORE_ROOT) -> bool:
    """Remove one pour (row + photo). Returns True if a row was removed."""
    path = _csv_path(root)
    if not path.exists() or safe_id(pour_id) is None:
        return False
    with _write_lock:
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        kept = [r for r in rows if r.get("id") != pour_id]
        if len(kept) == len(rows):
            return False
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=STORE_FIELDS,
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(kept)
        _invalidate(path)
    img = images_dir(root) / f"{pour_id}.jpg"
    if img.exists():
        img.unlink()
    return True


def count(root: Path = STORE_ROOT) -> int:
    return len(load_entries(root))


def count_stamp(root: Path = STORE_ROOT) -> tuple:
    """A cheap fingerprint of the journal files (mtime + size of the pours
    and drills CSVs) — changes whenever either file does."""
    out = []
    for path in (_csv_path(root), _drills_path(root)):
        try:
            st = Path(path).stat()
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


# ── Spout Trainer drills ───────────────────────────────────────────────────
def _drills_path(root: Path) -> Path:
    return Path(root) / "drills.csv"


def save_drill(drill: dict, root: Path = STORE_ROOT) -> str:
    """Persist one drill (``design``, ``fidelity``, ``tracked``, ``tempo``,
    ``mode``, ``steps``, ``duration``, ``finished``, optional ``barista`` /
    ``timestamp`` and, from the on-screen trainer, ``score`` / ``combo`` /
    ``accuracy`` / ``grade`` / ``wiggle_hz`` / ``rhythm``) and return its id."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ts = int(drill.get("timestamp") or time.time())
    drill_id = f"d{ts}_{int(time.time() * 1000) % 1000:03d}"
    row = {f: "" for f in DRILL_FIELDS}
    row.update({k: _cell(v) for k, v in drill.items() if k in DRILL_FIELDS})
    row.update({"id": drill_id, "timestamp": ts,
                "finished": int(bool(drill.get("finished", True)))})
    _append(_drills_path(root), DRILL_FIELDS, row)
    return drill_id


def _parse_drills(path: Path) -> List[dict]:
    out = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                entry = {
                    "id": row.get("id", ""),
                    "timestamp": int(float(row.get("timestamp", ""))),
                    "barista": row.get("barista", "") or "",
                    "design": row.get("design", "") or "",
                    "mode": row.get("mode", "") or "",
                    "grade": row.get("grade", "") or "",
                    "finished": bool(int(float(row.get("finished") or 1))),
                }
                for f in _DRILL_INTS:
                    entry[f] = int(float(row.get(f) or 0))
                for f in _DRILL_FLOATS:
                    entry[f] = float(row.get(f) or 0.0)
            except (TypeError, ValueError):
                continue
            out.append(entry)
    return sorted(out, key=lambda e: e["timestamp"])


def load_drills(root: Path = STORE_ROOT) -> List[dict]:
    """All logged drills, typed, oldest first. Corrupt rows are skipped;
    columns older files lack read back as 0 / ''. Cached until the file
    changes; callers get their own copies of the rows."""
    return [dict(d) for d in _read_cached(_drills_path(root), _parse_drills)]


def count_drills(root: Path = STORE_ROOT) -> int:
    return len(load_drills(root))
