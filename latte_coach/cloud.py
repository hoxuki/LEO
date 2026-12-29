"""
cloud.py — optional Google Drive backup of saved pours.

The local journal (``latte_coach.store``) is always the source of truth.
When ``POUR_WEBHOOK_URL`` points at the Apps Script web app in
``integrations/apps_script.gs``, every saved pour is also mirrored to the
user's Drive folder (photo + labels), and ``pull`` brings the whole folder
back down into ``data/journal/`` so pours from several machines or phones
can be pooled for retraining:

    python scripts/fetch_drive.py
    python -m latte_coach.model.retrain --history-csv data/journal/pours.csv \\
        --images-dir data/journal/images

Pure standard library (urllib).
"""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from latte_coach import store
from latte_coach.model.dataset import SCORE_COLUMNS

SECRET_KEY = "POUR_WEBHOOK_URL"
TOKEN_KEY = "POUR_WEBHOOK_TOKEN"          # optional shared secret (see apps_script.gs)
SECRETS_FILE = Path(".streamlit/secrets.toml")
BACKUP_MAX_SIDE = 1600                    # the backup copy is for training, not printing


class CloudError(RuntimeError):
    """The backup endpoint refused or the network failed."""


# ── configuration ──────────────────────────────────────────────────────────
def _from_env(key: str = SECRET_KEY) -> str:
    return os.environ.get(key, "").strip()


def _from_file(key: str = SECRET_KEY) -> str:
    try:                                            # CLI scripts
        import tomllib
        with SECRETS_FILE.open("rb") as fh:
            return str(tomllib.load(fh).get(key, "") or "").strip()
    except Exception:
        return ""


def webhook_url() -> str:
    """The backup endpoint: environment variable, then
    .streamlit/secrets.toml. Empty string = backup disabled."""
    return _from_env() or _from_file()


def webhook_token() -> str:
    """Optional shared secret the script checks (its TOKEN property)."""
    return _from_env(TOKEN_KEY) or _from_file(TOKEN_KEY)


def _with_token(url: str, extra: str = "") -> str:
    sep = "&" if "?" in url else "?"
    parts = [extra] if extra else []
    tok = webhook_token()
    if tok:
        parts.append("token=" + urllib.parse.quote(tok))
    return url + (sep + "&".join(parts) if parts else "")


# ── push: one saved pour -> Drive ──────────────────────────────────────────
def build_payload(entry: dict, pour_id: str,
                  image_bgr: Optional[np.ndarray] = None,
                  filename: Optional[str] = None) -> Dict:
    """The JSON the Apps Script expects for one journal entry."""
    payload = {
        "id": pour_id,
        "filename": filename or f"{pour_id}.jpg",
        "timestamp": int(entry.get("timestamp") or 0),
        "barista": entry.get("barista") or "",
        "label": entry.get("design") or "",
        "rating": entry.get("rating") if entry.get("rating") not in ("", None) else "",
        "overall": entry.get("overall"),
    }
    for col in SCORE_COLUMNS:
        payload[col] = entry.get(col, "")
    tok = webhook_token()
    if tok:
        payload["token"] = tok
    if image_bgr is not None:
        import cv2
        h, w = image_bgr.shape[:2]
        scale = BACKUP_MAX_SIDE / max(h, w)
        if scale < 1.0:                     # cap the backup copy's size
            image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            payload["imageBase64"] = base64.b64encode(buf.tobytes()).decode("ascii")
    return payload


_HTTP_HINTS = {
    401: "Google refused the call (401). In the Apps Script editor: Deploy → "
         "Manage deployments → edit → New version → Who has access: Anyone.",
    403: "Google refused the call (403). Check the deployment's 'Who has "
         "access' is Anyone and that you authorised the script.",
    404: "That web-app URL no longer exists (404). A new deployment was "
         "probably created — paste its URL into POUR_WEBHOOK_URL "
         "(environment or .streamlit/secrets.toml).",
}


def _open(req: urllib.request.Request, timeout: float) -> bytes:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        raise CloudError(_HTTP_HINTS.get(exc.code, f"HTTP error {exc.code}: {exc.reason}")) from exc
    except urllib.error.URLError as exc:
        raise CloudError(f"network error: {exc.reason}") from exc
    except Exception as exc:
        raise CloudError(f"network error: {exc}") from exc


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    return _open(urllib.request.Request(url, headers={"User-Agent": "LEO/1.0"}), timeout)


def _http_post_json(url: str, payload: dict, timeout: float = 30.0) -> bytes:
    body = json.dumps(payload).encode("utf-8")
    return _open(urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "LEO/1.0"}), timeout)


def _parse(raw: bytes) -> dict:
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise CloudError("The backup endpoint did not answer with JSON — is "
                         "the Apps Script deployed as a web app with access "
                         "set to 'Anyone'?") from exc
    if isinstance(data, dict) and data.get("status") == "error":
        raise CloudError(str(data.get("message") or "endpoint error"))
    return data


def upload_pour(url: str, payload: dict, timeout: float = 30.0) -> dict:
    """POST one pour. Returns the endpoint's JSON (status success/duplicate)."""
    try:
        data = _parse(_http_post_json(url, payload, timeout))
    except CloudError:
        raise
    except Exception as exc:
        raise CloudError(f"network error: {exc}") from exc
    if data.get("status") not in ("success", "duplicate"):
        raise CloudError(str(data.get("message") or data))
    return data


# ── pull: Drive -> the local journal ───────────────────────────────────────
def list_remote(url: str, timeout: float = 30.0) -> List[dict]:
    data = _parse(_http_get(_with_token(url, "list=1"), timeout))
    rows = data.get("pours", []) if isinstance(data, dict) else data
    return [r for r in rows if isinstance(r, dict)]


def download_image(url: str, file_id: str, timeout: float = 60.0) -> bytes:
    data = _parse(_http_get(_with_token(url, "image=" + urllib.parse.quote(str(file_id))), timeout))
    return base64.b64decode(data.get("base64", ""))


def tidy_remote(url: str, timeout: float = 120.0) -> int:
    """Ask the script to file root-level photos into images/<Design>/.
    Returns how many it moved."""
    data = _parse(_http_get(_with_token(url, "tidy=1"), timeout))
    return int(data.get("moved", 0)) if isinstance(data, dict) else 0


def pull(url: str, root: Path = store.STORE_ROOT,
         progress: Optional[Callable[[int, int, str], None]] = None) -> dict:
    """Mirror every pour on Drive that the local journal lacks. Idempotent:
    rows are matched by id. Returns counts."""
    remote = list_remote(url)
    have = {e.get("id") for e in store.load_entries(root)}
    stats = {"remote": len(remote), "new": 0, "skipped": 0, "failed": 0}
    for i, row in enumerate(remote, 1):
        rid = store.safe_id(row.get("id"))          # a hostile row can't name a path
        if not rid or rid in have:
            stats["skipped"] += 1
            continue
        try:
            image = download_image(url, row["fileId"]) if row.get("fileId") else None
            entry = {
                "timestamp": row.get("timestamp"),
                "barista": row.get("barista") or "",
                "design": row.get("label") or row.get("design") or "",
                "rating": row.get("rating"),
                "overall": row.get("overall"),
                **{c: row.get(c) for c in SCORE_COLUMNS},
            }
            store.import_pour(rid, entry, image, root, check_duplicate=False)
            have.add(rid)
            stats["new"] += 1
        except Exception:
            stats["failed"] += 1
        if progress:
            try:
                progress(i, len(remote), rid)
            except Exception:
                pass
    return stats
