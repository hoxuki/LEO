"""Collect openly licensed latte-art photos (CC0, public domain, CC BY only) from Openverse and Wikimedia Commons.

    python -I scripts/fetch_open_photos.py            # search + download what is new
    python -I scripts/fetch_open_photos.py --list     # search only, download nothing

Writes data/open_photos/raw/<id>.<ext> and data/open_photos/manifest.csv (one row per photo: author, licence, page and
file URL; CC BY needs that credit wherever a photo is shown). CC BY-SA is left out on purpose. Re-running skips what is
already there. Nothing here is reviewed: photos are labelled by eye before they are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "open_photos"
FIELDS = ["id", "file", "source", "query", "title", "author", "licence", "licence_url", "page", "url", "width", "height"]
UA = {"User-Agent": "latte-art-photo-survey/1.0"}
MAX_BYTES = 15_000_000
EXT = {b"\xff\xd8\xff": ".jpg", b"\x89PN": ".png", b"RIF": ".webp"}

# query -> pages of 20 (Openverse serves at most 240 results per query, 20 requests a minute)
OPENVERSE = {"latte art rosetta": 2, "rosetta latte": 2, "rosetta coffee": 2, "latte art swan": 1, "swan latte": 1, "swan coffee foam": 1,
             "latte art leaf": 3, "latte art fern": 1, "latte art tulip": 2, "latte art": 12, "cappuccino art": 4, "flat white coffee": 4,
             "coffee foam art": 4}
COMMONS = ["Category:Rosetta latte art", "Category:Latte art", "Category:Animals in latte art", "Category:Hearts in latte art",
           "Category:Latte art with cappuccino", "Category:Latte art with flat white", "Category:Latte art with cafe mocha",
           "Category:Latte art with macchiato", "Category:Latte Art World Championship"]


def get(url: str, limit: int = MAX_BYTES) -> bytes:
    with urlopen(Request(url, headers=UA), timeout=40) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError("too large")
    return data


def text(s) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", str(s or "")))).strip()[:200]


def openverse():
    for q, pages in OPENVERSE.items():
        for page in range(1, pages + 1):
            time.sleep(3.2)
            try:
                d = json.loads(get("https://api.openverse.org/v1/images/?" + urlencode(
                    {"q": q, "license": "cc0,pdm,by", "page_size": 20, "page": page})))
            except (HTTPError, URLError, ValueError) as exc:
                print(f"  openverse '{q}' page {page}: {exc}")
                if getattr(exc, "code", 0) == 429:
                    print("openverse: 429 (too many requests), stopping this source for this run")
                    return                                  # the day's anonymous allowance is used up: stop asking
                break
            for r in d["results"]:
                yield {"source": "openverse/" + r["source"], "query": q, "title": text(r["title"]), "author": text(r["creator"]),
                       "licence": f"{r['license']} {r.get('license_version') or ''}".strip(), "licence_url": r["license_url"],
                       "page": r["foreign_landing_url"], "url": r["url"], "width": r.get("width"), "height": r.get("height")}
            if page >= d.get("page_count", 0):
                break


def commons():
    for cat in COMMONS:
        cont = {}
        while True:
            time.sleep(1)
            try:
                d = json.loads(get("https://commons.wikimedia.org/w/api.php?" + urlencode({
                    "action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": cat, "gcmtype": "file", "gcmlimit": 50,
                    "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 960,
                    "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist", **cont})))
            except (HTTPError, URLError, ValueError) as exc:
                print(f"  commons {cat}: {exc}")
                if getattr(exc, "code", 0) == 429:
                    print("commons: 429 (too many requests), stopping this source for this run")
                    return
                break
            for p in d.get("query", {}).get("pages", {}).values():
                i = (p.get("imageinfo") or [{}])[0]
                m = {k: text(v.get("value")) for k, v in i.get("extmetadata", {}).items()}
                lic = m.get("LicenseShortName", "")
                if i.get("mime") not in ("image/jpeg", "image/png", "image/webp") or not re.fullmatch(
                        r"(CC0.*|Public domain|CC BY \d\.\d.*)", lic) or "SA" in lic:
                    continue
                url, width = i.get("thumburl") or i["url"], i.get("width") or 0
                if width <= 500:                            # too small to use
                    continue
                if width <= 960:                            # no 960 thumbnail exists: the API hands back the original, which
                    orig = i["url"].split("?")[0]           # Wikimedia refuses, so ask for the next standard width down
                    url = orig.replace("/commons/", "/commons/thumb/", 1) + "/500px-" + orig.rsplit("/", 1)[1]
                yield {"source": "commons", "query": cat, "title": text(p["title"]), "author": m.get("Artist", ""), "licence": lic,
                       "licence_url": m.get("LicenseUrl", ""), "page": i["descriptionurl"], "url": url,
                       "width": i.get("width"), "height": i.get("height")}
            cont = d.get("continue") or {}
            if not cont:
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="search only")
    a = ap.parse_args()
    raw, man = OUT / "raw", OUT / "manifest.csv"
    raw.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(man, encoding="utf-8", newline=""))) if man.exists() else []
    pages, sums = {r["page"] for r in rows}, {r["id"] for r in rows}
    found = new = failed = 0
    with open(man, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if not rows:
            w.writeheader()
        for src in (commons, openverse):
            for r in src():
                found += 1
                if r["page"] in pages:
                    continue
                pages.add(r["page"])
                if a.list:
                    print(r["licence"], "|", r["title"], "|", r["page"])
                    continue
                time.sleep(0.6)
                try:
                    data = get(r["url"])
                except (HTTPError, URLError, ValueError, OSError) as exc:
                    failed += 1
                    print(f"  {r['url']}: {exc}")
                    if getattr(exc, "code", 0) == 429:
                        print(f"{src.__name__}: 429 (too many requests), stopping this source for this run")
                        break
                    continue
                pid, ext = hashlib.md5(data).hexdigest()[:12], EXT.get(data[:3])
                if not ext or pid in sums:
                    continue
                sums.add(pid)
                (raw / (pid + ext)).write_bytes(data)
                w.writerow({**r, "id": pid, "file": pid + ext})
                fh.flush()
                new += 1
            print(f"{src.__name__}: {found} results so far, {new} new photos, {failed} failed", flush=True)


if __name__ == "__main__":
    sys.exit(main())
