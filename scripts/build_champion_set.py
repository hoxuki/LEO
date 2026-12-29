"""
build_champion_set.py — a LOCAL-ONLY evaluation set of competition-style
latte art (WBC / World Latte Art Championship / free-pour competition
cups), scraped from web image search.

    pip install ddgs
    python scripts/build_champion_set.py                 # scrape + dedupe
    python scripts/build_champion_set.py --sheets        # contact sheets to review by hand

LICENSING. These images are copyrighted by their photographers and event
organisers. They are for local evaluation only: they are written under
``data/scraped/champion/`` (``data/`` is git-ignored), must never be
committed or redistributed, and must never be trained into shipped
weights. The benchmark code reads them only to report a separate
"champion" column.

Pipeline: every query's hits are downloaded (best effort), decoded,
shrunk to at most 1024 px, and de-duplicated with a 64-bit perceptual
(DCT) hash — against each other and against every image in
``data/pours`` so an image the grader trained on can never count as a
champion test image. A manifest (``manifest.csv``: id, query, url,
phash) records the provenance. Review by hand afterwards: drop non-latte
images, side views and multi-cup shots, then label the survivors in
``labels.csv`` (see ``latte_coach.model.benchmark``).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data" / "scraped" / "champion"
QUERIES = [
    "world latte art championship",
    "WBC latte art",
    "world latte art championship winner cup",
    "free pour latte art competition",
    "latte art championship free pour",
    "winged tulip latte art top down",
    "swan rosetta latte art",
    "latte art competition tulip",
    "latte art throwdown winner",
    "complex free pour latte art",
]
MAX_SIDE = 1024
HAMMING_DUP = 8          # phash bits that may differ for "the same photo"


def phash(img_bgr: np.ndarray) -> int:
    """64-bit DCT perceptual hash (grey 32x32 -> top-left 8x8 DCT vs its
    median). Robust to rescaling and recompression."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    med = np.median(d[1:])
    bits = d > med
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _download(url: str, timeout: float = 15.0) -> bytes:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (LEO local eval set)"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read(8_000_000)


def _decode(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 160:
        return None
    s = MAX_SIDE / max(img.shape[:2])
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def reference_hashes(root: Path = ROOT / "data" / "pours" / "images") -> list:
    """phashes of every training pour (dedupe target)."""
    out = []
    for p in sorted(root.glob("*.jpg")):
        img = cv2.imread(str(p))
        if img is not None:
            out.append(phash(img))
    return out


def scrape(queries=QUERIES, per_query: int = 40, out: Path = OUT) -> int:
    try:
        from ddgs import DDGS
    except ImportError:
        print("needs the search client:  pip install ddgs")
        return 0
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    rows = []
    if manifest.exists():
        rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    seen = [int(r["phash"]) for r in rows]
    refs = reference_hashes()
    seen_urls = {r["url"] for r in rows}
    n_new = dup_train = dup_self = 0
    with DDGS() as ddgs:
        for q in queries:
            try:
                hits = list(ddgs.images(q, max_results=per_query))
            except Exception as exc:                    # rate limits etc.
                print(f"  {q!r}: search failed ({exc})")
                continue
            for hit in hits:
                url = hit.get("image") or ""
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                try:
                    img = _decode(_download(url))
                except Exception:
                    continue
                if img is None:
                    continue
                h = phash(img)
                if any(hamming(h, r) <= HAMMING_DUP for r in refs):
                    dup_train += 1
                    continue
                if any(hamming(h, s) <= HAMMING_DUP for s in seen):
                    dup_self += 1
                    continue
                cid = f"c{len(rows):04d}"
                cv2.imwrite(str(img_dir / f"{cid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append({"id": cid, "query": q, "url": url, "phash": str(h)})
                seen.append(h)
                n_new += 1
            print(f"  {q!r}: {len(hits)} hits, {n_new} kept so far", flush=True)
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "query", "url", "phash"])
        w.writeheader()
        w.writerows(rows)
    print(f"{n_new} new images ({dup_train} duplicates of training pours, "
          f"{dup_self} of each other) -> {img_dir}")
    print("LOCAL EVALUATION ONLY: copyrighted images - never commit, "
          "redistribute or train shipped weights on them.")
    return n_new


def sheets(out: Path = OUT, tile: int = 300, per: int = 12) -> int:
    """Numbered contact sheets for the hand review."""
    ids = sorted(p.stem for p in (out / "images").glob("*.jpg"))
    sheet_dir = out / "sheets"
    sheet_dir.mkdir(exist_ok=True)
    cols = 4
    for k in range(0, len(ids), per):
        tiles = []
        for cid in ids[k:k + per]:
            img = cv2.imread(str(out / "images" / f"{cid}.jpg"))
            h, w = img.shape[:2]
            s = max(h, w)
            sq = np.zeros((s, s, 3), np.uint8)
            sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
            t = cv2.resize(sq, (tile, tile), interpolation=cv2.INTER_AREA)
            cv2.rectangle(t, (0, 0), (70, 20), (0, 0, 0), -1)
            cv2.putText(t, cid, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        while len(tiles) % cols:
            tiles.append(np.zeros((tile, tile, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(str(sheet_dir / f"sheet_{k // per:02d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return len(ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--per-query", type=int, default=40)
    ap.add_argument("--sheets", action="store_true", help="only write review sheets")
    args = ap.parse_args()
    if not args.sheets:
        scrape(per_query=args.per_query)
    n = sheets()
    print(f"{n} images in review sheets under {OUT / 'sheets'}")


if __name__ == "__main__":
    main()
