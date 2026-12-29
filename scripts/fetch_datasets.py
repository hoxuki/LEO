"""
fetch_datasets.py — assemble the latte-art training corpus, standalone.

Downloads the known open-licensed latte-art datasets from GitHub (stdlib
only — no API keys), sorts their images into ``data/raw/<Class>/`` folders,
and optionally weak-labels the lot into a training-ready dataset with the
CV engine.

    python scripts/fetch_datasets.py                 # download + sort
    python scripts/fetch_datasets.py --bootstrap     # ...then build data/pours

An optional scrape mode pulls extra images from web image search (needs
``pip install ddgs``). Scraped images are of unknown copyright — they are
kept out of ``data/raw`` by default and are for personal model-training
use only; do not redistribute them:

    python scripts/fetch_datasets.py --scrape "latte art swan top down" \
        --label Swan --limit 60
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAW_ROOT = ROOT / "data" / "raw"
SCRAPED_ROOT = ROOT / "data" / "scraped"
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# Each source: a GitHub codeload zip + a mapping of folder-prefixes inside
# the zip to this project's canonical pattern classes. Only images under a
# mapped prefix are extracted; everything else in the archive is ignored.
SOURCES = [
    {
        "name": "kerembuekrue-LatteArtClassifier",
        "license": "MIT — github.com/kerembuekrue/LatteArtClassifier",
        "url": ("https://codeload.github.com/kerembuekrue/"
                "LatteArtClassifier/zip/refs/heads/main"),
        # Numeric class folders, verified visually: 0=Heart 1=Tulip
        # 2=Rosetta 3=Swan (Google-scraped, so expect some label noise).
        "prefixes": {
            "LatteArtClassifier-main/data/training_data/0/": "Heart",
            "LatteArtClassifier-main/data/training_data/1/": "Tulip",
            "LatteArtClassifier-main/data/training_data/2/": "Rosetta",
            "LatteArtClassifier-main/data/training_data/3/": "Swan",
            "LatteArtClassifier-main/data/testing_data/0/":  "Heart",
            "LatteArtClassifier-main/data/testing_data/1/":  "Tulip",
            "LatteArtClassifier-main/data/testing_data/2/":  "Rosetta",
            "LatteArtClassifier-main/data/testing_data/3/":  "Swan",
        },
    },
    {
        "name": "mong-head-classification_latte_art",
        "license": "MIT — github.com/mong-head/classification_latte_art",
        "url": ("https://codeload.github.com/mong-head/"
                "classification_latte_art/zip/refs/heads/master"),
        # latte_image/ holds real photos; wrong_art/ holds botched pours —
        # exactly what the under-represented "Failed" class needs. The
        # pca_latte/ folders are PCA reconstructions, not photos: skipped.
        "prefixes": {
            "classification_latte_art-master/latte_image/heart/":   "Heart",
            "classification_latte_art-master/latte_image/tulip/":   "Tulip",
            "classification_latte_art-master/latte_image/rosetta/": "Rosetta",
            "classification_latte_art-master/wrong_art/heart/":     "Failed",
            "classification_latte_art-master/wrong_art/tulip/":     "Failed",
            "classification_latte_art-master/wrong_art/rosetta/":   "Failed",
        },
    },
]


def _download(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "latte-art-coach-fetch"})
    with urlopen(req, timeout=120) as resp:
        return resp.read()


def fetch_source(source: dict, raw_root: Path = RAW_ROOT) -> int:
    """Download one source zip and extract its mapped images.

    Returns the number of images written to ``raw_root/<Class>/``.
    """
    print(f"[{source['name']}] downloading ({source['license']})...")
    archive = zipfile.ZipFile(io.BytesIO(_download(source["url"])))
    written = 0
    for member in archive.namelist():
        if not member.lower().endswith(_IMAGE_EXTS):
            continue
        for prefix, label in source["prefixes"].items():
            if member.startswith(prefix):
                out_dir = raw_root / label
                out_dir.mkdir(parents=True, exist_ok=True)
                stem = Path(member).name
                out = out_dir / f"{source['name']}_{stem}"
                out.write_bytes(archive.read(member))
                written += 1
                break
    print(f"[{source['name']}] extracted {written} images")
    return written


def fetch_all(raw_root: Path = RAW_ROOT) -> int:
    total = sum(fetch_source(s, raw_root) for s in SOURCES)
    counts = {d.name: sum(1 for f in d.iterdir()
                          if f.suffix.lower() in _IMAGE_EXTS)
              for d in sorted(raw_root.iterdir()) if d.is_dir()}
    print(f"\ndata/raw ready: {counts} ({total} fetched this run)")
    return total


def scrape(query: str, label: str, limit: int,
           out_root: Path = SCRAPED_ROOT) -> int:
    """Best-effort web image scrape via DuckDuckGo (``pip install ddgs``).

    Results land in ``data/scraped/<label>/`` — review them by hand (image
    search returns plenty of junk) and pass the folder to bootstrap
    explicitly when you're happy with it.
    """
    try:
        from ddgs import DDGS
    except ImportError:
        try:  # the package was renamed; support the old name too
            from duckduckgo_search import DDGS
        except ImportError:
            print("Scrape mode needs the search client:  pip install ddgs")
            return 0

    out_dir = out_root / label
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with DDGS() as ddgs:
        for hit in ddgs.images(query, max_results=limit):
            try:
                data = _download(hit["image"])
                ext = Path(hit["image"].split("?")[0]).suffix.lower()
                if ext not in _IMAGE_EXTS:
                    ext = ".jpg"
                (out_dir / f"scrape_{n:04d}{ext}").write_bytes(data)
                n += 1
            except Exception:
                continue
    print(f"Scraped {n} images for {label!r} into {out_dir}")
    print("These are unlicensed web images — personal training use only. "
          "Review and delete junk before bootstrapping them.")
    return n


def run_bootstrap(raw_root: Path = RAW_ROOT,
                  out: Path = ROOT / "data" / "pours") -> int:
    """Weak-label every ``data/raw/<Class>/`` folder into ``data/pours``."""
    from latte_coach.model.bootstrap import bootstrap
    sets = [(str(d), d.name) for d in sorted(raw_root.iterdir()) if d.is_dir()]
    if not sets:
        print(f"No class folders under {raw_root} — run the fetch first.")
        return 0
    return bootstrap(sets, str(out))


def main():
    ap = argparse.ArgumentParser(
        description="Fetch open latte-art datasets into data/raw/<Class>/.")
    ap.add_argument("--bootstrap", action="store_true",
                    help="after fetching, weak-label data/raw into data/pours")
    ap.add_argument("--skip-fetch", action="store_true",
                    help="don't re-download; use what's already in data/raw")
    ap.add_argument("--scrape", metavar="QUERY",
                    help="also scrape web image search for QUERY (needs ddgs)")
    ap.add_argument("--label", default="Other",
                    help="pattern class for --scrape results")
    ap.add_argument("--limit", type=int, default=50,
                    help="max images for --scrape")
    args = ap.parse_args()

    if not args.skip_fetch:
        fetch_all()
    if args.scrape:
        scrape(args.scrape, args.label, args.limit)
    if args.bootstrap:
        run_bootstrap()


if __name__ == "__main__":
    main()
