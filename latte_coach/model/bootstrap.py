"""
bootstrap.py — build a weak-labelled dataset by distilling the CV engine.

Scores folders of latte photos with ``LatteArtCoach`` (pattern class = the
folder's label) into the ``images/ + labels.csv`` layout dataset.py reads.
Ungradable images (blur / no cup) and content-hash duplicates are skipped;
``images/`` is rebuilt each run.

Run (repeatable per class):
    python -m latte_coach.model.bootstrap --out data/pours \
        --set "path/to/hearts:Heart" --set "path/to/tulips:Tulip"
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from latte_coach.coach import LatteArtCoach
from latte_coach.model.dataset import (
    COLUMN_TO_RESULT_KEY, EXTRA_COLUMNS, SCORE_COLUMNS,
)
from latte_coach.patterns import canonical_pattern
from latte_coach.reverse import analyze_structure

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CSV_FIELDS = ["id", "label", "rating", *SCORE_COLUMNS, *EXTRA_COLUMNS]


def bootstrap(sets: Sequence[Tuple[str, str]], out_dir: str) -> int:
    """Weak-label every image in each ``(folder, pattern_label)`` set.

    Returns the number of images successfully labelled.
    """
    out = Path(out_dir)
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    # Clear file-by-file: OneDrive/Windows may hold a lock on the dir itself.
    for stale in img_out.glob("*.jpg"):
        stale.unlink()

    coach = LatteArtCoach()
    seen: set = set()
    rows: List[dict] = []
    for images_dir, raw_label in sets:
        label = canonical_pattern(raw_label) or "Other"
        src = Path(images_dir)
        paths = sorted(p for p in src.rglob("*")
                       if p.suffix.lower() in _IMAGE_EXTS)
        kept = skipped = dups = 0
        for path in paths:
            data = path.read_bytes()
            digest = hashlib.md5(data).hexdigest()
            if digest in seen:
                dups += 1
                continue
            seen.add(digest)
            # imdecode instead of imread: robust to unicode Windows paths.
            image = cv2.imdecode(np.frombuffer(data, np.uint8),
                                 cv2.IMREAD_COLOR)
            if image is None:
                skipped += 1
                continue
            seg = coach.segment(image)
            result = coach.analyze_photo_direct(image, seg)
            if "error" in result:
                skipped += 1
                continue
            sample_id = f"{len(rows):05d}"
            ok, buf = cv2.imencode(".jpg", image)
            if not ok:
                skipped += 1
                continue
            (img_out / f"{sample_id}.jpg").write_bytes(buf.tobytes())
            row = {"id": sample_id, "label": label,
                   "rating": round(result["overall"] / 10.0, 1)}
            row.update({col: result[COLUMN_TO_RESULT_KEY[col]]
                        for col in SCORE_COLUMNS})
            # physics columns: the element count the CV structure analysis
            # measures (blank when there is no pattern to count); cut
            # quality only the simulator knows, so it stays blank here
            structure = analyze_structure(image, seg)
            row["elements"] = (structure["n_elements"]
                               if structure and structure.get("n_elements") else "")
            row["cut_quality"] = ""
            rows.append(row)
            kept += 1
        print(f"[{label:<12}] {src}: kept {kept}, skipped {skipped} "
              f"(ungradable), {dups} duplicate(s)")

    if not rows:
        print("No gradable images found — nothing written.")
        return 0

    csv_path = out / "labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    per_class: dict = {}
    for r in rows:
        per_class[r["label"]] = per_class.get(r["label"], 0) + 1
    print(f"\nWrote {len(rows)} weak-labelled samples to {csv_path}")
    print("Class balance:", dict(sorted(per_class.items())))
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description="Weak-label images with the CV engine.")
    ap.add_argument("--set", action="append", default=[], metavar="FOLDER:LABEL",
                    help="an images folder and its pattern label, repeatable")
    ap.add_argument("--images", help="single folder of latte photos (legacy)")
    ap.add_argument("--label", default="Other",
                    help="pattern label for --images (legacy)")
    ap.add_argument("--out", default="data/pours", help="dataset output folder")
    args = ap.parse_args()

    sets: List[Tuple[str, str]] = []
    for spec in args.set:
        folder, _, label = spec.rpartition(":")
        if not folder:
            ap.error(f"--set expects FOLDER:LABEL, got {spec!r}")
        sets.append((folder, label))
    if args.images:
        sets.append((args.images, args.label))
    if not sets:
        ap.error("provide at least one --set FOLDER:LABEL (or --images)")
    bootstrap(sets, args.out)


if __name__ == "__main__":
    main()
