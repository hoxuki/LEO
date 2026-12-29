"""
dataset.py — load the collected pour dataset.

The app's "Save Pour" button logs each image plus its label, self-rating, and
the six CV scores. This module turns that log into a training-ready dataset.

Expected on-disk layout (produced by exporting the pour webhook sheet/drive):

    data/pours/
        images/<id>.jpg
        labels.csv          # id,label,rating,contrast,definition,symmetry,
                            #   centering,coverage,texture,sheen,crema
                            #   [,elements,cut_quality]   (physics sets)

The two physics columns come from the pour simulator (see
``latte_coach.model.synthetic --physics``); a CSV without them loads with
NaN extras, which the training loss masks out. The route set
(``synthetic --routes``) adds ``ROUTE_COLUMNS`` — family, the poured and
the visible count (classes 1..16), wings and the design axis — which load
into ``PourSample.route`` (NaN wherever a CSV lacks them).

Until that data exists this module still imports cleanly; ``load_manifest``
just returns an empty list so the rest of the package is testable.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from latte_coach.patterns import PATTERNS, PATTERN_TO_IDX, canonical_pattern

# Pattern label vocabulary the classifier head predicts (shared with the UI).
LABELS = PATTERNS
LABEL_TO_IDX = PATTERN_TO_IDX

# Regression targets the model also learns (the CV metrics, normalised 0-1).
# Order matches latte_coach.model.inference's output mapping.
SCORE_COLUMNS = [
    "contrast", "definition", "symmetry", "centering", "coverage", "texture",
    "sheen", "crema",
]

# CSV/webhook column name -> the key used in engine result dicts. Shared by
# bootstrap, the journal, and the retraining pipeline so they can't drift.
COLUMN_TO_RESULT_KEY = {
    "contrast": "contrast_score", "definition": "definition",
    "symmetry": "symmetry", "centering": "centering",
    "coverage": "surface_coverage", "texture": "texture",
    "sheen": "sheen", "crema": "crema_quality",
}

# Physics labels the pour simulator supplies (latte_coach.model.synthetic
# --physics): how many distinct pouring elements survive in the cup and how
# cleanly the flow was cut between them. Old CSVs lack them; their rows load
# with NaN extras and the training loss masks those targets out.
EXTRA_COLUMNS = ["elements", "cut_quality"]
ELEMENTS_SCALE = 8.0     # elements / 8, clipped to [0, 1]


def normalise_extra(column: str, value) -> float:
    """One EXTRA_COLUMNS value -> its 0-1 training target (NaN if blank)."""
    if value is None:
        return math.nan
    text = str(value).strip()
    if not text:
        return math.nan
    try:
        v = float(text)
    except ValueError:
        return math.nan
    if math.isnan(v):
        return math.nan
    if column == "elements":
        return min(max(v / ELEMENTS_SCALE, 0.0), 1.0)
    return min(max(v, 0.0), 1.0)


# Inverse-pour labels (``latte_coach.model.synthetic --routes``, the seam
# model's route set): the design family, the count the route POURED and the
# count still VISIBLE in the photo (tulip tiers, rosetta leaf rows, swan
# wing leaf rows, 1 for a heart), the wings, and the design axis in the
# photo (unit vector, base -> cap). Other CSVs lack them and load with NaN.
ROUTE_COLUMNS = ["family", "count_intended", "count_visible", "wings", "axis_x", "axis_y"]
ROUTE_FAMILIES = ["Heart", "Tulip", "Rosetta", "Swan", "Monk's Head", "Other"]
MAX_COUNT = 16           # counts are classes 1..16 (no ELEMENTS_SCALE clip)


def normalise_route(column: str, value) -> float:
    """One ROUTE_COLUMNS value -> its training target: the family as its
    index in ROUTE_FAMILIES, counts clipped to 1..MAX_COUNT, wings 0..2,
    axis components in [-1, 1]; NaN when blank or unreadable."""
    if value is None:
        return math.nan
    text = str(value).strip()
    if not text:
        return math.nan
    if column == "family":
        fam = canonical_pattern(text) or text
        if fam in ("Failed",):
            fam = "Other"
        return float(ROUTE_FAMILIES.index(fam)) if fam in ROUTE_FAMILIES else math.nan
    try:
        v = float(text)
    except ValueError:
        return math.nan
    if math.isnan(v):
        return math.nan
    if column.startswith("count"):
        return float(min(max(round(v), 1), MAX_COUNT))
    if column == "wings":
        return float(min(max(round(v), 0), 2))
    return min(max(v, -1.0), 1.0)


def route_from_row(row: Dict[str, str]) -> List[float]:
    """The ROUTE_COLUMNS targets of a CSV row (NaN where absent)."""
    return [normalise_route(c, row.get(c)) for c in ROUTE_COLUMNS]


def _nan_route() -> List[float]:
    return [math.nan] * len(ROUTE_COLUMNS)


def extras_from_row(row: Dict[str, str]) -> List[float]:
    """The EXTRA_COLUMNS targets of a CSV row (NaN wherever the CSV lacks
    the column or leaves it blank)."""
    return [normalise_extra(c, row.get(c)) for c in EXTRA_COLUMNS]


def _nan_extras() -> List[float]:
    return [math.nan] * len(EXTRA_COLUMNS)


DEFAULT_DATA_ROOT = Path("data/pours")


@dataclass
class PourSample:
    image_path: Path
    label: str
    label_idx: int
    rating: float            # user self-rating 1-10, normalised to 0-1
    scores: List[float]      # SCORE_COLUMNS values, normalised to 0-1
    extras: List[float] = field(default_factory=_nan_extras)   # EXTRA_COLUMNS, 0-1 or NaN
    route: List[float] = field(default_factory=_nan_route)     # ROUTE_COLUMNS or NaN


def load_manifest(data_root: Path = DEFAULT_DATA_ROOT) -> List[PourSample]:
    """
    Parse ``labels.csv`` into ``PourSample`` records, skipping rows whose image
    is missing or whose label is unknown. Returns [] if the dataset is absent.
    """
    data_root = Path(data_root)
    csv_path = data_root / "labels.csv"
    images_dir = data_root / "images"
    if not csv_path.exists():
        return []

    samples: List[PourSample] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            label = canonical_pattern(row.get("label") or "")
            if label is None:
                continue
            img = images_dir / f"{row['id']}.jpg"
            if not img.exists():
                continue
            try:
                scores = [float(row[c]) / 100.0 for c in SCORE_COLUMNS]
                rating = float(row.get("rating", 5)) / 10.0
            except (KeyError, ValueError):
                continue
            samples.append(PourSample(img, label, LABEL_TO_IDX[label], rating,
                                      scores, extras_from_row(row),
                                      route_from_row(row)))
    return samples


def split(samples: List[PourSample], val_frac: float = 0.2, seed: int = 0):
    """Deterministic train/val split."""
    import random
    rng = random.Random(seed)
    shuffled = samples[:]
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * (1.0 - val_frac))
    return shuffled[:cut], shuffled[cut:]


if __name__ == "__main__":
    found = load_manifest()
    print(f"Loaded {len(found)} pour samples from {DEFAULT_DATA_ROOT}")
