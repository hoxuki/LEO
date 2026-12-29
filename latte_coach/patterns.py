"""
patterns.py — canonical pattern vocabulary shared by the app, dataset and model.

One home for the class list so the UI labels, the webhook payload, the training
CSV, and the classifier head can never drift apart. (Previously the app logged
"Failed / Unrecognisable" while the dataset vocabulary only knew "Failed", so
those pours were silently dropped at training time.)
"""
from typing import List, Optional

# Classifier vocabulary — index order is the model's class index order.
PATTERNS: List[str] = [
    "Heart", "Tulip", "Rosetta", "Swan", "Monk's Head", "Other", "Failed",
]
PATTERN_TO_IDX = {p: i for i, p in enumerate(PATTERNS)}

# What the UI shows for each canonical class.
_DISPLAY_OVERRIDES = {"Failed": "Failed / Unrecognisable"}
DISPLAY_NAMES = {p: _DISPLAY_OVERRIDES.get(p, p) for p in PATTERNS}
DISPLAY_LABELS = [DISPLAY_NAMES[p] for p in PATTERNS]

_CANON = {p.lower(): p for p in PATTERNS}
_CANON.update({DISPLAY_NAMES[p].lower(): p for p in PATTERNS})
_CANON.update({
    "monks head": "Monk's Head",
    "monk's head (circle)": "Monk's Head",
    "circle": "Monk's Head",
    "3-tier tulip": "Tulip",
    "unrecognisable": "Failed",
    "unrecognizable": "Failed",
    "failed / unrecognizable": "Failed",
    "unknown": "Other",
})


def canonical_pattern(label: str) -> Optional[str]:
    """Map any UI/display/alias spelling to the canonical class, or None."""
    if not label:
        return None
    return _CANON.get(label.strip().lower())
