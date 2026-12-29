"""
synthetic.py — labelled pours without milk: the procedural generator and
the physics generator.

Two ways to make a training image whose labels are exact:

* **Procedural** (``generate_sample``): draws top-down latte photos (crema
  canvas, cup rim, foam pattern) for every classifier class with a quality
  knob that degrades the pour the way real mistakes do — off-centre drops,
  lopsided wiggle, washed-out edges, bubbly foam, pale crema. Because the
  foam mask is known exactly, each image is scored by the CV engine's own
  metric formulas with ground-truth masks — no segmentation error.

* **Physics** (``generate_physics_sample``): *pours* the design instead of
  drawing it. A route (the hand-tuned library choreography or the pros'
  corpus guide) is played through ``latte_coach.pour_sim`` with randomised
  pour parameters — how hard the barista pours, how long they wait between
  elements, how much flow bleeds through a stop, how even the wiggle is,
  drift and offset — then rendered like a photo. The same exact metric
  labels come from the simulator's foam mask, and two physics labels come
  free with the pour: ``elements`` (how many distinct pouring elements —
  tiers, leaf pairs, dots — survive in the cup) and ``cut_quality`` (how
  cleanly the flow was cut between them, 1 - bleed). "Failed" pours are
  real routes poured badly: flow bleeding through every stop, a flow far
  too weak or strong, spout heights wrong, a wandering hand.

* **Routes** (``generate_route_sample``, ``--routes N``): parametric routes
  of every family poured through the seam-aware model
  (``latte_coach.model.seam_sim``: crema seams, element identity), with the
  count and the milk poured drawn independently. Labels are what an
  inverse-pour network needs: family, poured and visible count, wings, the
  design axis, the element layout and the route itself, plus exact masks.

Output uses the standard dataset layout (``images/ + labels.csv``), so a
synthetic set trains/validates the model exactly like collected pours:

    python -m latte_coach.model.synthetic --out data/synthetic --per-class 150
    python -m latte_coach.model.synthetic --physics --per-class 160 --seed 7
    python -m latte_coach.model.train --data data/pours data/synthetic data/synthetic_physics

Or merge with real data by training on multiple roots (see train.py --data).
"""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from latte_coach.coach import LatteArtCoach
from latte_coach.model.dataset import (
    COLUMN_TO_RESULT_KEY, EXTRA_COLUMNS, ROUTE_COLUMNS, ROUTE_FAMILIES,
    SCORE_COLUMNS,
)
from latte_coach.patterns import PATTERNS, canonical_pattern

SIZE = 512

# Classes the generator can draw. "Other" gets non-canonical decorative
# patterns; "Failed" gets shapeless blobs.
DRAWABLE = [p for p in PATTERNS]

CSV_FIELDS = ["id", "label", "rating", *SCORE_COLUMNS]
PHYSICS_CSV_FIELDS = ["id", "label", "rating", *SCORE_COLUMNS, *EXTRA_COLUMNS,
                      "design", "source"]
ROUTE_CSV_FIELDS = ["id", "label", "rating", *SCORE_COLUMNS, *EXTRA_COLUMNS,
                    *ROUTE_COLUMNS, "design", "source"]
DEFAULT_OUT = "data/synthetic"
DEFAULT_PHYSICS_OUT = "data/synthetic_physics"


# ───────────────────────────── canvas ─────────────────────────────────────
def _crema_canvas(rng, size: int, center, radius: int, evenness: float,
                  warmth: float) -> np.ndarray:
    """Table + cup + crema disc. ``evenness``/``warmth`` in [0,1] drive the
    crema-quality score; low evenness renders patchy, tiger-striped crema."""
    img = np.zeros((size, size, 3), np.uint8)
    table = rng.uniform(0.25, 1.0)
    tone = np.array([rng.uniform(30, 90) * table,
                     rng.uniform(40, 110) * table,
                     rng.uniform(60, 140) * table])
    img[:] = tone.astype(np.uint8)

    # ceramic cup ring
    cv2.circle(img, center, int(radius * rng.uniform(1.12, 1.28)),
               tuple(int(v) for v in rng.uniform(190, 245, 3)), -1)

    # crema disc: warm brown, BGR. Warmth raises red/brown; low warmth greys out.
    base_b = 30 + 50 * (1 - warmth)
    base_g = 70 + 45 * warmth * 0.6
    base_r = 100 + 80 * warmth
    crema = np.zeros((size, size, 3), np.float32)
    crema[:] = (base_b, base_g, base_r)

    # low-frequency mottling — stronger when evenness is low
    blotch = rng.normal(0, 1, (size // 16, size // 16)).astype(np.float32)
    blotch = cv2.resize(blotch, (size, size), interpolation=cv2.INTER_CUBIC)
    blotch = cv2.GaussianBlur(blotch, (0, 0), 9)
    amp = 6 + (1 - evenness) * 45
    for c in range(3):
        crema[:, :, c] += blotch * amp * rng.uniform(0.7, 1.3)

    # pale patches (thin crema) when evenness is low
    for _ in range(int((1 - evenness) * 4)):
        px = center[0] + int(rng.uniform(-0.6, 0.6) * radius)
        py = center[1] + int(rng.uniform(-0.6, 0.6) * radius)
        patch = np.zeros((size, size), np.float32)
        cv2.circle(patch, (px, py), int(radius * rng.uniform(0.1, 0.25)), 1, -1)
        patch = cv2.GaussianBlur(patch, (0, 0), radius * 0.06)
        crema += patch[:, :, None] * rng.uniform(20, 45)

    disc = np.zeros((size, size), np.uint8)
    cv2.circle(disc, center, radius, 255, -1)
    m = disc.astype(bool)
    img[m] = np.clip(crema, 0, 255).astype(np.uint8)[m]
    return img


# ─────────────────────────── pattern masks ────────────────────────────────
def _heart_pts(cx: float, cy: float, s: float, n: int = 80) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t)
          - np.cos(4 * t))
    pts = np.stack([cx + x * s / 16.0, cy + y * s / 16.0], axis=1)
    return pts.astype(np.int32)


def _draw_heart(mask, veins, cx, cy, s, rng):
    cv2.fillPoly(mask, [_heart_pts(cx, cy, s)], 255)
    # pull-through vein: thin crema line from above the lobes through the tip
    cv2.line(veins, (int(cx), int(cy - s * 0.7)), (int(cx), int(cy + s * 1.1)),
             255, max(2, int(s * rng.uniform(0.05, 0.10))))


def _draw_monks_head(mask, veins, cx, cy, s, rng):
    cv2.circle(mask, (int(cx), int(cy)), int(s), 255, -1)


def _draw_tulip(mask, veins, cx, cy, s, rng):
    """Stacked crescent tiers, each carved concave by the tier nested above,
    crowned with a small heart and a pull-through."""
    tiers = int(rng.integers(2, 5))
    y = cy + s * 0.65
    width = s * 1.3
    for i in range(tiers):
        h = s * rng.uniform(0.5, 0.62) * (1.0 - 0.08 * i)
        cv2.ellipse(mask, (int(cx), int(y)), (int(width / 2), int(h / 2)),
                    0, 0, 360, 255, -1)
        # carve the concave seat the next tier nests into
        carve = np.zeros_like(mask)
        cv2.ellipse(carve, (int(cx), int(y - h * 0.42)),
                    (int(width * 0.40), int(h * 0.42)), 0, 0, 360, 255, -1)
        mask[carve > 0] = 0
        y -= h * rng.uniform(0.50, 0.60)
        width *= rng.uniform(0.76, 0.86)
    # crowning heart + pull-through
    _draw_heart(mask, veins, cx, y, max(6.0, width * 0.34), rng)
    cv2.line(veins, (int(cx), int(y - s * 0.2)), (int(cx), int(cy + s * 0.95)),
             255, max(2, int(s * 0.055)))


def _draw_rosetta(mask, veins, cx, cy, s, rng, wing: float = 1.0):
    pairs = int(rng.integers(5, 10))
    top, bottom = cy - s * 1.05, cy + s * 0.95
    for k in range(pairs):
        f = k / max(pairs - 1, 1)
        y = bottom - f * (bottom - top)
        length = s * (1.15 - 0.75 * f) * wing
        thick = max(3, int(s * (0.16 - 0.07 * f)))
        for side in (-1, 1):
            angle = -18 * side * (1 + 0.4 * f)
            cv2.ellipse(mask, (int(cx + side * length * 0.5), int(y)),
                        (int(length * 0.55), thick), angle, 0, 360, 255, -1)
        # thin crema gap above each leaf row keeps the fern serrated
        if k < pairs - 1:
            cv2.line(veins, (int(cx - length * 0.9), int(y - thick * 1.4)),
                     (int(cx + length * 0.9), int(y - thick * 1.4)),
                     255, max(1, thick // 3))
    # base bulb + stem pull-through
    cv2.circle(mask, (int(cx), int(bottom)), int(s * 0.34), 255, -1)
    cv2.line(veins, (int(cx), int(top - s * 0.1)),
             (int(cx), int(bottom + s * 0.35)), 255, max(2, int(s * 0.05)))


def _draw_swan(mask, veins, cx, cy, s, rng):
    # wing: a compact rosetta shifted left and tilted
    wing = np.zeros_like(mask)
    wveins = np.zeros_like(veins)
    _draw_rosetta(wing, wveins, cx - s * 0.25, cy + s * 0.25, s * 0.75, rng)
    rot = cv2.getRotationMatrix2D((cx, cy), rng.uniform(15, 35), 1.0)
    h, w = mask.shape
    mask |= cv2.warpAffine(wing, rot, (w, h), flags=cv2.INTER_NEAREST)
    veins |= cv2.warpAffine(wveins, rot, (w, h), flags=cv2.INTER_NEAREST)
    # neck: S-curve drawn as a thick polyline
    t = np.linspace(0, 1, 40)
    nx = cx - s * 0.1 + s * (0.75 * t + 0.25 * np.sin(np.pi * t))
    ny = cy + s * 0.15 - s * 1.1 * t + s * 0.3 * np.sin(2 * np.pi * t) * (1 - t)
    pts = np.stack([nx, ny], axis=1).astype(np.int32)
    cv2.polylines(mask, [pts], False, 255, max(3, int(s * 0.11)))
    # head: a small heart at the neck's end
    cv2.fillPoly(mask, [_heart_pts(nx[-1], ny[-1] - s * 0.05, s * 0.22)], 255)


def _draw_failed(mask, veins, cx, cy, s, rng):
    for _ in range(int(rng.integers(2, 6))):
        n = int(rng.integers(5, 10))
        ang = rng.uniform(0, 2 * np.pi, n)
        rad = rng.uniform(0.15, 0.7, n) * s
        px = cx + rng.uniform(-0.7, 0.7) * s
        py = cy + rng.uniform(-0.7, 0.7) * s
        pts = np.stack([px + rad * np.cos(ang), py + rad * np.sin(ang)],
                       axis=1).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)


def _draw_other(mask, veins, cx, cy, s, rng):
    kind = rng.integers(0, 3)
    if kind == 0:        # twin hearts
        _draw_heart(mask, veins, cx - s * 0.5, cy, s * 0.55, rng)
        _draw_heart(mask, veins, cx + s * 0.5, cy, s * 0.55, rng)
    elif kind == 1:      # concentric "zebra" rings
        for r in np.arange(s, s * 0.15, -s * 0.22):
            cv2.circle(mask, (int(cx), int(cy)), int(r), 255,
                       max(3, int(s * 0.09)))
    else:                # spiral
        t = np.linspace(0, 4 * np.pi, 160)
        pts = np.stack([cx + t / (4 * np.pi) * s * np.cos(t),
                        cy + t / (4 * np.pi) * s * np.sin(t)],
                       axis=1).astype(np.int32)
        cv2.polylines(mask, [pts], False, 255, max(3, int(s * 0.1)))


_DRAWERS = {
    "Heart": _draw_heart, "Monk's Head": _draw_monks_head,
    "Tulip": _draw_tulip, "Rosetta": _draw_rosetta, "Swan": _draw_swan,
    "Failed": _draw_failed, "Other": _draw_other,
}


# ───────────────────────── degradations ───────────────────────────────────
def _asymmetrize(mask: np.ndarray, cx: int, strength: float) -> np.ndarray:
    """Compress one side of the pattern about x=cx (lopsided wiggle)."""
    if strength <= 0.01:
        return mask
    h, w = mask.shape
    xs = np.arange(w, dtype=np.float32)[None, :].repeat(h, 0)
    ys = np.arange(h, dtype=np.float32)[:, None].repeat(w, 1)
    right = xs > cx
    xs[right] = cx + (xs[right] - cx) * (1.0 + strength)
    return cv2.remap(mask, xs, ys, cv2.INTER_NEAREST)


def _add_bubbles(img, foam_mask, rng, badness: float):
    """Small dark blobs inside the foam — the texture killer."""
    ys, xs = np.nonzero(foam_mask)
    if xs.size == 0:
        return
    n = int(badness * 90)
    idx = rng.integers(0, xs.size, size=n)
    for i in idx:
        r = int(rng.uniform(1, 3 + badness * 5))
        dark = rng.uniform(0.55, 0.8)
        cv2.circle(img, (int(xs[i]), int(ys[i])), r,
                   tuple(float(c) * dark for c in
                         img[ys[i], xs[i]].astype(float)), -1)


def _add_sheen(img, mask, cup_r: int, rng, q: float) -> np.ndarray:
    """A soft specular patch on the foam (glossy microfoam)."""
    ys, xs = np.nonzero(mask)
    if xs.size and rng.uniform() < 0.4 + 0.5 * q:
        size = img.shape[0]
        i = rng.integers(0, xs.size)
        spot = np.zeros(img.shape[:2], np.float32)
        cv2.circle(spot, (int(xs[i]), int(ys[i])),
                   int(cup_r * rng.uniform(0.1, 0.2)), 1, -1)
        spot = cv2.GaussianBlur(spot, (0, 0), cup_r * 0.08)
        img = np.clip(img + (spot * (10 + 45 * q))[:, :, None], 0,
                      255).astype(np.uint8)
    return img


def _sensor(img, rng) -> np.ndarray:
    """Sensor noise + occasional soft focus."""
    img = np.clip(img.astype(np.int16)
                  + rng.normal(0, rng.uniform(1, 3), img.shape), 0,
                  255).astype(np.uint8)
    if rng.uniform() < 0.25:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.2))
    return img


# ───────────────────────── exact labels ───────────────────────────────────
def _exact_labels(img, mask, cup_mask, cup_c, cup_r, rng) -> Tuple[Dict, float]:
    """The engine's own metric formulas on ground-truth masks, plus a
    self-rating around the weighted overall."""
    coach = LatteArtCoach()
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel = cv2.split(lab)[0]
    l_masked = cv2.bitwise_and(l_channel, l_channel, mask=cup_mask)
    results = {
        "contrast_score":   coach._analyze_contrast(l_masked, mask, cup_mask),
        "definition":       coach._analyze_definition(l_channel, mask),
        "symmetry":         coach._analyze_symmetry_pca(mask, cup_c, cup_r),
        "centering":        coach._analyze_centering(mask, cup_c, cup_r),
        "surface_coverage": coach._analyze_surface_coverage(mask, cup_mask),
        "texture":          coach._analyze_texture(l_channel, mask),
        "sheen":            coach._analyze_sheen(l_channel, mask),
        "crema_quality":    coach._analyze_crema_quality(img, cup_mask, mask),
    }
    overall = sum(results["contrast_score" if k == "contrast" else k] * w
                  for k, w in LatteArtCoach.WEIGHTS.items())
    rating = float(np.clip(overall / 10.0 + rng.normal(0, 0.4), 1.0, 10.0))
    return results, rating


# ───────────────────────────── generator ──────────────────────────────────
def generate_sample(pattern: str, quality: float,
                    rng: np.random.Generator,
                    size: int = SIZE,
                    masks: Optional[dict] = None) -> Tuple[np.ndarray, Dict]:
    """Render one synthetic pour and its exact score labels.

    ``quality`` in [0,1] is the barista skill knob. Returns (BGR image,
    labels row) where the row holds 0-100 scores keyed by SCORE_COLUMNS
    plus ``label`` and ``rating``. Pass a dict as ``masks`` to also receive
    the exact foam and cup masks (``foam``, ``cup``, ``cup_c``, ``cup_r``)
    — the learned segmenter's training targets; the image, the row and the
    random stream are the same either way.
    """
    if pattern not in _DRAWERS:
        raise ValueError(f"Can't draw {pattern!r}; one of {sorted(_DRAWERS)}")
    q = float(np.clip(quality, 0.0, 1.0))

    cup_r = int(size * rng.uniform(0.33, 0.45))
    cup_c = (size // 2 + int(rng.uniform(-0.05, 0.05) * size),
             size // 2 + int(rng.uniform(-0.05, 0.05) * size))

    evenness = np.clip(q * rng.uniform(0.7, 1.25), 0, 1)
    warmth = np.clip(0.35 + 0.6 * q * rng.uniform(0.6, 1.2), 0, 1)
    img = _crema_canvas(rng, size, cup_c, cup_r, evenness, warmth)

    # pattern placement: worse pours drop further off-centre
    max_off = (1 - q) * 0.30 + 0.02
    ang = rng.uniform(0, 2 * np.pi)
    off = rng.uniform(0, max_off) * cup_r
    pat_c = (cup_c[0] + off * np.cos(ang), cup_c[1] + off * np.sin(ang))
    pat_s = cup_r * rng.uniform(0.5, 0.68)
    if pattern == "Failed":
        pat_s = cup_r * rng.uniform(0.3, 0.55)

    mask = np.zeros((size, size), np.uint8)
    veins = np.zeros((size, size), np.uint8)   # crema lines carved into foam
    _DRAWERS[pattern](mask, veins, pat_c[0], pat_c[1], pat_s, rng)
    mask = _asymmetrize(mask, int(pat_c[0]),
                        (1 - q) * rng.uniform(0.0, 0.45))
    mask[veins > 0] = 0

    # keep the pattern inside the cup
    cup_mask = np.zeros((size, size), np.uint8)
    cv2.circle(cup_mask, cup_c, cup_r, 255, -1)
    mask = cv2.bitwise_and(mask, cup_mask)

    # composite: foam whiteness and edge softness are quality-driven
    white = rng.uniform(185 + 55 * q, 200 + 55 * q)
    foam = np.full_like(img, int(white))
    foam[:, :, 0] = np.clip(foam[:, :, 0] * rng.uniform(0.93, 1.0), 0, 255)
    edge_sigma = 0.8 + (1 - q) * rng.uniform(3.0, 14.0)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0),
                             edge_sigma)[:, :, None]
    img = (img * (1 - alpha) + foam * alpha).astype(np.uint8)

    _add_bubbles(img, mask, rng, badness=(1 - q) * rng.uniform(0.2, 1.0))
    img = _add_sheen(img, mask, cup_r, rng, q)
    img = _sensor(img, rng)

    # exact labels: the engine's own formulas, ground-truth masks
    results, rating = _exact_labels(img, mask, cup_mask, cup_c, cup_r, rng)
    row = {"label": pattern, "rating": round(rating, 1)}
    row.update({col: results[COLUMN_TO_RESULT_KEY[col]]
                for col in SCORE_COLUMNS})
    if masks is not None:        # the exact masks, for the learned segmenter
        masks.update({"foam": mask, "cup": cup_mask, "cup_c": cup_c, "cup_r": cup_r})
    return img, row


# ═════════════════════════ physics generator ══════════════════════════════
# Routes the simulator pours for each class: the library's hand-tuned route
# and, when the corpus has a verified guide, the pros' route too.
_CLASS_DESIGNS: Dict[str, List[str]] = {
    "Heart": ["Heart"], "Tulip": ["Tulip"], "Rosetta": ["Rosetta"],
    "Swan": ["Swan"], "Monk's Head": ["Monk's Head"],
}
# "Other": every other design with a route. Wave Heart and Stacked Hearts
# pour almost like a Heart and a Tulip, so they are drawn half as often.
_OTHER_DESIGNS: Dict[str, float] = {
    "Wave Heart": 0.5, "Stacked Hearts": 0.5, "Double Rosetta": 1.0,
    "Framed Rosetta": 1.0, "Winged Tulip": 1.0, "Bear": 1.0, "Rabbit": 1.0,
    "Seahorse": 1.0, "Peacock": 1.0, "Phoenix": 1.0, "Lion": 1.0,
    "Squirrel": 1.0, "Cat": 1.0, "Owl": 1.0, "Heart in a Heart": 1.0,
    "Reverse Tulip": 1.0, "Rosetta in a Tulip": 1.0, "Slosetta": 1.0,
    "Wave Tulip": 1.0,
}
_POURING = ("flood_drop", "push_drop", "wiggle", "draw_line", "dot")
_SIM_CELLS = 192            # simulator grid (0.35 s per pour on a laptop)
_RMAX = 0.9                 # the spout never leaves this radius (cup units)

_ROUTE_POOL: Dict[str, List[Tuple[str, Callable[[], list]]]] = {}


def _route_pool(design: str) -> List[Tuple[str, Callable[[], list]]]:
    """``(source, factory)`` pairs for a design: each factory builds a fresh
    copy of one route it has — the hand-tuned library route and/or the
    corpus guide (confidence >= MIN_CONFIDENCE)."""
    if design in _ROUTE_POOL:
        return _ROUTE_POOL[design]
    from latte_coach import guides
    from latte_coach.spout import _LIBRARY, _finalize
    pool: List[Tuple[str, Callable[[], list]]] = []
    if design in _LIBRARY:
        pool.append(("library", lambda d=design: _finalize(_LIBRARY[d]())))
    rec = guides.guide_for(design)
    if rec and float(rec.get("confidence") or 0) >= guides.MIN_CONFIDENCE:
        if len(guides.guide_steps(rec)) >= 2:         # TUNED is for the practice simulator; these pictures are poured on seam_sim
            pool.append(("corpus", lambda r=rec: guides.guide_steps(r, tuned=False)))
    _ROUTE_POOL[design] = pool
    return pool


def physics_designs(pattern: str) -> List[str]:
    """The designs whose routes the physics generator pours for a class."""
    if pattern in _CLASS_DESIGNS:
        return list(_CLASS_DESIGNS[pattern])
    if pattern == "Other":
        return list(_OTHER_DESIGNS)
    if pattern == "Failed":
        return [d for names in _CLASS_DESIGNS.values() for d in names] + list(_OTHER_DESIGNS)
    raise ValueError(f"Can't pour {pattern!r}; one of {PATTERNS}")


def _pick_route(pattern: str, rng: np.random.Generator):
    """(design, source, fresh steps) for a class, drawn from every route
    its designs have."""
    candidates = []
    weights = []
    for design in physics_designs(pattern):
        for source, make in _route_pool(design):
            candidates.append((design, source, make))
            weights.append(_OTHER_DESIGNS.get(design, 1.0) if pattern != "Failed" else 1.0)
    if not candidates:
        raise RuntimeError(f"no route to pour for {pattern!r}")
    w = np.asarray(weights, np.float64)
    i = int(rng.choice(len(candidates), p=w / w.sum()))
    design, source, make = candidates[i]
    return design, source, make()


def route_elements(pattern: str, steps: Sequence) -> int:
    """Distinct pouring elements a route lays down for its class: drops for
    a tulip (flood + pushes), oscillations for a rosetta (leaf pairs), one
    for a heart or a monk's head, three for a swan (wing, neck, head);
    otherwise every pouring step counts once."""
    prims = [s.primitive for s in steps]
    if pattern in ("Heart", "Monk's Head"):
        return 1
    if pattern == "Swan":
        return 3
    if pattern == "Tulip":
        return max(1, sum(p in ("flood_drop", "push_drop") for p in prims))
    if pattern == "Rosetta":
        return max(1, sum(int(s.oscillations) for s in steps if s.wiggle))
    return max(1, sum(p in _POURING for p in prims))


@dataclass
class PourParams:
    """How this barista poured the route."""
    flow_scale: float          # every step's flow, x this
    timing_scale: float        # stops and lifts, x this
    bleed: float               # fraction of flow left running through a stop
    tempo: float
    offset: Tuple[float, float]    # the whole design, off-centre (cup units)
    drift: Tuple[float, float]     # slow slide over the pour (cup units)
    wander: float              # per-vertex hand jitter (cup units, std)
    failed: bool


def _pour_params(quality: float, failed: bool, rng: np.random.Generator) -> PourParams:
    bad = 1.0 - quality
    if failed:
        flow_scale = float(rng.choice([0.3, 2.0]))          # far too weak / strong
        timing_scale = float(rng.uniform(0.5, 1.5))
        bleed = float(rng.uniform(0.5, 1.0))                 # pours through the stops
        wander = float(rng.uniform(0.03, 0.08))
        max_off, max_drift = 0.35, 0.18
    else:
        spread = 0.35 + 0.65 * bad          # a clean pour stays near the route's own numbers
        flow_scale = float(rng.uniform(1.0 - 0.4 * spread, 1.0 + 0.4 * spread))   # 0.6-1.4
        timing_scale = float(rng.uniform(1.0 - 0.5 * spread, 1.0 + 0.5 * spread)) # 0.5-1.5
        bleed = float(rng.uniform(0.0, 0.3) * (0.2 + 0.8 * bad))                   # 0-0.3
        wander = 0.012 * bad
        max_off, max_drift = 0.02 + 0.25 * bad, 0.03 + 0.12 * bad
    ang = rng.uniform(0, 2 * math.pi)
    off = rng.uniform(0, max_off)
    ang2 = rng.uniform(0, 2 * math.pi)
    drift = rng.uniform(0, max_drift)
    return PourParams(flow_scale, timing_scale, bleed, float(rng.uniform(0.8, 1.2)),
                      (off * math.cos(ang), off * math.sin(ang)),
                      (drift * math.cos(ang2), drift * math.sin(ang2)),
                      wander, failed)


def _clamp(p: Tuple[float, float]) -> Tuple[float, float]:
    d = math.hypot(p[0], p[1])
    return p if d <= _RMAX else (p[0] * _RMAX / d, p[1] * _RMAX / d)


def _perturb_route(steps: Sequence, params: PourParams, quality: float,
                   rng: np.random.Generator) -> Tuple[list, int, int]:
    """A copy of the route as this barista poured it: wiggles with jittered
    amplitude, oscillation count and rate (uneven swings), the whole design
    offset and drifting, the hand wandering, and — for a failed pour —
    spout heights wrong on some steps. Returns (steps, pouring steps whose
    height went wrong, pouring steps)."""
    from latte_coach.spout import _zig
    bad = 1.0 - quality
    out = []
    n_pour = sum(1 for s in steps if s.primitive in _POURING)
    swapped = 0
    n_steps = max(len(steps) - 1, 1)
    for k, s in enumerate(steps):
        path = [(float(p[0]), float(p[1])) for p in s.path]
        seconds, amp, height = float(s.seconds), float(s.amp), s.height
        if s.wiggle and len(path) >= 3 and amp > 0:
            # rebuild the zigzag about its own drift axis
            (_, _), (px, py) = s.axis()
            p0 = (path[0][0] - px * amp, path[0][1] - py * amp)
            p1 = (path[-1][0] - px * amp, path[-1][1] - py * amp)
            jit = 0.10 + 0.35 * bad
            amp = max(0.03, amp * float(rng.uniform(1.0 - jit, 1.0 + jit)))
            dn = 1 + int(round(2 * bad))
            n = max(2, int(s.oscillations) + int(rng.integers(-dn, dn + 1)))
            path = _zig(p0, p1, amp, n)
            wobble = rng.normal(0.0, 0.05 + 0.30 * bad, len(path))     # uneven swings
            path = [(x + px * amp * g, y + py * amp * g) for (x, y), g in zip(path, wobble)]
            seconds *= float(rng.uniform(0.85, 1.15))                     # rate jitter
        if params.failed and s.primitive in _POURING and rng.uniform() < 0.5:
            height = {"LOW": "HIGH", "HIGH": "LOW"}.get(height, height)
            swapped += 1
        f = k / n_steps
        ox = params.offset[0] + params.drift[0] * f
        oy = params.offset[1] + params.drift[1] * f
        if params.wander > 0:
            noise = rng.normal(0.0, params.wander, (len(path), 2))
        else:
            noise = np.zeros((len(path), 2))
        path = [_clamp((x + ox + float(nx), y + oy + float(ny)))
                for (x, y), (nx, ny) in zip(path, noise)]
        out.append(replace(s, path=path, seconds=seconds, amp=amp,
                           height=height, _cum=[]))
    last = (0.0, 0.0)                       # re-anchor stops and lifts
    for s in out:
        if s.is_break:
            s.path = [last]
        last = s.path[-1]
    return out, swapped, n_pour


def surviving_elements(n_route: int, params: PourParams, swapped: int = 0,
                       n_pour: int = 0) -> int:
    """How many of the route's elements survive the pour: flow bleeding
    through the stops or a flooding flow merges the stack into one blob; a
    step poured at the wrong height leaves its element out."""
    if params.bleed >= 0.5 or params.flow_scale >= 1.8:
        return 1
    if n_pour and swapped:
        n_route = int(round(n_route * (n_pour - swapped) / n_pour))
    return max(1, int(n_route))


def _physics_style(rng: np.random.Generator, quality: float) -> Tuple[dict, float]:
    """Render style for ``PourSurface.render``: crema colour and mottle,
    foam whiteness, table, rim, vignette, noise. Returns (style, evenness)."""
    q = quality
    evenness = float(np.clip(q * rng.uniform(0.7, 1.25), 0, 1))
    warmth = float(np.clip(0.35 + 0.6 * q * rng.uniform(0.6, 1.2), 0, 1))
    crema = (30 + 50 * (1 - warmth) + rng.uniform(-8, 8),
             70 + 27 * warmth + rng.uniform(-8, 8),
             100 + 80 * warmth + rng.uniform(-10, 10))
    white = rng.uniform(185 + 55 * q, 200 + 55 * q)
    table = rng.uniform(0.25, 1.0)
    style = {
        "crema": tuple(float(np.clip(c, 0, 255)) for c in crema),
        "white": (float(min(255.0, white * rng.uniform(0.93, 1.0))),
                  float(min(255.0, white)),
                  float(min(255.0, white * rng.uniform(1.0, 1.03)))),
        "table": (float(rng.uniform(30, 90) * table), float(rng.uniform(40, 110) * table),
                  float(rng.uniform(60, 140) * table)),
        "rim": tuple(float(v) for v in rng.uniform(190, 245, 3)),
        "mottle": float(6 + (1 - evenness) * 35),
        "edge_dark": float(rng.uniform(0.08, 0.25)),
        "vignette": float(rng.uniform(0.04, 0.30)),
        "noise": float(rng.uniform(1.0, 3.0)),
        "transfer": (0.40, 0.78),
    }
    return style, evenness


def _place(field: np.ndarray, size: int, cx: int, cy: int, span: int) -> np.ndarray:
    """Paste a span x span field centred on the cup into a size x size
    canvas, clipping at the edges (the render's own placement)."""
    out = np.zeros((size, size), field.dtype)
    x0, y0 = cx - span // 2, cy - span // 2
    xs0, ys0 = max(0, x0), max(0, y0)
    xs1, ys1 = min(size, x0 + span), min(size, y0 + span)
    if xs1 > xs0 and ys1 > ys0:
        out[ys0:ys1, xs0:xs1] = field[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
    return out


def _soft_edges(img: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Washed-out foam edges (a spout held too high, stiff milk): blur the
    photo only in a band around the foam boundary, so the crema texture
    stays sharp while the definition metric drops."""
    if sigma < 0.6:
        return img
    k = 2 * int(round(sigma * 2)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    band = cv2.dilate(mask, kernel) - cv2.erode(mask, kernel)
    w = cv2.GaussianBlur(band.astype(np.float32) / 255.0, (0, 0), sigma)[:, :, None]
    soft = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(img * (1 - w) + soft * w, 0, 255).astype(np.uint8)


def _pale_patches(img: np.ndarray, cup_mask: np.ndarray, cup_c, cup_r: int,
                  evenness: float, rng: np.random.Generator) -> np.ndarray:
    """Thin-crema patches (pale spots) when the crema is uneven."""
    n = int((1 - evenness) * 4)
    if n <= 0:
        return img
    size = img.shape[0]
    add = np.zeros((size, size), np.float32)
    for _ in range(n):
        px = cup_c[0] + int(rng.uniform(-0.6, 0.6) * cup_r)
        py = cup_c[1] + int(rng.uniform(-0.6, 0.6) * cup_r)
        patch = np.zeros((size, size), np.float32)
        cv2.circle(patch, (px, py), int(cup_r * rng.uniform(0.1, 0.25)), 1, -1)
        add += cv2.GaussianBlur(patch, (0, 0), cup_r * 0.06) * rng.uniform(20, 45)
    add[cup_mask == 0] = 0
    return np.clip(img.astype(np.float32) + add[:, :, None], 0, 255).astype(np.uint8)


def _camera(rng: np.random.Generator, size: int) -> np.ndarray:
    """A mild camera pose: rotation about the frame centre, a little zoom
    and a touch of perspective, as one 3x3 homography."""
    rot = cv2.getRotationMatrix2D((size / 2.0, size / 2.0),
                                  float(rng.uniform(-30, 30)),
                                  float(rng.uniform(0.92, 1.05)))
    rot3 = np.vstack([rot, [0.0, 0.0, 1.0]]).astype(np.float32)
    k = size * float(rng.uniform(0.0, 0.05))
    src = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    dst = src + rng.uniform(-k, k, (4, 2)).astype(np.float32)
    persp = cv2.getPerspectiveTransform(src, dst)
    return (persp @ rot3).astype(np.float32)


def _jpeg_round_trip(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Compression artefacts of a phone photo."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY,
                                         int(rng.uniform(55, 92))])
    if not ok:
        return img
    back = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return back if back is not None else img


def generate_physics_sample(pattern: str, quality: float,
                            rng: np.random.Generator,
                            size: int = SIZE,
                            masks: Optional[dict] = None) -> Tuple[np.ndarray, Dict]:
    """Pour one design through the surface-flow model and photograph it.

    ``quality`` in [0,1] is the barista skill knob: it narrows the pour
    parameters around the route's own numbers (flow, waits, bleed, wiggle
    evenness, offset, drift) and cleans up the photo (crema, foam
    whiteness, focus). Returns (BGR image, labels row): the 0-100 scores
    keyed by SCORE_COLUMNS, ``label``, ``rating``, plus the physics labels
    ``elements`` (distinct elements that survive in the cup) and
    ``cut_quality`` (1 - bleed) and the ``design``/``source`` provenance.
    """
    if pattern not in PATTERNS:
        raise ValueError(f"Can't pour {pattern!r}; one of {PATTERNS}")
    from latte_coach.pour_sim import SimConfig, simulate_route
    q = float(np.clip(quality, 0.0, 1.0))
    failed = pattern == "Failed"

    # ── the pour ────────────────────────────────────────────────────────
    design, source, steps = _pick_route(pattern, rng)
    base_class = pattern if pattern != "Failed" else (canonical_pattern(design) or "Other")
    params = _pour_params(q, failed, rng)
    poured, swapped, n_pour = _perturb_route(steps, params, q, rng)
    n_route = route_elements(base_class, poured)     # as poured: jittered wiggles count
    sim = simulate_route(poured, tempo=params.tempo, fps=30.0,
                         config=SimConfig(n=_SIM_CELLS),
                         seed=int(rng.integers(0, 2 ** 31 - 1)),
                         flow_scale=params.flow_scale,
                         timing_scale=params.timing_scale, bleed=params.bleed)
    elements = surviving_elements(n_route, params, swapped, n_pour)
    cut_quality = round(1.0 - params.bleed, 3)

    # ── the photo ───────────────────────────────────────────────────────
    cup_r = int(size * rng.uniform(0.33, 0.45))
    cup_c = (size // 2 + int(rng.uniform(-0.05, 0.05) * size),
             size // 2 + int(rng.uniform(-0.05, 0.05) * size))
    style, evenness = _physics_style(rng, q)
    img = sim.render(size, style, cup=(cup_c[0], cup_c[1], cup_r))
    cup_mask = np.zeros((size, size), np.uint8)
    cv2.circle(cup_mask, cup_c, cup_r, 255, -1)
    # the simulator's foam mask, placed with the same cup geometry the
    # render used; thresholded where the render's transfer turns white
    lo, hi = style["transfer"]
    span = int(round(2 * cup_r * sim.cfg.extent))
    mask = _place(sim.mask(span, thr=0.5 * (lo + hi)), size, cup_c[0], cup_c[1], span)
    mask = cv2.bitwise_and(mask, cup_mask)
    img = _soft_edges(img, mask, (1 - q) * rng.uniform(1.0, 6.0))
    img = _pale_patches(img, cup_mask, cup_c, cup_r, evenness, rng)
    _add_bubbles(img, mask, rng, badness=(1 - q) * rng.uniform(0.2, 1.0))
    img = _add_sheen(img, mask, cup_r, rng, q)

    # camera pose: image and masks move together, the cup is re-measured
    H = _camera(rng, size)
    table = tuple(int(v) for v in style["table"])
    img = cv2.warpPerspective(img, H, (size, size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=table)
    mask = cv2.warpPerspective(mask, H, (size, size), flags=cv2.INTER_NEAREST)
    cup_mask = cv2.warpPerspective(cup_mask, H, (size, size), flags=cv2.INTER_NEAREST)
    m = cv2.moments(cup_mask)
    if m["m00"] > 0:
        cup_c = (int(round(m["m10"] / m["m00"])), int(round(m["m01"] / m["m00"])))
        cup_r = max(8, int(round(math.sqrt(m["m00"] / 255.0 / math.pi))))

    img = _sensor(img, rng)
    if rng.uniform() < 0.5:
        img = _jpeg_round_trip(img, rng)

    # ── exact labels ────────────────────────────────────────────────────
    results, rating = _exact_labels(img, mask, cup_mask, cup_c, cup_r, rng)
    row = {"label": pattern, "rating": round(rating, 1)}
    row.update({col: results[COLUMN_TO_RESULT_KEY[col]] for col in SCORE_COLUMNS})
    row["elements"] = int(elements)
    row["cut_quality"] = float(cut_quality)
    row["design"] = design
    row["source"] = source
    if masks is not None:        # the exact masks (see generate_sample)
        masks.update({"foam": mask, "cup": cup_mask, "cup_c": cup_c, "cup_r": cup_r})
    return img, row


# ═══════════════════════ route generator (seam model) ═════════════════════
# The inverse-pour set: parametric routes of every family, poured through
# the seam-aware simulator (latte_coach.model.seam_sim) and photographed.
# Labels are what a reverse-engineer needs and a still can actually show:
# the design family, the count the route POURED and the count still
# VISIBLE, wings, the design axis in the photo, the element layout along
# that axis, the primitive sequence and the route itself — plus the exact
# 3-class mask (outside / crema / foam) and an element-id map.
#
# Nuisance variables are drawn INDEPENDENTLY of the count: the total milk
# poured, the design's extent along the cup, the seconds spent on the drops
# and the wiggle amplitude do not grow with the number of tiers or leaves,
# so foam area and extent cannot stand in for a count (a shortcut the older
# physics set allowed: six area/extent scalars matched its count head).
DEFAULT_ROUTES_OUT = "data/synthetic_routes"
ROUTE_SIZE = 512          # photo size (labels); masks are stored at MASK_SIZE
MASK_SIZE = 256
_ROUTE_OTHER = ["Double Rosetta", "Framed Rosetta", "Bear", "Rabbit", "Seahorse",
                "Peacock", "Phoenix", "Lion", "Squirrel", "Cat", "Owl",
                "Heart in a Heart", "Reverse Tulip", "Rosetta in a Tulip"]
# library / corpus designs that belong to a canonical family (a winged
# tulip is a tulip with wings; the real benchmark labels it so)
_ROUTE_FAMILY_DESIGNS = {
    "Tulip": ["Tulip", "Winged Tulip", "Stacked Hearts", "Wave Tulip"],
    "Rosetta": ["Rosetta", "Slosetta"],
    "Heart": ["Heart", "Wave Heart"],
    "Swan": ["Swan"],
    "Monk's Head": ["Monk's Head"],
}


@dataclass
class RouteDesign:
    """A route to pour and what it is meant to draw (canonical frame: the
    design axis runs from the base/stem end toward the cap, +y)."""
    family: str
    steps: list
    wings: int
    head: str                 # "heart" | "dot" | "none"
    design: str
    source: str               # "parametric" | "library" | "corpus"
    nuisance: dict


def _u(rng, a, b):
    return float(rng.uniform(a, b))


def _wing_steps(rng, side_x: Sequence[float]) -> list:
    from latte_coach.spout import _lift, _wiggle
    out = []
    amp, n, secs = _u(rng, 0.06, 0.1), int(rng.integers(4, 9)), _u(rng, 2.0, 3.0)
    y0, y1 = -_u(rng, 0.2, 0.35), _u(rng, 0.25, 0.4)
    for x in side_x:
        out += [_wiggle(x, y0, x, y1, amp, n, secs, "wing"), _lift(_u(rng, 0.4, 0.7))]
    return out


def _tulip_route(rng, n: int, wings: int) -> Tuple[list, dict]:
    from latte_coach.spout import _flood, _integrate, _pull, _push, _stop
    extent = _u(rng, 0.45, 0.95)                  # base -> cap, independent of n
    y_far = -_u(rng, 0.25, 0.5)
    y_far = max(y_far, -0.55)
    y_near = min(y_far + extent, 0.72)
    seconds = _u(rng, 3.5, 7.5)                   # all drops together, independent of n
    f0 = _u(rng, 0.25, 0.45)
    rest = np.array([(1.0 - 0.08 * k) * _u(rng, 0.8, 1.2) for k in range(1, n)], np.float64)
    shares = [f0] + list((1.0 - f0) * rest / rest.sum()) if n > 1 else [1.0]
    stroke = _u(rng, 0.04, 0.14)
    steps = [_integrate()]
    if wings:
        s = _u(rng, 0.36, 0.46)
        steps += _wing_steps(rng, [-s, s] if wings == 2 else [rng.choice([-s, s])])
    for k in range(n):
        y = y_far + (y_near - y_far) * (k / max(n - 1, 1))
        y += rng.normal(0.0, 0.12 * (y_near - y_far) / max(n - 1, 1)) if 0 < k < n - 1 else 0.0
        secs = max(0.5, seconds * shares[k])
        if k == 0:
            steps.append(_flood(0.0, y, secs))
        else:
            steps += [_stop(_u(rng, 0.4, 0.9)), _push(0.0, y + stroke / 2 - 0.06, secs)]
            steps[-1].path = [(0.0, y + stroke / 2), (0.0, y - stroke / 2)]
    if rng.uniform() < 0.9:
        steps += [_stop(_u(rng, 0.4, 0.8)),
                  _pull(0.0, min(y_near + _u(rng, 0.12, 0.25), 0.85), 0.0,
                        max(y_far - _u(rng, 0.15, 0.3), -0.85), _u(rng, 1.1, 1.6))]
    return steps, {"extent": extent, "drop_seconds": seconds, "stroke": stroke}


def _rosetta_route(rng, n: int, wings: int) -> Tuple[list, dict]:
    from latte_coach.spout import _integrate, _pull, _push, _stop, _wiggle
    extent = _u(rng, 0.5, 0.95)
    amp = _u(rng, 0.08, 0.2)
    seconds = _u(rng, 3.0, 7.0)                   # independent of n: the rate varies
    y_far = -_u(rng, 0.3, 0.5)
    y_near = min(y_far + extent, 0.62)
    steps = [_integrate()]
    if wings:
        s = _u(rng, 0.4, 0.5)
        steps += _wing_steps(rng, [-s, s] if wings == 2 else [rng.choice([-s, s])])
    steps.append(_wiggle(0.0, y_far, 0.0, y_near, amp, n, seconds))
    head = "none"
    if rng.uniform() < 0.3:
        steps += [_stop(_u(rng, 0.3, 0.6)), _push(0.0, min(y_near + 0.08, 0.75), _u(rng, 0.5, 0.9))]
        head = "heart"
    if rng.uniform() < 0.9:
        steps.append(_pull(0.0, min(y_near + _u(rng, 0.12, 0.25), 0.85), 0.0,
                           max(y_far - _u(rng, 0.1, 0.25), -0.85), _u(rng, 1.1, 1.6)))
    return steps, {"extent": extent, "wiggle_seconds": seconds, "amp": amp, "head": head}


def _heart_route(rng) -> Tuple[list, dict]:
    from latte_coach.spout import _flood, _integrate, _pull, _wiggle
    seconds = _u(rng, 2.0, 5.0)
    y = _u(rng, -0.15, 0.15)
    steps = [_integrate()]
    ripple = rng.uniform() < 0.35
    if ripple:                                    # a ripple ("wave") heart
        a = _u(rng, 0.05, 0.1)
        steps.append(_wiggle(0.0, y, 0.0, y + _u(rng, 0.0, 0.1), a, int(rng.integers(3, 9)), seconds))
    else:
        steps.append(_flood(0.0, y, seconds))
    if rng.uniform() < 0.95:
        steps.append(_pull(0.0, min(y + _u(rng, 0.45, 0.62), 0.85), 0.0,
                           max(y - _u(rng, 0.5, 0.68), -0.85), _u(rng, 1.1, 1.6)))
    return steps, {"seconds": seconds, "ripple": bool(ripple)}


def _monk_route(rng) -> Tuple[list, dict]:
    from latte_coach.spout import _flood, _integrate, _lift
    seconds = _u(rng, 2.0, 5.0)
    return ([_integrate(), _flood(_u(rng, -0.1, 0.1), _u(rng, -0.1, 0.1), seconds), _lift()],
            {"seconds": seconds})


def _swan_route(rng, n: int, wings: int) -> Tuple[list, dict]:
    from latte_coach.spout import _dot, _draw, _integrate, _lift, _push, _stop, _wiggle
    s = float(rng.choice([-1.0, 1.0]))
    amp, secs = _u(rng, 0.08, 0.14), _u(rng, 2.5, 4.0)
    x = s * _u(rng, 0.22, 0.34)
    steps = [_integrate(), _wiggle(x, -_u(rng, 0.2, 0.3), x, _u(rng, 0.3, 0.4), amp, n, secs, "wing")]
    if wings == 2:
        steps += [_lift(0.5), _wiggle(-x, -0.2, -x, 0.35, amp * 0.8, max(3, n - 2), secs * 0.8, "wing")]
    j = lambda v: v + rng.normal(0.0, 0.04)      # noqa: E731
    neck = [(j(-s * 0.15), j(0.45)), (j(s * 0.2), j(0.25)), (j(s * 0.3), j(-0.1)), (j(s * 0.15), j(-0.35))]
    steps.append(_draw(neck, _u(rng, 1.5, 2.5)))
    hx, hy = neck[-1][0] - s * 0.03, neck[-1][1] - 0.1
    head = "heart" if rng.uniform() < 0.6 else "dot"
    if head == "heart":
        steps += [_stop(0.3), _push(hx, hy, _u(rng, 0.5, 0.8))]
    else:
        steps.append(_dot(hx, hy, _u(rng, 0.4, 0.7)))
    return steps, {"wing_seconds": secs, "amp": amp}


def sample_route_design(family: str, rng: np.random.Generator) -> RouteDesign:
    """A route for ``family`` (one of ROUTE_FAMILIES): mostly parametric
    (count, wings and the nuisance knobs drawn independently), sometimes a
    library / corpus route of a design in that family."""
    from latte_coach.spout import _finalize
    if family == "Other" or rng.uniform() < 0.2:
        pool = []
        names = _ROUTE_OTHER if family == "Other" else _ROUTE_FAMILY_DESIGNS[family]
        for d in names:
            pool += [(d, src, make) for src, make in _route_pool(d)]
        if pool:
            d, src, make = pool[int(rng.integers(len(pool)))]
            wings = 2 if d == "Winged Tulip" else 0
            head = "heart" if family in ("Tulip", "Swan") else "none"
            return RouteDesign(family, make(), wings, head, d, src, {})
    if family == "Tulip":
        n = int(rng.integers(2, 10))
        wings = int(rng.choice([0, 0, 1, 2, 2]))
        steps, nz = _tulip_route(rng, n, wings)
        design = ("Winged " if wings else "") + f"{n}-tier Tulip"
        return RouteDesign(family, _finalize(steps), wings, "heart", design, "parametric", nz)
    if family == "Rosetta":
        n = int(rng.integers(4, 17))
        wings = int(rng.choice([0, 0, 0, 1, 2]))
        steps, nz = _rosetta_route(rng, n, wings)
        return RouteDesign(family, _finalize(steps), wings, nz["head"],
                           f"{n}-leaf Rosetta", "parametric", nz)
    if family == "Swan":
        n = int(rng.integers(3, 10))
        wings = 2 if rng.uniform() < 0.15 else 1
        steps, nz = _swan_route(rng, n, wings)
        return RouteDesign(family, _finalize(steps), wings, "heart", "Swan", "parametric", nz)
    if family == "Heart":
        steps, nz = _heart_route(rng)
        return RouteDesign(family, _finalize(steps), 0, "none",
                           "Ripple Heart" if nz["ripple"] else "Heart", "parametric", nz)
    steps, nz = _monk_route(rng)
    return RouteDesign("Monk's Head", _finalize(steps), 0, "none", "Monk's Head", "parametric", nz)


def _main_wiggle(steps: Sequence):
    """Index of the longest wiggle that is not a wing (the fern), or None."""
    best, best_len = None, 0
    for k, s in enumerate(steps):
        if s.wiggle and (s.tip or "") != "wing" and s.oscillations > best_len:
            best, best_len = k, s.oscillations
    return best


def route_counts(family: str, steps: Sequence, vis: Optional[dict] = None) -> Tuple[int, int]:
    """(intended, visible) count for a poured route in the family's own
    unit: tulip tiers (drops), rosetta leaf rows (oscillations of the fern),
    swan wing leaf rows, 1 for a heart or a monk's head, LOW elements for
    anything else. ``vis`` is ``seam_sim.visible_elements`` of the pour
    (None: visible = intended)."""
    from latte_coach.model.seam_sim import LOW_ELEMENTS
    if family in ("Heart", "Monk's Head"):
        return 1, 1
    if family == "Tulip":
        drops = [k for k, s in enumerate(steps) if s.primitive in ("flood_drop", "push_drop")]
        intended = max(1, len(drops))
        if vis is None:
            return intended, intended
        return intended, max(1, sum(1 for g in vis if g in drops))
    if family in ("Rosetta", "Swan"):
        k = _main_wiggle(steps) if family == "Rosetta" else next(
            (i for i, s in enumerate(steps) if s.wiggle), None)
        if k is None:
            return 1, 1
        intended = max(1, steps[k].oscillations)
        if vis is None:
            return intended, intended
        swings = vis.get(k, {}).get("swings", 0)
        return intended, max(1, int(round(swings / 2.0)))
    low = [k for k, s in enumerate(steps) if s.primitive in LOW_ELEMENTS]
    intended = max(1, len(low))
    if vis is None:
        return intended, intended
    return intended, max(1, sum(1 for g in vis if g in low))


def primitive_sequence(steps: Sequence) -> List[str]:
    """The route's pour primitives in order, stops and lifts dropped and
    repeats of a wiggle's swings kept as one."""
    return [s.primitive for s in steps if s.primitive not in ("stop", "lift")]


def generate_route_sample(family: str, quality: float, rng: np.random.Generator,
                          size: int = ROUTE_SIZE, sim_cells: int = _SIM_CELLS):
    """Pour one route of ``family`` through the seam model and photograph
    it. Returns (BGR image, labels row, extras) where ``extras`` holds the
    exact 3-class mask and element-id map (MASK_SIZE), the route as JSON
    and the element layout."""
    from latte_coach.model import seam_sim
    from latte_coach.spout import route_json
    q = float(np.clip(quality, 0.0, 1.0))
    rd = sample_route_design(family, rng)
    params = _pour_params(q, False, rng)
    poured, _, _ = _perturb_route(rd.steps, params, q, rng)
    start_tilt, level_at = _u(rng, 10.0, 30.0), _u(rng, 0.5, 0.95)
    sim = seam_sim.simulate(poured, tempo=params.tempo, fps=30.0,
                            config=seam_sim.SeamConfig(n=sim_cells),
                            seed=int(rng.integers(0, 2 ** 31 - 1)),
                            flow_scale=params.flow_scale, timing_scale=params.timing_scale,
                            bleed=params.bleed, start_tilt=start_tilt, level_at=level_at)
    vis = seam_sim.visible_elements(sim)
    intended, visible = route_counts(rd.family, poured, vis)
    layout = seam_sim.element_layout(sim, axis=(0.0, 1.0))
    # a photo can be taken from any side of the cup
    theta = _u(rng, 0.0, 360.0)
    seam_sim.rotate(sim, theta)
    Mrot = cv2.getRotationMatrix2D((0.0, 0.0), theta, 1.0)[:, :2]
    ax_grid = Mrot @ np.array([0.0, 1.0])

    cup_r = int(size * rng.uniform(0.33, 0.45))
    cup_c = (size // 2 + int(rng.uniform(-0.05, 0.05) * size),
             size // 2 + int(rng.uniform(-0.05, 0.05) * size))
    style, evenness = _physics_style(rng, q)
    img = sim.render(size, style, cup=(cup_c[0], cup_c[1], cup_r))
    cup_mask = np.zeros((size, size), np.uint8)
    cv2.circle(cup_mask, cup_c, cup_r, 255, -1)
    lo, hi = style["transfer"]
    span = int(round(2 * cup_r * sim.cfg.extent))
    foam_field = cv2.resize(sim.seamed_foam(), (span, span), interpolation=cv2.INTER_LINEAR)
    mask = _place(((foam_field > 0.5 * (lo + hi)) * 255).astype(np.uint8), size, cup_c[0], cup_c[1], span)
    mask = cv2.bitwise_and(mask, cup_mask)
    eid = sim.eid.astype(np.uint8)
    eid_img = _place(cv2.resize(eid, (span, span), interpolation=cv2.INTER_NEAREST),
                     size, cup_c[0], cup_c[1], span)
    eid_img[mask == 0] = 0
    img = _soft_edges(img, mask, (1 - q) * rng.uniform(1.0, 6.0))
    img = _pale_patches(img, cup_mask, cup_c, cup_r, evenness, rng)
    _add_bubbles(img, mask, rng, badness=(1 - q) * rng.uniform(0.2, 1.0))
    img = _add_sheen(img, mask, cup_r, rng, q)
    H = _camera(rng, size)
    table = tuple(int(v) for v in style["table"])
    img = cv2.warpPerspective(img, H, (size, size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=table)
    mask = cv2.warpPerspective(mask, H, (size, size), flags=cv2.INTER_NEAREST)
    cup_mask = cv2.warpPerspective(cup_mask, H, (size, size), flags=cv2.INTER_NEAREST)
    eid_img = cv2.warpPerspective(eid_img, H, (size, size), flags=cv2.INTER_NEAREST)
    # the design axis in the photo: map the cup centre and a point one
    # radius along the axis through the camera
    pts = np.float32([[cup_c], [(cup_c[0] + ax_grid[0] * cup_r, cup_c[1] + ax_grid[1] * cup_r)]])
    tp = cv2.perspectiveTransform(pts, H)[:, 0]
    axv = tp[1] - tp[0]
    axv = axv / max(float(np.hypot(*axv)), 1e-6)
    m = cv2.moments(cup_mask)
    if m["m00"] > 0:
        cup_c = (int(round(m["m10"] / m["m00"])), int(round(m["m01"] / m["m00"])))
        cup_r = max(8, int(round(math.sqrt(m["m00"] / 255.0 / math.pi))))
    img = _sensor(img, rng)
    if rng.uniform() < 0.5:
        img = _jpeg_round_trip(img, rng)
    results, rating = _exact_labels(img, mask, cup_mask, cup_c, cup_r, rng)

    label3 = np.zeros((size, size), np.uint8)
    label3[cup_mask > 0] = 1
    label3[(mask > 0) & (cup_mask > 0)] = 2
    row = {"label": rd.family if rd.family in PATTERNS else "Other", "rating": round(rating, 1)}
    row.update({col: results[COLUMN_TO_RESULT_KEY[col]] for col in SCORE_COLUMNS})
    row["elements"] = int(min(visible, 64))
    row["cut_quality"] = round(1.0 - params.bleed, 3)
    row.update({
        "family": rd.family, "count_intended": int(intended), "count_visible": int(visible),
        "wings": int(rd.wings), "axis_x": round(float(axv[0]), 4), "axis_y": round(float(axv[1]), 4),
        "design": rd.design, "source": rd.source,
    })
    extras = {
        "label3": cv2.resize(label3, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST),
        "eid": cv2.resize(eid_img, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST),
        "route": route_json(poured, params.tempo),
        "layout": layout,
        "meta": {"family": rd.family, "design": rd.design, "source": rd.source,
                 "count_intended": int(intended), "count_visible": int(visible),
                 "wings": int(rd.wings), "head": rd.head, "theta": theta,
                 "axis": [float(axv[0]), float(axv[1])],
                 "primitives": primitive_sequence(poured),
                 "poured_area": float(sim.poured), "flow_scale": params.flow_scale,
                 "timing_scale": params.timing_scale, "bleed": params.bleed,
                 "tempo": params.tempo, "start_tilt": start_tilt, "level_at": level_at,
                 "quality": q, "nuisance": rd.nuisance,
                 "visible_groups": {str(k): v for k, v in vis.items()}},
    }
    return img, row, extras


def _route_worker(args):
    """One route sample (multiprocessing entry point): seed -> files."""
    out, idx, seed = args
    import json
    rng = np.random.default_rng(seed)
    family = ROUTE_FAMILIES[idx % len(ROUTE_FAMILIES)]
    img, row, ex = generate_route_sample(family, float(rng.uniform(0.15, 1.0)), rng)
    sid = f"{idx:05d}"
    out = Path(out)
    cv2.imwrite(str(out / "images" / f"{sid}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(82, 95))])
    cv2.imwrite(str(out / "masks" / f"{sid}.png"), ex["label3"])
    cv2.imwrite(str(out / "elems" / f"{sid}.png"), ex["eid"])
    with open(out / "routes" / f"{sid}.json", "w", encoding="utf-8") as fh:
        json.dump({"route": ex["route"], "layout": ex["layout"], "meta": ex["meta"]}, fh)
    return {"id": sid, **row}


def generate_route_dataset(out_dir: str = DEFAULT_ROUTES_OUT, n: int = 6000,
                           seed: int = 11, workers: int = 8) -> int:
    """Write the inverse-pour set: images/ + labels.csv (the standard
    layout, so ``dataset.load_manifest`` reads it) plus masks/ (3-class
    exact masks), elems/ (element-id maps) and routes/ (route JSON, layout,
    pour parameters). Families cycle, so every family gets n/6 samples."""
    out = Path(out_dir)
    for sub in ("images", "masks", "elems", "routes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for stale in (out / sub).glob("*.*"):
            stale.unlink()
    seeds = np.random.SeedSequence(seed).generate_state(n)
    jobs = [(str(out), i, int(s)) for i, s in enumerate(seeds)]
    rows = []
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            for k, row in enumerate(pool.imap(_route_worker, jobs, chunksize=4), 1):
                rows.append(row)
                if k % 200 == 0:
                    print(f"  {k}/{n} route pours", flush=True)
    else:
        rows = [_route_worker(j) for j in jobs]
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ROUTE_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} route pours to {out}")
    return len(rows)


# ═════════════════════════════ datasets ═══════════════════════════════════
def generate_dataset(out_dir: str, per_class: int = 150, seed: int = 0,
                     classes=None, physics: bool = False) -> int:
    """Write a synthetic dataset in the standard images/ + labels.csv
    layout. ``physics=True`` pours every sample through the simulator and
    writes the physics columns (EXTRA_COLUMNS) as well."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    for stale in img_out.glob("*.jpg"):
        stale.unlink()

    make = generate_physics_sample if physics else generate_sample
    rows = []
    for pattern in (classes or DRAWABLE):
        for _ in range(per_class):
            image, row = make(pattern, rng.uniform(0.05, 1.0), rng)
            sample_id = f"{len(rows):05d}"
            quality = int(rng.uniform(82, 95))
            cv2.imwrite(str(img_out / f"{sample_id}.jpg"), image,
                        [cv2.IMWRITE_JPEG_QUALITY, quality])
            rows.append({"id": sample_id, **row})
        print(f"[{pattern:<12}] {per_class} {'simulated' if physics else 'synthetic'} pours")

    fields = PHYSICS_CSV_FIELDS if physics else CSV_FIELDS
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} samples to {out}")
    return len(rows)


def main():
    ap = argparse.ArgumentParser(
        description="Generate a labelled synthetic latte-art dataset.")
    ap.add_argument("--out", default=None,
                    help=f"output folder (default {DEFAULT_OUT}, or "
                         f"{DEFAULT_PHYSICS_OUT} with --physics)")
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", nargs="*", default=None,
                    help=f"subset of classes (default: all of {DRAWABLE})")
    ap.add_argument("--physics", action="store_true",
                    help="pour each sample through the surface-flow "
                         "simulator (latte_coach.pour_sim) and label the "
                         "element count and cut quality too")
    ap.add_argument("--routes", type=int, default=0, metavar="N",
                    help="write N inverse-pour samples instead: parametric "
                         "routes poured through the seam model "
                         f"(latte_coach.model.seam_sim) into {DEFAULT_ROUTES_OUT}")
    ap.add_argument("--workers", type=int, default=8,
                    help="processes for --routes")
    args = ap.parse_args()
    if args.routes:
        generate_route_dataset(args.out or DEFAULT_ROUTES_OUT, args.routes,
                               args.seed or 11, args.workers)
        return
    out = args.out or (DEFAULT_PHYSICS_OUT if args.physics else DEFAULT_OUT)
    generate_dataset(out, args.per_class, args.seed, args.classes,
                     physics=args.physics)


if __name__ == "__main__":
    main()
