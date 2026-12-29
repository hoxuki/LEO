"""
benchmark.py — the honest real-photo benchmark for perception and reverse
engineering.

Everything the reverse-engineer claims about a REAL cup is scored here,
never on simulated images alone:

* ``benchmarks/real_pours.csv`` — 90 real pours from ``data/pours``
  labelled by eye: design family, tier / leaf count, wings, head type,
  pull-through, view. 69 of them are the pool-split-2 held-out real pours
  (no shipped network trained on them); 21 more tulips and rosettas from
  the training split carry count labels only (no network ever trained on a
  real count). The ``md5`` column pins each row to its image bytes, so a
  rebuilt ``data/pours`` with different ids is detected, not mis-scored.
  Count convention: tulip tiers including the heart cap, the ripples inside
  a tier counted too; rosetta leaf rows on one side; swan wing leaves; 1 for
  a heart or a monk's head. ``layers`` (tulips) is what the app counts and
  the Library names its tulips by: the base and every drop on it that crema
  separates from the next. Counted later (2026-12-29), 17 of the 30 without
  LEO's answer in view.
* ``data/benchmark/masks/<id>.png`` — 30 hand-guided 3-class masks (0
  outside the liquid, 1 crema, 2 foam) of held-out real pours, rebuilt by
  ``scripts/build_benchmark_masks.py`` from ``benchmarks/real_masks.json``
  (an ellipse traced by eye per cup, snapped to the crema/rim edge, and a
  foam threshold tuned by eye per photo, every mask reviewed on an
  overlay). Neither the CV grader nor any network produced them.
* ``data/scraped/champion/`` — a LOCAL-ONLY competition-style set
  (``scripts/build_champion_set.py``): scraped, perceptual-hash
  deduplicated against ``data/pours``, reviewed and labelled by hand.
  Copyrighted: evaluation only, never committed, never trained on.

Every count metric is reported beside the best constant predictor (the
median count of the scored set): a model that does not beat it on MAE has
learned nothing about counting, and the UI must then show a family and a
count range rather than an exact "N-tier" claim.

* ``benchmarks/design_points.csv`` — the hearts, tulips, rosettas and swans
  with design landmarks placed by eye (base, tip; base, head, wing tip), as
  fractions of the photo: the yardstick for whether the re-poured DRAWING
  matches the cup, which an overlap alone cannot tell (two blobs overlap well
  at any angle). The drawings are the app's own (``analyze_app``: its
  JavaScript, run in Node).

    python -m latte_coach.model.benchmark                    # masks + counts
    python -m latte_coach.model.benchmark --drawings [dir]   # the drawing scores (+ sheets, JSON)
                                                             # --open: on the openly licensed photos
    python -m latte_coach.model.benchmark --selfcheck        # the drawing scores mean something
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent / "benchmarks"
REAL_CSV = BENCH_DIR / "real_pours.csv"
MASK_DIR = Path("data/benchmark/masks")
CHAMPION_DIR = Path("data/scraped/champion")
POURS_DIR = Path("data/pours")

FAMILIES = ["Heart", "Tulip", "Rosetta", "Swan", "Monk's Head", "Other"]


@dataclass
class BenchRow:
    id: str
    image_path: Path
    family: str
    count: int
    wings: int
    head: str
    view: str
    split: str                 # heldout | train | champion
    ambiguous: bool = False
    complex: bool = False      # a design the pour grammar cannot express
    subtype: str = ""
    dataset_label: str = ""
    has_mask: bool = False
    crop: str = ""             # "x0 y0 x1 y1" fractions: the cup to read in a wider photo
    layers: int = 0            # a tulip's tiers with crema between them (0: not counted)


def _md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_real(root: Path = POURS_DIR, csv_path: Path = REAL_CSV,
              check_md5: bool = True) -> List[BenchRow]:
    """The hand-labelled real benchmark rows whose image is present (and,
    with ``check_md5``, byte-identical to the labelled one)."""
    root = Path(root)
    if not Path(csv_path).exists():
        return []
    rows: List[BenchRow] = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            img = root / "images" / f"{r['id']}.jpg"
            if not img.exists():
                continue
            if check_md5 and r.get("md5") and _md5(img) != r["md5"]:
                continue
            rows.append(BenchRow(
                id=r["id"], image_path=img, family=r["family"],
                count=int(r["count"]), wings=int(r["wings"]), head=r["head"],
                view=r["view"], split=r["split"],
                ambiguous=r.get("ambiguous") == "1", subtype=r.get("subtype", ""),
                dataset_label=r.get("dataset_label", ""), has_mask=r.get("mask") == "1",
                layers=int(r.get("layers") or 0)))
    return rows


def load_champion(root: Path = CHAMPION_DIR) -> List[BenchRow]:
    """The local-only competition set (empty when it was never built)."""
    root = Path(root)
    lab = root / "labels.csv"
    if not lab.exists():
        return []
    rows = []
    with open(lab, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            img = root / "images" / f"{r['id']}.jpg"
            if img.exists():
                rows.append(BenchRow(
                    id=r["id"], image_path=img, family=r["family"],
                    count=int(r["count"] or 0), wings=int(r["wings"] or 0), head="",
                    view=r.get("view", ""), split="champion",
                    complex=r.get("complex") == "1", subtype=r.get("subtype", "")))
    return rows


JOURNAL_CSV = Path("data/journal/pours.csv")
# The Analyze tab's optional "how many tiers / leaves did you pour?" answer,
# saved with the pour: the barista's own count is the honest real label
# (the POURED count; the photo may show fewer).
JOURNAL_COUNT_COLUMN = "count_poured"


def load_journal_counts(csv_path: Path = JOURNAL_CSV) -> List[BenchRow]:
    """The barista's own element-labelled pours (active learning): rows of
    the journal whose ``count_poured`` is filled in. Empty until the
    Analyze prompt writes that column."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []
    from latte_coach.patterns import canonical_pattern
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                n = int(float(r.get(JOURNAL_COUNT_COLUMN) or ""))
            except ValueError:
                continue
            img = csv_path.parent / "images" / (r.get("filename") or f"{r.get('id')}.jpg")
            fam = canonical_pattern(r.get("design") or r.get("label") or "") or "Other"
            if img.exists() and n >= 1:
                rows.append(BenchRow(id=r.get("id", img.stem), image_path=img, family=fam, count=n,
                                     wings=0, head="", view="", split="journal"))
    return rows


def load_real_masks(mask_dir: Path = MASK_DIR) -> Dict[str, np.ndarray]:
    """{pour id: 3-class uint8 label image at the photo's own size}."""
    import cv2
    out = {}
    for p in sorted(Path(mask_dir).glob("*.png")):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            out[p.stem] = m
    return out


# ─────────────────────────────── metrics ──────────────────────────────────
def count_scores(pred: Sequence[float], true: Sequence[float]) -> dict:
    """exact / within-one accuracy and MAE of rounded count predictions."""
    p = np.rint(np.asarray(pred, np.float64))
    t = np.asarray(true, np.float64)
    if t.size == 0:
        return {"n": 0, "exact": float("nan"), "within1": float("nan"), "mae": float("nan")}
    d = np.abs(p - t)
    return {"n": int(t.size), "exact": float((d == 0).mean()),
            "within1": float((d <= 1).mean()), "mae": float(d.mean())}


def best_constant(true: Sequence[float]) -> dict:
    """The constant that minimises MAE (the median, rounded) and its scores."""
    t = np.asarray(true, np.float64)
    c = float(np.rint(np.median(t))) if t.size else 0.0
    out = count_scores([c] * t.size, t)
    out["constant"] = c
    return out


def iou3(pred: np.ndarray, true: np.ndarray) -> dict:
    """IoU of the cup (classes >= 1) and of the foam (class 2), and their
    mean, between two 3-class label images of the same size."""
    res = {}
    for name, cls in (("cup", 1), ("foam", 2)):
        a = pred >= cls if cls == 1 else pred == cls
        b = true >= cls if cls == 1 else true == cls
        union = np.logical_or(a, b).sum()
        res[name] = float(np.logical_and(a, b).sum() / union) if union else 1.0
    res["mean"] = 0.5 * (res["cup"] + res["foam"])
    return res


def cv_label(image_bgr: np.ndarray, segmentation=None) -> np.ndarray:
    """The CV grader's segmentation as a 3-class label at the photo's size
    (all zeros when the grader finds no cup)."""
    import cv2
    from latte_coach.coach import LatteArtCoach
    h, w = image_bgr.shape[:2]
    seg = segmentation if segmentation is not None else LatteArtCoach().segment(image_bgr)
    lab = np.zeros((h, w), np.uint8)
    if not seg.ok:
        return lab
    small = np.zeros(seg.cup_mask.shape, np.uint8)
    small[seg.cup_mask > 0] = 1
    small[(seg.foam_mask > 0) & (seg.cup_mask > 0)] = 2
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def mask_table(label_fn, masks: Optional[Dict[str, np.ndarray]] = None,
               root: Path = POURS_DIR) -> dict:
    """Score ``label_fn(image_bgr) -> 3-class label`` on the hand masks:
    per-image IoUs and their means."""
    import cv2
    masks = load_real_masks() if masks is None else masks
    per = {}
    for pid, gt in masks.items():
        img = cv2.imread(str(Path(root) / "images" / f"{pid}.jpg"))
        if img is None:
            continue
        pred = label_fn(img)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        per[pid] = iou3(pred, gt)
    agg = {k: float(np.mean([v[k] for v in per.values()])) if per else float("nan")
           for k in ("cup", "foam", "mean")}
    agg["n"] = len(per)
    agg["per_image"] = per
    return agg


# ─────────────────────────────── drawings ─────────────────────────────────
# Does the re-poured drawing look like the cup? Both are compared in the
# rectified cup frame: cup centred, radius DRAW_R pixels of a DRAW_PX square.
# Points are in "cup units" there: (0, 0) the centre, 1 the rim, y down.
DESIGN_CSV = BENCH_DIR / "design_points.csv"
DRAW_PX = 224
DRAW_R = 0.46 * DRAW_PX             # inverse.DISC (kept torch-free)
DRAWING_FAMILIES = ("Heart", "Tulip", "Rosetta", "Swan")
OPEN_CSV = BENCH_DIR / "open_photos.csv"
OPEN_DIR = Path("data/open_photos/raw")
# photos of one and the same pour, found by eye (rosettas have none)
SAME_CUP = [("00170", "00183"), ("00200", "00187"), ("00206", "00207")]


def load_points(csv_path: Path = DESIGN_CSV) -> Dict[str, dict]:
    """{pour id: {"base": (x, y), "tip"|"head"|"wing": ..., "md5": str}},
    the points as fractions of the photo's width and height."""
    if not Path(csv_path).exists():
        return {}
    out = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = {n: (float(r[n + "_x"]), float(r[n + "_y"]))
                 for n in ("base", "tip", "head", "wing") if r.get(n + "_x")}
            out[r["id"]] = {**p, "md5": r.get("md5", "")}
    return out


def load_open(csv_path: Path = OPEN_CSV, root: Path = OPEN_DIR) -> List[BenchRow]:
    """The openly licensed photos (DATA_SOURCES.md, section 9) present on
    disk and byte-identical to the labelled ones; ``load_points(OPEN_CSV)``
    holds their landmarks. Their labels are drafts until ``checked`` = 1."""
    if not Path(csv_path).exists():
        return []
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            img = next(Path(root).glob(r["id"] + ".*"), None)
            if img is not None and _md5(img) == r["md5"]:
                rows.append(BenchRow(
                    id=r["id"], image_path=img, family=r["family"], count=int(r["count"] or 0),
                    wings=int(r["wings"] or 0), head=r["head"], view=r["view"], split="open",
                    crop=r["crop"]))
    return rows


def analyze_app(images: Sequence[np.ndarray], families: Optional[Sequence[str]] = None) -> List[dict]:
    """What the app makes of these photos (BGR): its own JavaScript, run in
    Node by ``scripts/analyze_photos.js`` (which lists the keys). ``families``:
    each design's name, given instead of guessed. A ``fit`` also gets its
    ``render``: the re-poured cup from above, its radius 0.42 of the side."""
    import base64
    import json
    import subprocess
    import tempfile
    import cv2
    script = Path(__file__).resolve().parents[2] / "scripts" / "analyze_photos.js"
    with tempfile.TemporaryDirectory() as td:
        jobs = []
        for i, img in enumerate(images):
            k = min(1.0, 2400 / max(img.shape[:2]))                # the app never measures more (LeoAnalyze.decode)
            if k < 1:
                img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            f = Path(td) / f"{i}.rgba"
            cv2.cvtColor(img, cv2.COLOR_BGR2RGBA).tofile(str(f))
            jobs.append({"file": str(f), "w": img.shape[1], "h": img.shape[0], "scale": k, "family": families[i] if families else None})
        (Path(td) / "list.json").write_text(json.dumps(jobs), encoding="utf-8")
        run = subprocess.run(["node", str(script), str(Path(td) / "list.json"), str(Path(td) / "out.json")],
                             capture_output=True, text=True, encoding="utf-8")
        if run.returncode:
            raise RuntimeError(run.stderr[-2000:])
        got = json.loads((Path(td) / "out.json").read_text(encoding="utf-8"))
    for g, job in zip(got, jobs):
        frame = (g.get("recipe") or {}).get("frame")
        if frame:                                                  # back to the pixels of the photo as it was given
            frame["affine"] = (np.asarray(frame["affine"], np.float64) @ np.diag([job["scale"], job["scale"], 1.0])).tolist()
        if g.get("foam"):
            milk = np.frombuffer(base64.b64decode(g["foam"]), np.uint8).reshape(192, 192).astype(np.float32) / 255
            k = 0.42 * 280 * 2.16 / 192                            # its cells in a 280 px picture
            off = 140 - 0.42 * 280 * 1.08 + 0.5 * k - 0.5
            milk = cv2.warpAffine(milk, np.float32([[k, 0, off], [0, k, off]]), (280, 280))[:, :, None]
            g["recipe"]["fit"]["render"] = np.uint8(np.float32([28, 72, 142]) * (1 - milk) + np.float32([238, 243, 246]) * milk)
    return got


def _turn(degrees: float) -> np.ndarray:
    """A re-pour lies on the photo turned by its fit's ``rotation`` (cv2's sense, y down)."""
    a = np.radians(degrees)
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def pose_points(points, rotation: float, mirrored: bool) -> np.ndarray:
    """Route-frame points (cup units) posed into the rectified frame."""
    p = np.asarray(points, np.float64).reshape(-1, 2) * [-1.0 if mirrored else 1.0, 1.0]
    return p @ _turn(rotation).T


def pose_render(render: np.ndarray, rotation: float, mirrored: bool, size: int = DRAW_PX) -> np.ndarray:
    """``fit["render"]`` (cup radius 0.42 of its size, unposed) laid into the
    rectified frame."""
    import cv2
    c, r = render.shape[0] // 2, int(render.shape[0] * 0.42)
    L = _turn(rotation) @ np.diag([-1.0 if mirrored else 1.0, 1.0]) * (DRAW_R * (size / DRAW_PX) / r)
    off = size / 2.0 - L @ [c, c]
    return cv2.warpAffine(render, np.hstack([L, off[:, None]]), (size, size),
                          flags=cv2.INTER_LINEAR, borderValue=(60, 60, 60))


# Sizes are written for DRAW_PX and follow the picture's own side length.
def _disc(frac: float, size: int = DRAW_PX) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size] - size / 2.0
    return np.hypot(xx, yy) <= frac * DRAW_R * (size / DRAW_PX)


def _lum(bgr: np.ndarray) -> np.ndarray:
    """Luminance; a one-channel picture is its own."""
    import cv2
    if bgr.ndim == 2:
        return bgr.astype(np.float32)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)


def render_foam(posed: np.ndarray) -> np.ndarray:
    """The milk of a posed render (halfway between its crema and its white)."""
    return (_lum(posed) > 150) & _disc(0.98, posed.shape[0])


def _ellipse_kernel(size: int, scale: float = 1.0) -> np.ndarray:
    import cv2
    size = 2 * int(size * scale / 2) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def silhouette(foam: np.ndarray, close: int = 11) -> np.ndarray:
    """The drawing's outline filled in: thin crema lines closed (gaps up to
    ``close`` pixels), holes filled."""
    import cv2
    m = (foam & _disc(0.98, foam.shape[0])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse_kernel(close, foam.shape[0] / DRAW_PX))
    out = np.zeros_like(m)
    cv2.drawContours(out, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
    return out > 0


def moment_ellipse(sil: np.ndarray) -> np.ndarray:
    """The "just draw a blob" baseline: a plain ellipse with the silhouette's
    own centroid, area and second moments."""
    yy, xx = np.nonzero(sil)
    if xx.size < 3:
        return np.zeros_like(sil)
    pts = np.stack([xx, yy], 1).astype(np.float64)
    val, vec = np.linalg.eigh(np.cov(pts.T))
    axes = np.sqrt(np.maximum(val, 1e-3))
    axes *= np.sqrt(xx.size / (np.pi * axes[0] * axes[1]))       # same area
    gy, gx = np.mgrid[0:sil.shape[0], 0:sil.shape[1]]
    q = (np.stack([gx, gy], -1) - pts.mean(0)) @ vec / axes
    return (q ** 2).sum(-1) <= 1.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _stripes(bgr: np.ndarray, foam: np.ndarray):
    """Structure tensor of the luminance inside the drawing: (orientation
    doubled, as a complex unit number; coherence 0-1, zero where flat). The
    drawing's own outer outline is left out — it is ``outline_iou``'s job, and
    any round blob's edge runs the way a rosetta's outer arcs do."""
    import cv2
    g = _lum(bgr)
    size, k = g.shape[0], g.shape[0] / DRAW_PX
    lo, hi = np.percentile(g[_disc(0.9, size)], (5, 95))
    g = cv2.GaussianBlur(g / max(float(hi - lo), 50.0), (0, 0), 1.0 * k)
    envelope = silhouette(foam, 31).astype(np.uint8)
    inner = (cv2.erode(envelope, _ellipse_kernel(9, k)) > 0) & _disc(0.93, size)    # nor the cup's rim
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=0.125 * k) * inner
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, scale=0.125 * k) * inner
    xx, yy, xy = (cv2.GaussianBlur(v, (0, 0), 4.0 * k) for v in (gx * gx, gy * gy, gx * gy))
    d = (xx - yy) + 2j * xy
    e = xx + yy
    coherence = np.abs(d) / (e + 1e-12) * e / (e + 1e-4)
    return d / (np.abs(d) + 1e-12), coherence


def leaves_score(photo: np.ndarray, photo_foam: np.ndarray, posed: np.ndarray) -> float:
    """Do the stripes run the same way? -1 to 1, inside 0.9 of the cup radius
    and the union of the two silhouettes: 1 the same drawing, 0 a featureless
    blob, about 0 or below for stripes crossing the photo's. Coherence-weighted
    cos of twice the angle between the two orientations, over the mean squared
    coherence — so stripes only one picture has count against it."""
    foam = render_foam(posed)
    (da, ca), (db, cb) = _stripes(photo, photo_foam), _stripes(posed, foam)
    m = (silhouette(photo_foam) | silhouette(foam)) & _disc(0.9, foam.shape[0])
    num = (ca * cb * np.real(da * np.conj(db)))[m].sum()
    den = 0.5 * (ca ** 2 + cb ** 2)[m].sum()
    return float(num / den) if den > 0 else 0.0


def axis_error(base, tip, rotation: float) -> float:
    """Degrees (0-180, 180 = upside down) between the labelled base -> tip and
    the re-pour's, which after posing is (sin, cos) of its rotation."""
    v = np.subtract(tip, base).astype(np.float64)
    w = _turn(rotation) @ [0.0, 1.0]
    cos = float(v @ w / (np.linalg.norm(v) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def swan_landmarks(steps: Sequence):
    """(head, wing tip) of a swan route (route_json steps), in its own frame:
    the last drop, and the wiggle's end farthest from the base (+y)."""
    head = next((np.mean(s["path"], axis=0) for s in reversed(list(steps))
                 if s["primitive"] in ("dot", "push_drop", "flood_drop")), None)
    ends = [s["path"][i] for s in steps if s["primitive"] == "wiggle" for i in (0, -1)]
    return head, (np.asarray(max(ends, key=lambda p: p[1])) if ends else None)


def drawing_base(render: np.ndarray) -> np.ndarray:
    """The re-pour's own base in route cup units: the middle of the tenth of
    its milk nearest the base end (-y)."""
    yy, xx = np.nonzero(render_foam(pose_render(render, 0.0, False)))
    if not yy.size:
        return np.zeros(2)
    low = yy <= np.percentile(yy, 10)
    return (np.array([xx[low].mean(), yy[low].mean()]) - DRAW_PX / 2.0) / DRAW_R


def same_sides(a, b) -> bool:
    """Head and wing on the same sides in two (base, head, wing) triples."""
    s = []
    for o, h, w in (a, b):
        (x, y), (u, v) = np.subtract(h, o), np.subtract(w, o)
        s.append(float(x * v - y * u))
    return bool(s[0] * s[1] > 0)


def score_drawing(photo: np.ndarray, photo_foam: np.ndarray, fit: dict,
                  points: dict, steps: Optional[Sequence] = None) -> dict:
    """All the drawing numbers for one cup. ``photo``: the rectified photo;
    ``photo_foam``: its milk (bool, same frame); ``fit``: the app's fit;
    ``points``: the labelled landmarks in cup units.

    axis_err     degrees between labelled and re-poured base -> tip (swan:
                 base -> midpoint of head and wing tip)
    outline_iou  overlap of the two filled silhouettes
    ellipse_iou  the same for a plain ellipse; gain = outline - ellipse
    leaves       see leaves_score
    head_err, wing_err (swan)  cup radii from labelled to re-poured
    side_ok (swan)             head and wing on the photo's sides"""
    rot, mir = fit["rotation"], fit["mirrored"]
    posed = pose_render(fit["render"], rot, mir)
    a, b = silhouette(photo_foam), silhouette(render_foam(posed))
    tip = points.get("tip", None)
    if tip is None:
        tip = np.add(points["head"], points["wing"]) / 2.0
    out = {"axis_err": axis_error(points["base"], tip, rot),
           "outline_iou": mask_iou(a, b), "ellipse_iou": mask_iou(a, moment_ellipse(a)),
           "leaves": leaves_score(photo, photo_foam, posed)}
    out["gain"] = out["outline_iou"] - out["ellipse_iou"]
    if "head" in points:
        head, wing = swan_landmarks(steps or [])
        if head is not None and wing is not None:
            base, head, wing = pose_points([drawing_base(fit["render"]), head, wing], rot, mir)
            out["head_err"] = float(np.linalg.norm(head - points["head"]))
            out["wing_err"] = float(np.linalg.norm(wing - points["wing"]))
            out["side_ok"] = same_sides((points["base"], points["head"], points["wing"]),
                                        (base, head, wing))
            out["repour_points"] = {"head": head.tolist(), "wing": wing.tolist()}
    return out


def _px(p) -> tuple:
    return tuple(int(v) for v in np.rint(np.asarray(p) * DRAW_R + DRAW_PX / 2.0))


def _tile(rec: dict, photo, photo_foam, fit, points) -> np.ndarray:
    """labelled photo | silhouettes (photo red, re-pour blue, both white) |
    posed re-pour with its own arrow."""
    import cv2
    left, over = photo.copy(), np.zeros_like(photo)
    over[silhouette(photo_foam), 2] = 255
    right = np.full_like(photo, 60)
    if fit:
        right = pose_render(fit["render"], fit["rotation"], fit["mirrored"])
        b = silhouette(render_foam(right))
        over[b, 0] = 255
        over[b & (over[:, :, 2] > 0), 1] = 255
        d = _turn(fit["rotation"]) @ [0.0, 0.6]
        cv2.arrowedLine(right, _px(-d), _px(d), (0, 255, 0), 2, cv2.LINE_AA)
    if points:
        tip = points["tip"] if "tip" in points else np.add(points["head"], points["wing"]) / 2.0
        cv2.arrowedLine(left, _px(points["base"]), _px(tip), (0, 255, 0), 2, cv2.LINE_AA)
        for img, pts in ((left, points), (right, rec.get("repour_points", {}))):
            for name, col in (("head", (255, 0, 0)), ("wing", (0, 255, 255))):
                if name in pts:
                    cv2.circle(img, _px(pts[name]), 5, col, -1, cv2.LINE_AA)
    cap = np.zeros((36, 3 * DRAW_PX, 3), np.uint8)
    if "axis_err" in rec:
        lines = [f"{rec['id']}  axis {rec['axis_err']:.0f}  outline {rec['outline_iou']:.2f} "
                 f"(ellipse {rec['ellipse_iou']:.2f}, {rec['gain']:+.2f})  leaves {rec['leaves']:+.2f}",
                 f"app: overlap {rec['iou']:.2f} {'SHOWN' if rec['passed'] else 'not shown'}"]
        if "head_err" in rec:
            lines[1] += (f"   head {rec['head_err']:.2f}  wing {rec['wing_err']:.2f}  "
                         f"side {'ok' if rec['side_ok'] else 'WRONG'}")
    else:
        lines = [f"{rec['id']}  no fit"]
    for k, t in enumerate(lines):
        cv2.putText(cap, t, (4, 14 + 16 * k), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([cap, np.hstack([left, over, right])])


def _summary(recs: List[dict]) -> dict:
    """Medians over the cups that have the number; shares over ALL cups (a cup
    with no fit, or no drawing to score, counts as a miss)."""
    def med(k):
        v = [r[k] for r in recs if k in r]
        return float(np.median(v)) if v else None

    def share(test):
        return float(np.mean([float(test(r)) for r in recs])) if recs else None

    out = {"n": len(recs), "fitted": sum("iou" in r for r in recs),
           "pass_share": share(lambda r: r.get("passed", 0.0))}
    if any("layers_off" in r for r in recs):
        out["layers_share"] = share(lambda r: r.get("layers_off", 9) == 0)
        out["layers_near_share"] = share(lambda r: r.get("layers_off", 9) <= 1)
    if any("axis_err" in r for r in recs):
        out.update({k: med(k) for k in ("iou", "axis_err", "outline_iou", "ellipse_iou",
                                        "gain", "leaves", "head_err", "wing_err")})
        out["axis_ok_share"] = share(lambda r: r.get("axis_err", 999.0) <= 20)
        out["beat_ellipse_share"] = share(lambda r: r.get("gain", -1.0) > 0)
        if any("side_ok" in r for r in recs):
            out["side_ok_share"] = share(lambda r: r.get("side_ok", 0.0))
    return out


def _per_cup(recs: List[dict]) -> List[dict]:
    """One record per distinct pour: the photos of one cup averaged."""
    groups: Dict[str, List[dict]] = {}
    for r in recs:
        key = next((g[0] for g in SAME_CUP if r["id"] in g), r["id"])
        groups.setdefault(key, []).append(r)
    out = []
    for key, g in groups.items():
        keys = {k for r in g for k, v in r.items() if isinstance(v, (bool, float))}
        out.append({"id": key, **{k: float(np.mean([r[k] for r in g if k in r])) for k in keys}})
    return out


def bench_drawings(rows: Sequence[BenchRow], out_dir=None,
                   points: Optional[Dict[str, dict]] = None) -> dict:
    """Let the app re-pour ``rows`` (each given its right name) and score
    every drawing against the labelled photo. Rows without labelled points
    get only the app's own ``iou`` and ``passed``.
    Returns {"rows": [...], "families": {family: {"photos": summary,
    "cups": summary}}}; with ``out_dir``, also writes the sheets and
    ``drawings.json`` there."""
    import json
    import cv2
    from latte_coach.model.segmenter import load_segmenter
    points = load_points() if points is None else points
    masks = load_real_masks()
    seg = load_segmenter()
    recs, tiles, photos = [], {}, []
    for row in rows:
        img = cv2.imread(str(row.image_path))
        full_h, full_w = img.shape[:2]
        x0 = y0 = 0
        if row.crop:
            fx0, fy0, fx1, fy1 = map(float, row.crop.split())
            x0, y0 = round(fx0 * full_w), round(fy0 * full_h)
            img = img[y0:round(fy1 * full_h), x0:round(fx1 * full_w)]
        photos.append((img, full_w, full_h, x0, y0))
    done = analyze_app([p[0] for p in photos], [row.family for row in rows])
    for row, (img, full_w, full_h, x0, y0), got in zip(rows, photos, done):
        rec = got.get("recipe") or {}
        fit, frame = rec.get("fit"), rec.get("frame")
        out = {"id": row.id, "family": row.family}
        if fit:
            out.update(iou=float(fit["iou"]), passed=bool(fit["passed"]),
                       rotation=float(fit["rotation"]), mirrored=bool(fit["mirrored"]))
            if row.layers:
                out["layers_off"] = float(abs(fit["count"] - row.layers))
        pt = points.get(row.id)
        if pt and pt["md5"] and pt["md5"] != _md5(row.image_path):
            pt = None
        if pt and frame:
            A = np.asarray(frame["affine"], np.float64) * (DRAW_PX / frame["size"])
            pts = {n: (A @ [x * full_w - x0, y * full_h - y0, 1.0] - DRAW_PX / 2.0) / DRAW_R
                   for n, (x, y) in ((n, v) for n, v in pt.items() if n != "md5")}
            scale = np.sqrt(abs(np.linalg.det(A[:, :2])))
            smooth = cv2.GaussianBlur(img, (0, 0), 0.4 / scale) if scale < 0.8 else img
            photo = cv2.warpAffine(smooth, A, (DRAW_PX, DRAW_PX), flags=cv2.INTER_LINEAR)
            lab = masks[row.id] if row.id in masks else seg.label(img)
            foam = cv2.warpAffine((lab == 2).astype(np.float32), A, (DRAW_PX, DRAW_PX)) > 0.5
            if fit:
                out.update(score_drawing(photo, foam, fit, pts, fit.get("steps")))
            if out_dir:
                tiles.setdefault(row.family, []).append(_tile(out, photo, foam, fit, pts))
        recs.append(out)
    fams = {}
    for f in dict.fromkeys(r["family"] for r in recs):
        g = [r for r in recs if r["family"] == f]
        fams[f] = {"photos": _summary(g), "cups": _summary(_per_cup(g))}
    result = {"rows": recs, "families": fams}
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for f, t in tiles.items():
            t += [np.zeros_like(t[0])] * (len(t) % 2)
            for k in range(0, len(t), 12):
                page = np.vstack([np.hstack([t[i], np.zeros((t[i].shape[0], 8, 3), np.uint8), t[i + 1]])
                                  for i in range(k, min(k + 12, len(t)), 2)])
                cv2.imwrite(str(out_dir / f"drawings_{f.lower()}_{k // 12}.jpg"), page)
        with open(out_dir / "drawings.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(result, fh, indent=1)
    return result


def fmt_drawings(result: dict) -> str:
    cols = [("n", "n", "d"), ("fitted", "drawn", "d"), ("pass_share", "shown", "%"), ("iou", "iou", "f"),
            ("axis_err", "axis_err", "a"), ("axis_ok_share", "axis<=20", "%"),
            ("outline_iou", "outline", "f"), ("ellipse_iou", "ellipse", "f"), ("gain", "gain", "s"),
            ("beat_ellipse_share", "beats", "%"), ("leaves", "leaves", "s"), ("head_err", "head", "f"),
            ("wing_err", "wing", "f"), ("side_ok_share", "side_ok", "%"), ("layers_share", "layers", "%"), ("layers_near_share", "+-1", "%")]
    form = {"d": "{:d}", "%": "{:.0%}", "f": "{:.2f}", "a": "{:.0f}", "s": "{:+.2f}"}
    lines = [" " * 16 + "".join(f"{h:>9}" for _, h, _ in cols)]
    for fam, both in result["families"].items():
        for name, s in both.items():
            lines.append(f"{fam + ' ' + name:<16}" + "".join(
                f"{form[t].format(s[k]) if s.get(k) is not None else '-':>9}" for k, _, t in cols))
    return "\n".join(lines)


def _selfcheck():
    """The drawing scores on drawings we know: the sample rosetta and swan (poured by the simulator), used as the photo."""
    import cv2
    from latte_coach.spout import resolve_route, route_json
    from latte_coach.ui.demo import SAMPLE_DESIGNS, sample_cup

    def cup(design):                            # as it was poured, the base at the far rim
        img = cv2.resize(sample_cup(design), (280, 280), interpolation=cv2.INTER_AREA)
        return cv2.warpAffine(img, cv2.getRotationMatrix2D((139.5, 139.5), -SAMPLE_DESIGNS[design], 1.0), (280, 280), borderMode=cv2.BORDER_REPLICATE)
    render = cup("Rosetta")
    photo = pose_render(render, 0.0, False)
    foam = render_foam(photo)
    labels = {"base": (0.0, -0.5), "tip": (0.0, 0.5)}
    s = {d: score_drawing(photo, foam, {"render": render, "rotation": d, "mirrored": False}, labels)
         for d in (0, 30, 90, 180)}
    for d, v in s.items():
        print(f"turned {d:>3}: axis_err {v['axis_err']:5.1f}  outline {v['outline_iou']:.2f}  "
              f"ellipse {v['ellipse_iou']:.2f}  leaves {v['leaves']:+.2f}")
        assert abs(v["axis_err"] - d) < 0.1, "axis_err"
    assert s[0]["outline_iou"] > 0.99 and s[0]["gain"] > 0.05, "outline"
    assert s[0]["leaves"] > 0.99, "leaves: same drawing"
    assert s[30]["leaves"] < 0.6 and s[90]["leaves"] < 0.1 and s[180]["leaves"] < 0.6, "leaves: turned"
    blob = photo.copy()
    blob[_disc(1.0)] = (28, 72, 142)
    blob[moment_ellipse(silhouette(foam))] = (238, 243, 246)
    v = leaves_score(photo, foam, blob)
    print(f"ellipse as the drawing: leaves {v:+.2f}")
    assert abs(v) < 0.05, "leaves: blob"

    # posing: points and pictures agree
    dot = np.full_like(render, (28, 72, 142))
    y, x = np.mgrid[0:280, 0:280]
    dot[np.hypot(x - (140 + 0.5 * 117), y - (140 + 0.2 * 117)) < 8] = (238, 243, 246)
    for rot, mir in ((0, False), (90, False), (40, True)):
        yy, xx = np.nonzero(render_foam(pose_render(dot, rot, mir)))
        seen = (np.array([xx.mean(), yy.mean()]) - DRAW_PX / 2.0) / DRAW_R
        assert np.linalg.norm(seen - pose_points((0.5, 0.2), rot, mir)[0]) < 0.03, "posing"

    # swan: its own route scores zero; mirrored, the sides are wrong
    steps, swan = route_json(resolve_route("Swan").steps), cup("Swan")
    head, wing = swan_landmarks(steps)
    base = drawing_base(swan)
    for rot in (0.0, 70.0):
        lab = dict(zip(("base", "head", "wing"), pose_points([base, head, wing], rot, False)))
        pic = pose_render(swan, rot, False)
        good, bad = (score_drawing(pic, render_foam(pic), {"render": swan, "rotation": rot, "mirrored": m},
                                   lab, steps) for m in (False, True))
        assert good["head_err"] < 1e-6 and good["wing_err"] < 1e-6 and good["side_ok"], "swan: itself"
        assert not bad["side_ok"] and bad["wing_err"] > 0.2, "swan: mirrored"
    print("self-check passed")


def fmt_counts(name: str, s: dict) -> str:
    return (f"{name:<34} n={s['n']:>3}  exact {s['exact']:6.1%}  within-1 "
            f"{s['within1']:6.1%}  MAE {s['mae']:.2f}")


def _main():
    rows = load_real()
    masks = load_real_masks()
    champ = load_champion()
    print(f"real benchmark: {len(rows)} pours ({sum(r.split == 'heldout' for r in rows)} "
          f"held out), {len(masks)} hand masks; champion set: {len(champ)} "
          "(local only)")
    if masks:
        t = mask_table(cv_label, masks)
        print(f"CV grader mask vs hand masks: cup IoU {t['cup']:.3f}  foam IoU "
              f"{t['foam']:.3f}  mean {t['mean']:.3f}")
        try:
            from latte_coach.model.segmenter import load_segmenter
            seg = load_segmenter()
            if seg is not None:
                t2 = mask_table(lambda im: seg.label(im), masks)
                print(f"learned segmenter vs hand masks: cup IoU {t2['cup']:.3f}  foam IoU "
                      f"{t2['foam']:.3f}  mean {t2['mean']:.3f}")
        except ImportError:
            pass
    for fam in ("Tulip", "Rosetta", "Swan"):
        c = [r.count for r in rows if r.family == fam]
        if c:
            print(fmt_counts(f"best constant, real {fam}", best_constant(c)))


if __name__ == "__main__":
    import sys
    if "--selfcheck" in sys.argv:
        _selfcheck()
    elif "--drawings" in sys.argv:
        # --open: the openly licensed photos instead of the hand-labelled pours
        open_set = "--open" in sys.argv
        rows = [r for r in (load_open() if open_set else load_real()) if r.family in DRAWING_FAMILIES]
        out_dir = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
        points = load_points(OPEN_CSV if open_set else DESIGN_CSV)
        print(fmt_drawings(bench_drawings(rows, out_dir=out_dir, points=points)))
    else:
        _main()
