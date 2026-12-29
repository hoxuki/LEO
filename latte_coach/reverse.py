"""
reverse.py — reverse-engineer a pour: from a photo to pouring instructions.

Fully offline. Two layers:

* **Measured structure** (classical CV, the grader's own segmentation):
  solidity, contour complexity, convexity defects, banding along the
  principal axis — kept for the recipe text and as the fallback when no
  model is installed.
* **Learned reading** (``latte_coach.model``): the learned cup / crema /
  foam segmenter (``segmenter.py``, far better than the CV mask on real
  photos) and the mask-space inverse-pour network (``inverse.py``: family,
  visible count, wings, design axis and element slots, trained on the seam
  model's simulated pours).

This names and counts a design. Pouring it again after the photo is the app's job (``web/analyze/redraw.js``, on the
practice simulator); ``web/analyze/reverse.js`` is this module in JavaScript plus that re-pour.

Entry points:
  * ``reverse_engineer(image_bgr, pattern=None, segmentation=None,
    hints=None, engine=None)`` — a tutorial dict (same shape as
    ``tutorials.TUTORIALS`` entries) plus ``structure``, ``family``,
    ``count`` (exact only where the real benchmark allows it, a range
    otherwise), ``declined`` and a one-line ``verdict``; None when no cup
    is found.
  * ``compose_walkthrough(design_name)`` — a walkthrough for a design by
    name from the pour-primitive grammar.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from latte_coach.coach import LatteArtCoach, Segmentation, _deep_defects

# ───────────────────────── pour primitives ────────────────────────────────
# Each primitive is a reusable instruction block: how you physically pour
# that element. Structure analysis and the name grammar both compose these.
PRIMITIVES: Dict[str, dict] = {
    "integrate": {
        "step": "Integration: pour from ~5 cm above the surface with a thin, "
                "steady stream, circling gently, until the cup is ~55% full.",
        "why": "Builds the brown canvas and mixes milk under the crema so "
               "later foam floats instead of sinking.",
    },
    "flood_drop": {
        "step": "Drop & flood: lower the spout to touch the crema and open "
                "the flow — a white circle blooms where the stream lands.",
        "why": "Low spout + fast flow is what makes foam surface.",
    },
    "push_drop": {
        "step": "Pushed drop: stop the flow fully, re-drop slightly behind "
                "the last element, and push forward with a short burst so it "
                "nests into the previous shape.",
        "why": "Each stop-start creates one clean stacked tier.",
    },
    "wiggle": {
        "step": "Wiggle: hold the spout low and oscillate the wrist "
                "side-to-side (~1 cm, steady rhythm) while drifting slowly "
                "backward — leaves stack symmetrically as you go.",
        "why": "Constant amplitude + slow drift = even, crisp leaves.",
    },
    "draw_line": {
        "step": "Drawn line: lift 2-3 cm, thin the stream to a thread, and "
                "draw the line with your whole arm, lifting cleanly to end it.",
        "why": "A high, thin stream cuts through the surface instead of "
               "flooding it — that's what draws instead of blobs.",
    },
    "pull_through": {
        "step": "Pull-through: lift 2-3 cm, thin the stream, and draw "
                "straight through the pattern to the near rim, then cut the "
                "flow.",
        "why": "The pull-through binds the elements and gives the design "
               "its point/stem.",
    },
    "dot": {
        "step": "Dot: from low height, give one brief pulse of flow to leave "
                "a small clean circle, then lift immediately.",
        "why": "Dots read as eyes/tails/accents — hesitate and they smear.",
    },
}

_INTEGRATE = "integrate"
_COACH = LatteArtCoach()          # stateless: one shared grader is enough


# ───────────────────────── structure analysis ─────────────────────────────
def _band_count(rotated: np.ndarray) -> int:
    """Count distinct bands along the pattern's long axis (already rotated
    vertical) — tulip tiers / rosetta leaf rows show up as alternating
    thick-thin."""
    rows = (rotated > 0).sum(axis=1).astype(np.float32)
    rows = rows[rows > 0]
    if rows.size < 8:
        return 0
    smooth = np.convolve(rows, np.ones(5) / 5.0, mode="same")
    mean_w = smooth.mean()
    # count crossings from below-mean to above-mean = distinct wide bands
    above = smooth > mean_w
    return int(np.sum(~above[:-1] & above[1:]) + (1 if above[0] else 0))


def analyze_structure(image_bgr: np.ndarray,
                      segmentation: Optional[Segmentation] = None) -> Optional[dict]:
    """Decompose the foam pattern into measurable structure. None = no cup
    or no pattern worth describing."""
    if segmentation is None:
        if image_bgr is None or image_bgr.size == 0 or min(image_bgr.shape[:2]) < 64:
            return None
        segmentation = _COACH.segment(image_bgr)
    seg = segmentation
    if not seg.ok:
        return None
    foam, radius, center = seg.foam_mask, seg.cup_radius, seg.cup_center

    cup_area = seg.cup_area
    coverage = float(seg.foam_area) / cup_area
    if coverage < 0.02:
        return None

    contours, _ = cv2.findContours(foam, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > cup_area * 0.005]
    if not contours:
        return None
    main = max(contours, key=cv2.contourArea)
    main_area = cv2.contourArea(main)

    # element counting: deep convexity defects of the main contour
    deep_defects = _deep_defects(main, radius * 0.035) if len(main) > 4 else 0

    hull_area = max(cv2.contourArea(cv2.convexHull(main)), 1.0)
    solidity = float(main_area / hull_area)
    perim = cv2.arcLength(main, True)
    complexity = perim / (2.0 * np.sqrt(np.pi * max(main_area, 1.0)))

    # elongation of the pattern (fern/swan vs round heart/circle)
    (_, _), (mw, mh), _ = cv2.minAreaRect(main)
    elongation = max(mw, mh) / max(min(mw, mh), 1.0)

    # one principal-axis rotation serves both the banding and the symmetry
    rot = LatteArtCoach.principal_rotation(foam)
    bands = _band_count(rot[0]) if rot is not None else 0
    symmetry = (_COACH._analyze_symmetry_pca(foam, center, radius, rotated=rot[0])
                if rot is not None else 0.0)
    n_blobs = len(contours)

    # ── classify the structure into a pour recipe ─────────────────────
    if solidity > 0.9 and complexity < 1.35 and deep_defects <= 1:
        kind = "circle"                     # monk's head / plain blob
    elif complexity >= 2.2 or (deep_defects >= 6 and elongation >= 1.3):
        # many serrations: fern-family. Asymmetric fern + extras = swan-ish
        kind = "fern" if symmetry >= 55 or n_blobs == 1 else "fern_composite"
    elif deep_defects >= 2 and bands >= 2 and solidity < 0.92:
        kind = "stack"                      # tulip-family stacked tiers
    elif deep_defects in (1, 2) and solidity > 0.75:
        kind = "notched_circle"             # heart (lobes + point)
    else:
        kind = "freeform"

    return {
        "kind": kind,
        "coverage": round(coverage, 3),
        "n_elements": max(bands, deep_defects // 2 + 1, 1),
        "n_blobs": n_blobs,
        "solidity": round(solidity, 3),
        "complexity": round(complexity, 2),
        "elongation": round(elongation, 2),
        "symmetry": symmetry,
        "deep_defects": deep_defects,
    }


# ─────────────────────── walkthrough generation ───────────────────────────
def _steps(*parts: str) -> List[str]:
    return [f"{i}. {PRIMITIVES[p]['step']}" for i, p in enumerate(parts, 1)]


def _recipe_for_structure(s: dict) -> dict:
    """Map a detected structure to primitives + narrative."""
    kind = s["kind"]
    n = s["n_elements"]

    if kind == "circle":
        return {
            "design_name": "Monk's Head (as poured)",
            "difficulty": "Beginner",
            "summary": "A single flooded circle — one drop, held steady.",
            "milestones": _steps(_INTEGRATE, "flood_drop") + [
                "3. Hold the spout perfectly still while the circle grows to "
                f"about {int(s['coverage'] * 100)}% of the surface, then lift "
                "cleanly to cut the flow."],
            "key_variable": "Spout height at the drop — even 1 cm too high "
                            "washes the circle out.",
            "primitives": [_INTEGRATE, "flood_drop"],
        }
    if kind == "notched_circle":
        return {
            "design_name": "Heart (as poured)",
            "difficulty": "Beginner",
            "summary": "A flooded circle finished with one pull-through.",
            "milestones": _steps(_INTEGRATE, "flood_drop", "pull_through"),
            "key_variable": "The pull-through must be high and thin — a low, "
                            "fat cut smears the notch.",
            "primitives": [_INTEGRATE, "flood_drop", "pull_through"],
        }
    if kind == "stack":
        return {
            "design_name": f"{n}-Tier Tulip (as poured)",
            "difficulty": "Intermediate" if n <= 3 else "Advanced",
            "summary": f"About {n} stacked pushed drops capped with a "
                       "pull-through.",
            "milestones": (_steps(_INTEGRATE, "flood_drop")
                           + [f"3. Repeat the pushed drop {max(n - 1, 1)} "
                              "more time(s): " + PRIMITIVES["push_drop"]["step"]]
                           + [f"4. {PRIMITIVES['pull_through']['step']}"]),
            "key_variable": "Full flow stops between drops — bleeding flow "
                            "merges the tiers.",
            "primitives": [_INTEGRATE, "flood_drop", "push_drop",
                           "pull_through"],
        }
    if kind == "fern":
        pairs = max(s["n_elements"], 3)
        return {
            "design_name": "Rosetta (as poured)",
            "difficulty": "Intermediate",
            "summary": f"A wiggled fern (~{pairs} leaf rows) with a stem "
                       "pulled through.",
            "milestones": (_steps(_INTEGRATE)
                           + ["2. Drop at the back third of the cup and start "
                              "the wiggle: " + PRIMITIVES["wiggle"]["step"]]
                           + [f"3. {PRIMITIVES['pull_through']['step']}"]),
            "key_variable": "Wrist-only oscillation at constant amplitude; "
                            "the arm only controls backward drift.",
            "primitives": [_INTEGRATE, "wiggle", "pull_through"],
        }
    if kind == "fern_composite":
        return {
            "design_name": "Swan-family composite (as poured)",
            "difficulty": "Advanced",
            "summary": "A wiggled wing plus drawn neck-and-head elements — "
                       "poured as a rosetta that keeps moving.",
            "milestones": (_steps(_INTEGRATE)
                           + ["2. Wing: pour a compact rosetta on one half "
                              "of the cup: " + PRIMITIVES["wiggle"]["step"]]
                           + ["3. Neck: without stopping, thin the stream "
                              "and " + PRIMITIVES["draw_line"]["step"]]
                           + ["4. Head: finish with a small heart or dot at "
                              "the end of the curve: "
                              + PRIMITIVES["dot"]["step"]]),
            "key_variable": "Milk must stay wet enough to draw the line work "
                            "— pour the composite early, within ~20 s.",
            "primitives": [_INTEGRATE, "wiggle", "draw_line", "dot"],
        }
    return {
        "design_name": "Freeform pour (as poured)",
        "difficulty": "Beginner",
        "summary": "No canonical structure detected — likely an interrupted "
                   "or drifting pour.",
        "milestones": _steps(_INTEGRATE, "flood_drop") + [
            "3. Practice holding one element steady before combining "
            "movements — a clean monk's head is the foundation."],
        "key_variable": "Commit to one primitive per pour until it's clean.",
        "primitives": [_INTEGRATE, "flood_drop"],
    }


# Canonical NN pattern label → the structural recipe family it belongs to.
_PATTERN_TO_KIND = {
    "Monk's Head": "circle",
    "Heart": "notched_circle",
    "Tulip": "stack",
    "Rosetta": "fern",
    "Swan": "fern_composite",
}


# Below this predicted cut quality the flow visibly bled between elements.
# v3's cut head is not calibrated on real photos: it puts 48% of them below
# 0.6 (crisp rosettas included) and 5% below 0.4, so only a clearly low
# cut may lead the common mistakes (latte_coach.model.calibration).
BLED_CUT_QUALITY = 0.4
_BLED_MISTAKE = ("Flow bled between elements — the tiers/leaves merged; stop "
                 "the flow fully between drops.")
_MISTAKES = [
    "Flow bleeding between elements — every element needs its own clean "
    "stop and start.",
    "Spout too high during detail work — patterns wash out instead of "
    "printing.",
    "Foam stiffening mid-pour — finish the design within ~20 s of "
    "steaming.",
]


def _apply_hints(structure: dict, hints: Optional[dict]) -> bool:
    """Fold the physics-aware model's predictions into the measured
    structure. A RAW element count (an engine without the real-photo
    calibration) replaces the CV band count when the two disagree by more
    than one; a calibrated engine's count is used by the count policy
    instead (see ``reverse_engineer``), because v3's raw count reads low on
    real photos. Returns True when the cut quality says the flow bled."""
    if not hints:
        return False
    try:
        elements = float(hints.get("elements"))
    except (TypeError, ValueError):
        elements = None
    if elements is not None and elements >= 1.0 and "elements_calibrated" not in hints:
        n = int(round(elements))
        if abs(n - int(structure.get("n_elements", 0))) > 1:
            structure["n_elements_cv"] = structure.get("n_elements")
            structure["n_elements"] = n
    try:
        cut = float(hints.get("cut_quality"))
    except (TypeError, ValueError):
        return False
    if cut == cut:                                   # not NaN
        structure["cut_quality"] = round(cut, 3)
        return cut < BLED_CUT_QUALITY
    return False


# ─────────────────────── the custom-design tutorial ───────────────────────
def _recipe_other(coverage: float) -> dict:
    """A design outside the five canonical families: say so honestly
    instead of falling through to a Monk's Head recipe."""
    return {
        "design_name": "Custom design (as poured)",
        "difficulty": "Advanced",
        "summary": "A free-pour design outside the five classic families "
                   "(heart, tulip, rosetta, swan, monk's head) — its element "
                   "layout is read below, but the exact choreography isn't "
                   "one the pour grammar can guarantee.",
        "milestones": _steps(_INTEGRATE) + [
            "2. Pour the largest, wettest element first (it floats furthest), "
            "then the smaller ones behind it — the layout below shows where "
            "each sits.",
            "3. Cut the flow completely between elements; finish with any "
            "drawn lines or dots while the milk is still wet.",
            f"4. Aim for about {int(coverage * 100)}% of the surface in foam."],
        "key_variable": "Planning the layout before the first drop — "
                        "composite designs are placed, not improvised.",
        "primitives": [_INTEGRATE, "flood_drop", "push_drop", "draw_line", "dot"],
    }


def _recipe_failed(coverage: float) -> dict:
    return {
        "design_name": "Freeform pour (as poured)",
        "difficulty": "Beginner",
        "summary": "No clean structure detected — likely an interrupted or "
                   "drifting pour.",
        "milestones": _steps(_INTEGRATE, "flood_drop") + [
            "3. Practice holding one element steady before combining "
            "movements — a clean monk's head is the foundation."],
        "key_variable": "Commit to one primitive per pour until it's clean.",
        "primitives": [_INTEGRATE, "flood_drop"],
    }


# ─────────────────────── route reconstruction ─────────────────────────────
FAMILY_UNITS = {"Tulip": "tier", "Rosetta": "leaf row", "Swan": "wing leaf row",
                "Heart": "element", "Monk's Head": "element", "Other": "element"}
DECLINE_CONFIDENCE = 0.6        # a pattern call below this is not reconstructed ...
DECLINE_OTHER = 0.9             # ... nor one the inverse net calls "Other" this surely
_POLICY_PATH = None             # set lazily (benchmarks/count_policy.json)


def count_policy() -> dict:
    """Per family: which count source the real benchmark promoted and
    whether an exact count may be claimed (see
    latte_coach/model/benchmarks/count_policy.json)."""
    import json
    from pathlib import Path
    global _POLICY_PATH
    if _POLICY_PATH is None:
        _POLICY_PATH = {}
        path = Path(__file__).resolve().parent / "model" / "benchmarks" / "count_policy.json"
        try:
            _POLICY_PATH = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _POLICY_PATH = {}
    return _POLICY_PATH


def _learned_read(image_bgr: np.ndarray, engine):
    """The inverse network's reading of the learned segmenter's cup.
    ``engine`` is a (segmenter, inverse) pair or None (the process-wide
    ones). None when either is unavailable or no cup is found."""
    try:
        from latte_coach.model.inverse import input_from_segmenter, load_inverse
        from latte_coach.model.segmenter import load_segmenter
    except ImportError:
        return None
    seg, inv = engine if engine else (load_segmenter(), load_inverse())
    if seg is None or inv is None:
        return None
    r = input_from_segmenter(image_bgr, seg)
    return inv.predict_input(r[0]) if r else None


def reverse_engineer(image_bgr: np.ndarray, pattern: Optional[str] = None,
                     segmentation: Optional[Segmentation] = None,
                     hints: Optional[dict] = None, engine=None) -> Optional[dict]:
    """Photo → how it was (probably) poured.

    ``pattern`` is the neural net's pattern call (the recipe family follows
    it for the five canonical families; ``Other`` gets a custom-design
    tutorial, never a Monk's Head). ``segmentation`` is the grader's own
    ``Segmentation`` of the same photo (its structure measurements are
    reused). ``hints`` is the engine's result dict: the calibrated element
    count and cut quality from ``latte_coach.model.inference``.

    ``engine``: ``None`` loads the learned segmenter and the inverse-pour
    network once per process (pass a ``(Segmenter, InversePour)`` pair to
    reuse cached ones, or ``False`` for the CV-only behaviour). With them,
    the result also holds

    * ``family`` — {"name", "source", "probs"};
    * ``count`` — {"value", "range", "unit", "exact_ok", "source"}: an
      exact count only where that source beat the best constant on the
      real benchmark, a range otherwise;
    * ``declined`` — why no steps are written for this one (an unsure
      pattern call, or a layout of none of the five families), else None;
    * ``verdict`` — one honest sentence ("Tulip, ~5 tiers (4-6).").

    None when no cup/pattern is detectable (the CV structure is required).
    """
    import time
    from latte_coach.patterns import canonical_pattern
    t0 = time.perf_counter()
    pred = _learned_read(image_bgr, engine) if engine is not False else None
    structure = analyze_structure(image_bgr, segmentation)
    if structure is None and pred is None:
        return None
    if structure is None:
        # the CV grader lost the cup but the learned segmenter found it:
        # measure the structure on the learned masks instead
        from latte_coach.model.segmenter import load_segmenter
        seg = engine[0] if engine else load_segmenter()
        if seg is None or (segmentation is not None and getattr(segmentation, "retake", False)):
            return None
        lseg = seg.segment(image_bgr).to_segmentation(image_bgr)
        structure = analyze_structure(image_bgr, lseg) if lseg.ok else None
        if structure is None:
            return None
        structure["mask_source"] = "learned"
    canon = canonical_pattern(pattern or "") or None
    # ── the family: the NN names canonical designs best; the inverse net
    #    adds "Other" (and names the family when there is no NN call)
    if canon in _PATTERN_TO_KIND:
        family, fsource = canon, "pattern"
    elif canon == "Failed":
        family, fsource = "Failed", "pattern"
    elif canon == "Other":
        family, fsource = "Other", "pattern"
    elif pred is not None:
        family, fsource = pred.family, "inverse"
    else:
        family, fsource = None, "structure"
    if family in _PATTERN_TO_KIND:
        structure["kind"] = _PATTERN_TO_KIND[family]
    bled = _apply_hints(structure, hints)
    legacy_count = bool(hints) and "elements" in (hints or {}) and "elements_calibrated" not in (hints or {})
    # ── the count, by the benchmark's promotion policy
    count = None
    if family in FAMILY_UNITS and family not in ("Other",):
        count = _count_for(family, pred, hints)
    if family == "Other":
        recipe = _recipe_other(structure["coverage"])
    elif family == "Failed":
        recipe = _recipe_failed(structure["coverage"])
    elif count and not legacy_count and family in ("Tulip", "Rosetta"):
        # the recipe text uses the promoted count; ``structure`` keeps the
        # CV measurements (n_elements is the band-count heuristic)
        recipe = _recipe_for_structure({**structure, "n_elements": int(count["value"])})
    else:
        recipe = _recipe_for_structure(structure)
        if count and not legacy_count and family == "Tulip":
            recipe["design_name"] = (f"{int(count['value'])}-Tier Tulip (as poured)" if count["exact_ok"]
                                     else f"Tulip, about {count['range'][0]}-{count['range'][1]} tiers (as poured)")
        if count and not legacy_count and family == "Rosetta" and not count["exact_ok"]:
            recipe["summary"] = (f"A wiggled fern (about {count['range'][0]}-{count['range'][1]} "
                                 "leaf rows) with a stem pulled through.")
    recipe["structure"] = structure
    recipe["common_mistakes"] = ([_BLED_MISTAKE] if bled else []) + list(_MISTAKES)
    if family is not None:
        recipe["family"] = {"name": family, "source": fsource,
                            "probs": pred.family_probs if pred is not None else None}
    if (count is not None and pred is not None and family in ("Tulip", "Rosetta", "Swan")
            and count.get("source") == "inverse"):
        # "poured N, visible M": tiers pushed off the cup or merged by a bled
        # stop were still poured (the inverse net's intended-count head)
        count["poured_estimate"] = int(max(pred.count_intended, count["value"]))
    recipe["count"] = count
    # beyond the grammar? A hesitant pattern call, or the inverse net sure it
    # is none of the five families (free-pour animals, etched and layered
    # pieces): name the nearest family but invent no steps
    declined = None
    conf = None
    try:
        conf = float((hints or {}).get("pattern_confidence"))
    except (TypeError, ValueError):
        conf = None
    if family in _PATTERN_TO_KIND and fsource == "pattern":
        if conf is not None and conf < DECLINE_CONFIDENCE:
            declined = f"the pattern call is unsure ({conf:.0%})"
        elif pred is not None and pred.family_probs.get("Other", 0.0) >= DECLINE_OTHER:
            declined = "its layout matches none of the five classic families"
    recipe["declined"] = declined
    if declined:
        recipe["design_name"] = f"Custom design, closest to a {family.lower()} (as poured)"
    recipe["verdict"] = _verdict(family, count, declined)
    recipe["timing"] = {"seconds": round(time.perf_counter() - t0, 3)}
    return recipe


def _count_for(family: str, pred, hints: Optional[dict]) -> Optional[dict]:
    """The count to show for a family, from the source the real benchmark
    promoted (count_policy.json): the inverse network, the recalibrated v3
    head, or the benchmark's median (a constant) — with a range, and
    ``exact_ok`` only where the source beat the best constant on real MAE."""
    if family in ("Heart", "Monk's Head"):
        return {"value": 1, "range": [1, 1], "unit": "element", "exact_ok": True, "source": "family"}
    pol = count_policy().get(family, {})
    src = pol.get("source", "inverse" if pred is not None else "calibrated_v3")
    unit = FAMILY_UNITS.get(family, "element")
    if src == "inverse" and pred is not None:
        return {"value": int(pred.count), "range": list(pred.count_range), "unit": unit,
                "exact_ok": bool(pol.get("exact_ok", False)), "source": "inverse"}
    if src in ("calibrated_v3", "inverse") and hints and "elements_calibrated" in hints:
        rng_ = hints.get("count_range") or [1, 16]
        return {"value": int(round(float(hints["elements_calibrated"]))), "range": list(rng_),
                "unit": unit, "exact_ok": bool(pol.get("exact_ok", False)) and bool(hints.get("count_reliable")),
                "source": "calibrated_v3"}
    if "constant" in pol:
        c = int(pol["constant"])
        return {"value": c, "range": list(pol.get("range", [c, c])), "unit": unit,
                "exact_ok": False, "source": "constant"}
    if pred is not None:
        return {"value": int(pred.count), "range": list(pred.count_range), "unit": unit,
                "exact_ok": False, "source": "inverse"}
    return None


def _verdict(family: Optional[str], count: Optional[dict], declined: Optional[str] = None) -> str:
    if family is None:
        return "Couldn't name the design family."
    if family == "Other":
        return ("A custom design outside the five classic families — layered slow pours, "
                "multi-pitcher and etched pieces are beyond the pour grammar, so no step-by-step "
                "route is invented for it.")
    if family == "Failed":
        return "No clean structure to reconstruct — start from a steady monk's head."
    unit = (count or {}).get("unit", "element")
    if count and count["value"] > 1:
        n_txt = (f"{count['value']} {unit}s" if count["exact_ok"]
                 else f"~{count['value']} {unit}s ({count['range'][0]}-{count['range'][1]})")
        what = f"{family}, {n_txt}"
    else:
        what = family
    if declined:
        return (f"Closest to a {family.lower()}, but {declined} — it may be a free-pour, layered, "
                "multi-pitcher or etched piece beyond the pour grammar, so no step-by-step route "
                "is invented for it.")
    return f"{what}."


# ─────────────────────── name-grammar composer ────────────────────────────
# Keyword → (primitive sequence, description) building blocks. A design name
# like "winged tulip" composes wing + stack; "phoenix" is a known composite.
_GRAMMAR = {
    "heart":   (["flood_drop", "pull_through"], "a flooded circle notched by "
                "a pull-through"),
    "circle":  (["flood_drop"], "a flooded, held circle"),
    "monk":    (["flood_drop"], "a flooded, held circle"),
    "tulip":   (["flood_drop", "push_drop", "push_drop", "pull_through"],
                "stacked pushed drops with a pull-through cap"),
    "rosetta": (["wiggle", "pull_through"], "a wiggled fern with a stem"),
    "fern":    (["wiggle", "pull_through"], "a wiggled fern with a stem"),
    "leaf":    (["wiggle", "pull_through"], "a wiggled leaf"),
    "wing":    (["wiggle"], "a compact one-sided rosetta as the wing"),
    "swan":    (["wiggle", "draw_line", "dot"], "wing, drawn neck, heart head"),
    "bird":    (["wiggle", "draw_line", "dot"], "wing, drawn neck, small head"),
    "phoenix": (["wiggle", "wiggle", "draw_line", "dot"],
                "two flame-wings, a drawn neck and crest"),
    "dragon":  (["wiggle", "draw_line", "draw_line", "dot"],
                "a long wiggled body with drawn spines and head details"),
    "lion":    (["flood_drop", "wiggle", "draw_line", "dot"],
                "a monk's-head face inside a wiggled mane, features drawn on"),
    "bear":    (["flood_drop", "push_drop", "dot", "dot"],
                "a flooded face, pushed muzzle, and dotted ears/eyes"),
    "rabbit":  (["flood_drop", "draw_line", "push_drop", "dot"],
                "a flooded body, drawn ears, pushed head, dot tail"),
    "seahorse": (["wiggle", "draw_line", "dot", "pull_through"],
                 "a curled fern tail, drawn neck, dotted snout"),
    "stack":   (["flood_drop", "push_drop", "push_drop"], "stacked drops"),
}

_ANIMAL_WORDS = {"swan", "bird", "phoenix", "dragon", "lion", "bear",
                 "rabbit", "seahorse"}


def compose_walkthrough(design: str) -> Optional[dict]:
    """Compose a walkthrough for a design name from the primitive grammar.

    Matches known keywords in the name (``"winged tulip"`` → wing + tulip).
    Returns None for names with no recognizable pour vocabulary — honest
    refusal beats invented steps.
    """
    if not design or not design.strip():
        return None
    q = design.strip().lower()
    hits = [(kw, seq, desc) for kw, (seq, desc) in _GRAMMAR.items() if kw in q]
    if not hits:
        return None

    # longest keywords first: "seahorse" beats "sea"+"horse" fragments
    hits.sort(key=lambda h: -len(h[0]))
    primitives: List[str] = [_INTEGRATE]
    parts_desc: List[str] = []
    for kw, seq, desc in hits[:3]:
        for p in seq:
            if not primitives or primitives[-1] != p:
                primitives.append(p)
        parts_desc.append(desc)

    n_steps = len(primitives)
    difficulty = ("Beginner" if n_steps <= 3 else
                  "Intermediate" if n_steps == 4 else "Advanced")
    is_animal = any(kw in _ANIMAL_WORDS for kw, _, _ in hits)
    if is_animal:
        difficulty = "Advanced"

    return {
        "design_name": design.strip().title(),
        "difficulty": difficulty,
        "summary": "Composed from pour primitives: " + "; ".join(parts_desc)
                   + ".",
        "milestones": _steps(*primitives),
        "key_variable": "Complete flow stops between elements — composite "
                        "designs live or die on clean stop-starts.",
        "common_mistakes": [
            "Running elements together instead of stopping the flow fully.",
            "Starting the detail work after the milk has stiffened — draw "
            "lines and dots within ~20 s of steaming.",
            "Sizing the first element too large, leaving no room for the "
            "rest of the design.",
        ],
        "primitives": primitives,
    }
