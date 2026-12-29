"""
recon.py — the app's photo analysis in Python, up to the re-pour: the reference ``web/analyze/pipeline.js`` is tested against.

* ``latte_gate`` — "does this look like a latte from above?" (the learned segmenter must find a cup, and milk foam on it)
  before anything is graded;
* ``analyse`` — gate, grade, feedback, and what the design is (``reverse_engineer``) as plain data.

The re-pour next to the photo exists only in the app (``web/analyze/redraw.js``).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

# The gate: on 104 real pours the learned segmenter found the cup every
# time, with foam on at least 8% of the liquid; on a page of text, a
# screenshot of the app and a noise JPEG it found no cup at all, and on a
# plain black coffee no foam (0%).
MIN_FOAM = 0.03
NOT_A_LATTE = ("This doesn't look like a latte from above — LEO couldn't find a cup of coffee "
               "in it. Retake it straight down over the cup, with the whole cup in the frame.")
NO_FOAM = "LEO can see the coffee but no milk foam on it. Retake it after the pour."


def latte_gate(image_bgr: np.ndarray, segmenter) -> Optional[str]:
    """None when the photo plausibly shows a latte from above, else the
    retake message. ``segmenter`` is the learned ``Segmenter`` (None: no
    gate — the CV grader's own cup and blur gates still apply). The
    segmenter memoises its forward pass, so the reverse-engineer's own
    reading of the same photo costs nothing extra."""
    if segmenter is None or image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        return None
    from latte_coach.coach import LatteArtCoach
    if min(image_bgr.shape[:2]) < LatteArtCoach._MIN_SIDE:
        return None                      # the grader says what is wrong: too small
    try:
        r = segmenter.segment(image_bgr)
    except Exception:                               # never block a grade on the gate
        return None
    if not r.ok:
        return NOT_A_LATTE
    if r.coverage < MIN_FOAM:
        return NO_FOAM
    return None


def analyse(image_bgr: np.ndarray, engine, rev_engine=None, gate: bool = True) -> dict:
    """The Analyze pipeline for one photo, as plain data: {"results": the
    grade (or {"error": ...}), "feedback", "recipe" (``reverse_engineer``)}.
    ``engine`` is the photo grader, ``rev_engine`` the (segmenter, inverse
    net) pair or a falsy value for the CV-only read; ``gate`` runs
    ``latte_gate`` first (the sample cups skip it)."""
    from latte_coach import reverse_engineer, rule_based_feedback
    out = {"results": None, "feedback": {}, "recipe": None}
    if gate and rev_engine:
        msg = latte_gate(image_bgr, rev_engine[0])
        if msg:
            out["results"] = {"error": msg, "not_latte": True}
            return out
    seg = engine.segment(image_bgr) if hasattr(engine, "segment") else None
    results = (engine.analyze_photo_direct(image_bgr, seg) if seg is not None
               else engine.analyze_photo_direct(image_bgr))
    out["results"] = results
    if "error" in results:
        return out
    feedback = rule_based_feedback(results)
    if "pattern_identified" in results:          # the learned engine names the pattern
        feedback["pattern_identified"] = results["pattern_identified"]
    out["feedback"] = feedback
    out["recipe"] = reverse_engineer(
        image_bgr, pattern=feedback.get("pattern_identified", "Unknown"), segmentation=seg,
        hints=results, engine=rev_engine if rev_engine else False)
    return out
