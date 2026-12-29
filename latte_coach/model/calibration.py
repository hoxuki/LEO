"""
calibration.py — make LatteNet v3's physics outputs honest on REAL photos.

The ``elements`` output was trained on simulated pours only, and on real
photos it reads low: on the hand-labelled real benchmark
(``benchmarks/real_pours.csv``) real tulips average 4.0 tiers by eye (5.1
with the ripples inside a tier) while v3 says 2.9, rosettas 10.3 leaf rows
against 3.3. So its number is never
shown raw on a real photo. Instead, per NN pattern class:

* a linear map fitted on the hand-labelled real pours is used when its
  LEAVE-ONE-OUT error beats the best constant (the median count) — the
  promotion gate; and
* otherwise the class falls back to that constant, and the UI must present
  the count as a RANGE ("a rosetta, about 8-13 leaf rows"), never as an
  exact "N-leaf" claim.

Either way the result carries the range the real counts actually spread
over (10th-90th percentile of the leave-one-out residuals around the
prediction) and ``reliable`` (did the map beat the constant?).

``fit`` rebuilds ``benchmarks/elements_calibration.json`` from the
benchmark and the cached v3 outputs; ``calibrate_elements`` applies it
(cheap: a dict lookup). Also here: ``BLED_CUT_QUALITY`` — the cut-quality
level below which "the flow bled between elements" may be claimed on a
real photo. v3's cut head puts 48% of real pours below 0.6 (crisp
rosettas included) and 5% below 0.4.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

CALIB_PATH = Path(__file__).resolve().parent / "benchmarks" / "elements_calibration.json"
BLED_CUT_QUALITY = 0.4
_FIXED_ONE = ("Heart", "Monk's Head")
_CACHE: Dict[str, dict] = {}


def load_calibration(path: Path = CALIB_PATH) -> dict:
    key = str(path)
    if key not in _CACHE:
        try:
            _CACHE[key] = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _CACHE[key] = {}
    return _CACHE[key]


def calibrate_elements(pattern: str, raw_elements: Optional[float],
                       path: Path = CALIB_PATH) -> Optional[dict]:
    """{"count": float, "range": [lo, hi], "reliable": bool, "unit": str,
    "method": "linear"|"constant"|"fixed"} for a real photo, or None when
    there is nothing to calibrate (no physics head, a Failed/Other call)."""
    from latte_coach.patterns import canonical_pattern
    pat = canonical_pattern(pattern or "") or pattern
    if pat in _FIXED_ONE:
        return {"count": 1.0, "range": [1, 1], "reliable": True, "unit": "element",
                "method": "fixed"}
    cal = load_calibration(path).get(pat)
    if not cal:
        return None
    unit = cal.get("unit", "element")
    if cal["method"] == "linear" and raw_elements is not None:
        c = float(cal["a"]) * float(raw_elements) + float(cal["b"])
    else:
        c = float(cal["constant"])
    c = float(np.clip(c, cal.get("lo", 1), cal.get("hi", 16)))
    lo = int(max(1, np.floor(c + cal["resid_lo"])))
    hi = int(max(lo, np.ceil(c + cal["resid_hi"])))
    # "reliable" (may a single number be shown?) also needs the count
    # policy's promotion: the tulip map beat the constant leave-one-out on
    # the 30 real tulips it was fitted on, but not out of sample
    return {"count": round(c, 1), "range": [lo, hi],
            "reliable": bool(cal["reliable"]) and _policy_exact_ok(pat),
            "unit": unit, "method": cal["method"]}


def _policy_exact_ok(pattern: str) -> bool:
    """The count policy's ``exact_ok`` for a family (True when the policy
    does not mention it)."""
    try:
        from latte_coach.reverse import count_policy
        pol = count_policy().get(pattern)
    except Exception:
        return True
    return True if not isinstance(pol, dict) else bool(pol.get("exact_ok", True))


_UNITS = {"Tulip": "tier", "Rosetta": "leaf row", "Swan": "wing leaf row"}


def fit(v3_outputs: Dict[str, dict], rows=None, path: Path = CALIB_PATH) -> dict:
    """Fit the per-class maps on the benchmark (``rows`` from
    ``benchmark.load_real``; ``v3_outputs[id]`` holds v3's ``pattern`` and
    raw ``elements``) and write them to ``path``. The class is the NN's
    pattern call (the only thing known at inference), the target the eye
    count (a tulip's ``layers``, the way the app counts); only benchmark
    rows whose eye family matches are used."""
    from latte_coach.model.benchmark import load_real
    rows = load_real() if rows is None else rows
    out = {}
    for pat, unit in _UNITS.items():
        sub = [r for r in rows if r.family == pat and r.id in v3_outputs
               and v3_outputs[r.id].get("pattern") == pat and v3_outputs[r.id].get("elements") is not None]
        if len(sub) < 6:
            continue
        y = np.array([r.layers or r.count for r in sub], float)
        x = np.array([v3_outputs[r.id]["elements"] for r in sub], float)
        lin, med = [], []
        for i in range(len(sub)):
            m = np.arange(len(sub)) != i
            a, b = np.polyfit(x[m], y[m], 1)
            lin.append(a * x[i] + b)
            med.append(np.median(y[m]))
        lin, med = np.array(lin), np.array(med)
        mae_lin = float(np.mean(np.abs(np.rint(lin) - y)))
        mae_med = float(np.mean(np.abs(np.rint(med) - y)))
        reliable = mae_lin < mae_med
        a, b = np.polyfit(x, y, 1)
        resid = y - (lin if reliable else med)
        out[pat] = {
            "unit": unit, "method": "linear" if reliable else "constant",
            "a": round(float(a), 4), "b": round(float(b), 4),
            "constant": float(np.median(y)), "reliable": bool(reliable),
            "resid_lo": round(float(np.percentile(resid, 10)), 2),
            "resid_hi": round(float(np.percentile(resid, 90)), 2),
            "lo": float(y.min()), "hi": float(y.max()), "n": len(sub),
            "r": round(float(np.corrcoef(x, y)[0, 1]), 3),
            "loo_mae_linear": round(mae_lin, 3), "loo_mae_constant": round(mae_med, 3),
        }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    _CACHE.pop(str(path), None)
    return out
