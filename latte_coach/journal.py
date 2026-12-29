"""
journal.py — the barista's pour history and practice planning.

Pure module (no Streamlit): journal entries, CSV round-trip, summary stats,
and the weakness-based 7-day practice plan. Persistence lives in
``latte_coach.store`` — this module only shapes and summarises entries.
"""
from __future__ import annotations

import csv
import io
import time
from typing import Dict, List, Optional

from latte_coach.model.dataset import COLUMN_TO_RESULT_KEY, SCORE_COLUMNS

# journal/webhook column name -> engine result-dict key
RESULT_TO_COLUMN = COLUMN_TO_RESULT_KEY

FIELDS = ["timestamp", "barista", "design", "rating", "overall", *SCORE_COLUMNS]

_NUMERIC = ("timestamp", "rating", "overall", *SCORE_COLUMNS)


def entry_from_results(results: dict, design: str = "", barista: str = "",
                       rating: Optional[float] = None,
                       timestamp: Optional[float] = None) -> dict:
    """Build a journal entry from an engine result dict."""
    entry = {
        "timestamp": int(timestamp if timestamp is not None else time.time()),
        "barista": barista or "",
        "design": design or "",
        "rating": rating if rating is not None else "",
        "overall": results.get("overall", ""),
    }
    for col, result_key in RESULT_TO_COLUMN.items():
        entry[col] = results.get(result_key, "")
    return entry


def _coerce(row: dict) -> Optional[dict]:
    """Normalise one raw row (CSV/JSON) into a typed entry, or None."""
    entry = {f: row.get(f, "") for f in FIELDS}
    try:
        entry["timestamp"] = int(float(entry["timestamp"]))
    except (TypeError, ValueError):
        return None
    for f in _NUMERIC[1:]:
        try:
            entry[f] = float(entry[f])
        except (TypeError, ValueError):
            entry[f] = None
    if entry["overall"] is None:
        return None
    entry["barista"] = str(entry["barista"] or "")
    entry["design"] = str(entry["design"] or "")
    return entry


def entries_to_csv(entries: List[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore")
    writer.writeheader()
    for e in entries:
        writer.writerow({f: ("" if e.get(f) is None else e.get(f, ""))
                         for f in FIELDS})
    return buf.getvalue()


def entries_from_csv(text: str) -> List[dict]:
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        entry = _coerce(row)
        if entry is not None:
            out.append(entry)
    return sorted(out, key=lambda e: e["timestamp"])


def merge_entries(*groups: List[dict]) -> List[dict]:
    """Concatenate entry lists, dropping exact (timestamp, design, overall)
    duplicates (e.g. a pour that exists both locally and on the webhook)."""
    seen, out = set(), []
    for group in groups:
        for e in group:
            key = (e.get("timestamp"), e.get("design"), e.get("overall"))
            if key in seen:
                continue
            seen.add(key)
            out.append(e)
    return sorted(out, key=lambda e: e["timestamp"])


def _num(value) -> Optional[float]:
    """A usable score value, or None (rejects '', None, and bools)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def weakest_metrics(entries: List[dict], last: int = 10) -> List[tuple]:
    """[(column, mean score)] over the most recent entries, weakest first."""
    recent = sorted(entries, key=lambda e: e["timestamp"])[-last:]
    ranked = []
    for col in SCORE_COLUMNS:
        vals = [v for e in recent if (v := _num(e.get(col))) is not None]
        if vals:
            ranked.append((col, sum(vals) / len(vals)))
    ranked.sort(key=lambda kv: kv[1])
    return ranked


def summarize(entries: List[dict]) -> dict:
    """Headline stats for the Progress tab."""
    es = sorted(entries, key=lambda e: e["timestamp"])
    scored = [(e, v) for e in es if (v := _num(e.get("overall"))) is not None]
    if not scored:
        return {"count": 0}
    overalls = [v for _, v in scored]
    best_entry, best_val = max(scored, key=lambda ev: ev[1])
    last5 = overalls[-5:]
    prev5 = overalls[-10:-5]
    designs: Dict[str, int] = {}
    for e in es:
        d = e.get("design") or "Unlabelled"
        designs[d] = designs.get(d, 0) + 1
    return {
        "count": len(es),
        "best": best_val,
        "best_design": best_entry.get("design") or "—",
        "last5_avg": round(sum(last5) / len(last5), 1),
        "delta": (round(sum(last5) / len(last5) - sum(prev5) / len(prev5), 1)
                  if prev5 else None),
        "designs": designs,
        "weakest": weakest_metrics(es)[:3],
    }


# ---------------------------------------------------------------------------
# Practice plans — rule-based, one focused drill per metric
# ---------------------------------------------------------------------------
DRILLS = {
    "texture": {
        "name": "Silk milk reps",
        "drill": "Steam 4 pitchers back-to-back (water + a drop of dish soap "
                 "mimics milk foam cheaply). Stretch only the first 2-3 s, "
                 "then bury the tip and spin a whirlpool to 60-65 °C. Goal: "
                 "paint-gloss sheen and zero visible bubbles after the tap "
                 "and swirl, four times in a row.",
        "why": "Every pattern is drawn with the foam — bubbles and stiffness "
               "destroy contrast and definition downstream.",
    },
    "symmetry": {
        "name": "Metronome wiggle",
        "drill": "Metronome at ~180 bpm. Dry-run the wrist oscillation (no "
                 "milk): 1 cm side-to-side, one swing per beat, elbow "
                 "anchored. Then pour 3 rosettas keeping amplitude identical "
                 "left and right of the cup's axis.",
        "why": "Lopsided leaves and skewed hearts are almost always uneven "
               "wiggle amplitude, not placement.",
    },
    "centering": {
        "name": "Dead-centre drops",
        "drill": "Fill 4 cups with water + a spot of espresso. Drop-and-flood "
                 "a monk's head at dead centre each time, using the handle at "
                 "6 o'clock as your aiming reference. Score yourself: circle "
                 "centred within a finger-width of the cup centre?",
        "why": "Every design inherits its placement from the first drop.",
    },
    "definition": {
        "name": "Height ladder",
        "drill": "Pour 3 hearts, consciously working the two heights: "
                 "integration from ~5 cm up, detail phase with the spout "
                 "almost kissing the foam. Exaggerate the difference — the "
                 "goal is crisp, ink-like edges on the final circle.",
        "why": "Feathered, blurry lines come from pouring the pattern phase "
               "too high.",
    },
    "contrast": {
        "name": "The 20-second rule",
        "drill": "Run your full routine end-to-end 3 times with a timer: "
                 "milk must hit crema within 20 s of steaming, shot within "
                 "30 s of pulling. Note the white-on-brown pop difference "
                 "versus your usual pace.",
        "why": "Contrast dies while milk stiffens and crema thins — it's a "
               "timing problem more than a technique problem.",
    },
    "coverage": {
        "name": "Hold the tilt",
        "drill": "Pour 3 monk's heads, keeping the cup tilted noticeably "
                 "longer than feels safe and levelling only as foam nears "
                 "the rim. Target: the circle spanning 2/3 of the surface.",
        "why": "Small, timid patterns come from levelling the cup too early.",
    },
    "sheen": {
        "name": "Fresh-milk discipline",
        "drill": "Steam, tap, swirl, pour — within 20 s, 4 times. Keep the "
                 "pitcher moving between steps so the milk never separates. "
                 "Compare the gloss of pour #1 vs a deliberately delayed one.",
        "why": "Matte foam is usually old foam, not bad foam.",
    },
    "crema": {
        "name": "Dial-in before art",
        "drill": "Spend one session on espresso only: adjust grind until the "
                 "crema pours an even hazelnut with no pale patches or "
                 "tiger-stripe blotches, three shots in a row.",
        "why": "Thin or patchy crema can cost more points than any pouring "
               "mistake — it's the canvas.",
    },
}

_METRIC_LABEL = {
    "contrast": "Contrast", "definition": "Definition", "symmetry": "Symmetry",
    "centering": "Centering", "coverage": "Surface Coverage",
    "texture": "Texture", "sheen": "Sheen", "crema": "Crema Quality",
}

_DEFAULT_FOCUS = ["texture", "symmetry", "centering"]   # the fundamentals


def build_plan(entries: List[dict], days: int = 7) -> List[dict]:
    """A ``days``-long plan rotating the weakest metrics; the final day is a
    free-pour benchmark. Falls back to the fundamentals with no history."""
    ranked = [m for m, _ in weakest_metrics(entries)][:3] if entries else []
    focus = ranked or _DEFAULT_FOCUS
    scores = dict(weakest_metrics(entries)) if entries else {}

    plan = []
    for day in range(1, days):
        metric = focus[(day - 1) % len(focus)]
        drill = DRILLS[metric]
        current = scores.get(metric)
        plan.append({
            "day": day,
            "metric": metric,
            "label": _METRIC_LABEL[metric],
            "name": drill["name"],
            "drill": drill["drill"],
            "why": drill["why"],
            "current": round(current, 1) if current is not None else None,
        })
    plan.append({
        "day": days,
        "metric": "benchmark",
        "label": "Benchmark",
        "name": "Free-pour test",
        "drill": "Pour your main design 3 times, photograph each, and run "
                 "them through the Analyze tab. Log all three — the journal "
                 "chart tells you whether the week moved the needle.",
        "why": "What gets measured gets better.",
        "current": None,
    })
    return plan
