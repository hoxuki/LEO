"""
guides — the pro corpus: published step-by-step latte-art guides distilled
into the app's pour primitives, with their sources.

``corpus.json`` holds one record per design, built by reading two or more
reputable published guides (roaster training blogs, Barista Hustle, WLAC
material, competition baristas' tutorials) and paraphrasing their consensus
into ordered primitives with cup coordinates, timings and the pros'
reasoning. It is the source of truth for the Spout Trainer's library routes
and the Pour Library's guides, and the training set for RouteNet
(``latte_coach.model.routes``), the sequence model that composes routes for
designs the corpus doesn't cover.

Record shape (a subset of the research schema):
    {design, aliases, difficulty, sources:[{url, site, author, kind,
     reliability}], summary,
     steps:[{order, action, path:[[x,y],...], amplitude, oscillations,
             seconds, height, flow, cue, why}],
     key_variable, common_mistakes, variations, pro_reasoning, confidence}
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CORPUS_PATH = Path(__file__).with_name("corpus.json")
PRINCIPLES_PATH = Path(__file__).with_name("principles.json")
ACTIONS = ("integrate", "flood_drop", "push_drop", "wiggle", "draw_line",
           "pull_through", "dot", "stop", "lift")
_RMAX = 0.9
# Where and how long, for the designs whose corpus numbers don't pour right on the simulator people practise on (foam.js): set there
# next to photos of real cups, {step: (path, seconds)}. For a wiggle the path is the line it drifts along, and a third value says how
# far to swing on the simulator (Step.wide). The steps, their order, the number of swings, the cues and the reasons stay the pros'.
TUNED = {
    "Heart": {2: ([(0, 0.08)], 4.5), 4: ([(0, 0.48), (0, -0.68)], 1.3)},
    "Tulip": {1: ([(0, 0), (0, -0.34)], 2.4), 4: ([(0, 0.42), (0, 0.06)], 1.6), 7: ([(0, 0.5), (0, 0.3)], 1.1),
              10: ([(0, 0.73), (0, 0.7)], 1.4), 11: ([(0, 0.78), (0, -0.75)], 1.3)},
    "Rosetta": {1: ([(0, -0.34)], 0.5), 2: ([(0, -0.34), (0, -0.44)], 1.8, (0.34, 0.28)), 3: ([(0, -0.44), (0, 0.26)], 2.4, (0.28, 0.17)),
                4: ([(0, 0.26), (0, 0.55)], 1.2, (0.17, 0.06)), 5: ([(0, 0.68)], 0.6), 7: ([(0, 0.72), (0, -0.8)], 1.3)},
    "Slosetta": {1: ([(0, 0.05)], 0.4), 2: ([(0, 0.05), (0, -0.2)], 0.5), 3: ([(0, -0.2), (0, -0.22)], 1.4, (0.26, 0.23)),
                 4: ([(0, -0.22), (0, 0.36)], 2.8, (0.23, 0.17)), 5: ([(0, 0.36), (0, 0.53)], 0.6, (0.17, 0.05)), 6: ([(0, 0.65)], 0.6),
                 8: ([(0, 0.68), (0, -0.75)], 1.0)},
    "Swan": {1: ([(-0.06, -0.3)], 0.9), 2: ([(-0.065, -0.3), (-0.455, 0.447)], 3.8, (0.2, 0.06)),
             4: ([(-0.34, 0.47), (-0.24, 0.28), (-0.14, 0.09), (-0.05, -0.09), (0.07, -0.27), (0.26, -0.36)], 1.2),
             5: ([(0.26, -0.36), (0.35, -0.32), (0.43, -0.26), (0.49, -0.19), (0.52, -0.09), (0.51, 0.01), (0.45, 0.08), (0.38, 0.16),
                  (0.34, 0.25), (0.32, 0.34), (0.37, 0.43), (0.44, 0.5)], 1.7),
             6: ([(0.47, 0.52)], 0.3), 8: ([(0.44, 0.52), (0.67, 0.42)], 0.4)},
    "Heart in a Heart": {1: ([(0, 0.02), (0, -0.19)], 2.8), 3: ([(0, 0.53), (0, 0.27)], 2.5), 5: ([(0, 0.52), (0, -0.75)], 1.2)},
    "Winged Tulip": {2: ([(0, 0.06), (0, -0.18)], 2.9, (0.22, 0.28)), 4: ([(0, 0.45), (0, 0.15)], 1.2), 6: ([(0, 0.47), (0, 0.34)], 0.85),
                     8: ([(0, 0.68)], 0.85), 9: ([(0, 0.73), (0, -0.8)], 1.1)},
}
MIN_CONFIDENCE = 0.5        # below this a corpus record is kept for training only


# Parsed corpora keyed by (path, mtime, size): the JSON is read once per
# edit of the file, not once per route lookup. The returned list is shared —
# treat it as read-only.
_CORPUS_CACHE: Dict[tuple, List[dict]] = {}
_INDEX_CACHE: Dict[int, Tuple[list, Dict[str, dict]]] = {}   # id -> (the list itself, index)


def load_corpus(path: Path = CORPUS_PATH) -> List[dict]:
    """All corpus records (empty if the corpus hasn't been built yet)."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return []
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _CORPUS_CACHE.get(key)
    if cached is None:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data.get("guides", data) if isinstance(data, dict) else data
        cached = [r for r in records if isinstance(r, dict) and r.get("steps")]
        _CORPUS_CACHE.clear()          # one live corpus per path is plenty
        _CORPUS_CACHE[key] = cached
    return cached


_PRINCIPLES_CACHE: Dict[tuple, List[dict]] = {}


def load_principles(path: Path = PRINCIPLES_PATH) -> List[dict]:
    """The distilled pro principles (parsed once per edit of the file)."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return []
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _PRINCIPLES_CACHE.get(key)
    if cached is None:
        data = json.loads(path.read_text(encoding="utf-8"))
        cached = data.get("principles", data) if isinstance(data, dict) else data
        _PRINCIPLES_CACHE.clear()
        _PRINCIPLES_CACHE[key] = cached
    return cached


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (name or "").lower().replace("'", "")).strip()


def guide_for(design: str, corpus: Optional[List[dict]] = None) -> Optional[dict]:
    """The corpus record whose design name or alias equals ``design``
    (exact, case-insensitive). "Double Rosetta" must never resolve to the
    Rosetta record — composite names are routed by ``spout.choreograph``."""
    key = _norm(design)
    if not key:
        return None
    records = corpus if corpus is not None else load_corpus()
    return _name_index(records).get(key)


def _name_index(records: List[dict]) -> Dict[str, dict]:
    """normalised design name / alias -> record, built once per corpus list
    (the first name to claim a key keeps it, as the linear scan did)."""
    hit = _INDEX_CACHE.get(id(records))
    if hit is None or hit[0] is not records or len(hit[1]) != len(records):
        idx: Dict[str, dict] = {}
        for rec in records:
            for n in [rec.get("design", "")] + list(rec.get("aliases") or []):
                idx.setdefault(_norm(n), rec)
        if len(_INDEX_CACHE) > 8:
            _INDEX_CACHE.clear()
        # keep a reference to the list so its id cannot be recycled, plus a
        # snapshot of its records to notice in-place edits
        hit = (records, list(records), idx)
        _INDEX_CACHE[id(records)] = hit
    return hit[2]


# ── corpus record -> trainer steps ─────────────────────────────────────────
def _clamp(p) -> tuple:
    x, y = float(p[0]), float(p[1])
    d = math.hypot(x, y)
    if d > _RMAX:
        x, y = x * _RMAX / d, y * _RMAX / d
    return (round(x, 4), round(y, 4))


def guide_steps(rec: dict, tuned: bool = True):
    """Convert a corpus record's steps into ``latte_coach.spout.Step`` objects
    (``tuned=False``: the pros' own numbers, without ``TUNED``).
    Wiggles are expanded into zigzags from the guide's amplitude and
    oscillation count; stops/lifts are anchored where the previous step ended."""
    from latte_coach.spout import Step, _SPEC, _zig, _finalize, _loops

    steps = []
    for s in sorted(rec.get("steps", []), key=lambda s: s.get("order", 0)):
        action = s.get("action")
        if action not in ACTIONS:
            continue
        name, height, flow, default_tip = _SPEC[action]
        pts = [_clamp(p) for p in (s.get("path") or []) if len(p) == 2]
        seconds = float(s.get("seconds") or 1.0)
        seconds = min(max(seconds, 0.3), 12.0)
        amp = float(s.get("amplitude") or 0.0)
        if action == "integrate":
            centre = pts[0] if pts else (0.0, 0.0)
            path = _loops(centre, 0.22, 2)
        elif action == "wiggle":
            if len(pts) >= 2:
                p0, p1 = pts[0], pts[-1]
            elif pts:
                p0, p1 = pts[0], pts[0]
            else:
                p0, p1 = (0.0, -0.35), (0.0, 0.45)
            amp = amp if amp > 0 else 0.12
            n = int(s.get("oscillations") or 0) or max(3, int(round(seconds * 2.4)))
            path = _zig(p0, p1, amp, n)
        elif action in ("stop", "lift"):
            path = []
        elif action in ("flood_drop", "dot"):
            path = [pts[0]] if pts else [(0.0, 0.0)]
        elif action == "push_drop":
            if len(pts) >= 2:
                path = pts[:2]
            else:
                x, y = pts[0] if pts else (0.0, 0.2)
                path = [(x, round(y + 0.06, 4)), (x, round(y - 0.06, 4))]
        else:                                   # draw_line, pull_through
            path = pts if len(pts) >= 2 else [(0.0, 0.55), (0.0, -0.55)]
        tip = (s.get("cue") or default_tip).strip()
        steps.append(Step(name=name, primitive=action, path=path, seconds=seconds,
                          height=s.get("height") or height, flow=s.get("flow") or flow,
                          wiggle=(action == "wiggle"), tip=tip, amp=amp))
    for k, (path, seconds, *wide) in (TUNED.get(rec.get("design"), {}) if tuned else {}).items():
        s = steps[k]
        if wide:                                # from the left every time, so that one wiggle runs on into the next
            path, s.wide = _zig(*path, s.amp if path[1][1] > path[0][1] else -s.amp, s.oscillations), wide[0]
        s.path, s.seconds = list(path), seconds
    return _finalize(steps)


def guide_tutorial(rec: dict) -> dict:
    """A Pour-Library entry (tutorial-shaped dict) built from a corpus
    record: numbered milestones from the pros' cues and reasoning, plus the
    sources it was distilled from."""
    milestones, k = [], 0
    for s in sorted(rec.get("steps", []), key=lambda s: s.get("order", 0)):
        if s.get("action") in ("stop", "lift"):
            continue
        k += 1
        cue = (s.get("cue") or s.get("action", "")).strip().rstrip(".")
        why = (s.get("why") or "").strip()
        milestones.append(f"{k}. {cue[:1].upper() + cue[1:]}" + (f" — {why}" if why else "") + ".")
    return {
        "design_name": rec.get("design", ""),
        "difficulty": rec.get("difficulty", "Advanced"),
        "summary": rec.get("summary", ""),
        "milestones": milestones,
        "key_variable": rec.get("key_variable", ""),
        "common_mistakes": list(rec.get("common_mistakes") or []),
        "variations": list(rec.get("variations") or []),
        "pro_reasoning": list(rec.get("pro_reasoning") or []),
        "sources": [{"site": s.get("site", ""), "url": s.get("url", ""),
                     "author": s.get("author", "")} for s in rec.get("sources") or []],
        "confidence": float(rec.get("confidence") or 0.0),
    }


def corpus_designs(corpus: Optional[List[dict]] = None) -> List[str]:
    return [r["design"] for r in (corpus if corpus is not None else load_corpus())]


def words_of(name: str) -> List[str]:
    """Design-name tokens the route model conditions on."""
    stop = {"the", "a", "an", "of", "in", "and", "latte", "art", "pour", "design"}
    return [w for w in _norm(name).split() if w and w not in stop]


def merge_into_library(tutorials: Dict[str, dict], aliases: Dict[str, str],
                       corpus: Optional[List[dict]] = None) -> List[str]:
    """Overlay the corpus on the Pour Library: for designs the library
    already has, replace the guide text with the distilled pro version
    (keeping the library's display name); add designs the library lacks.
    Registers the corpus aliases. Returns the keys touched."""
    touched = []
    for rec in corpus if corpus is not None else load_corpus():
        if float(rec.get("confidence") or 0) < MIN_CONFIDENCE:
            continue
        # Only an EXACT name/alias match overlays an existing entry —
        # "Heart in a Heart" must not replace "Heart"; it becomes its own design.
        name = _norm(rec.get("design", ""))
        key = aliases.get(name) or next(
            (k for k in tutorials if _norm(k) == name), None)
        entry = guide_tutorial(rec)
        if key and key in tutorials:
            existing = tutorials[key]
            entry["design_name"] = existing.get("design_name", entry["design_name"])
            entry["difficulty"] = existing.get("difficulty", entry["difficulty"])
            # the library's one-line description stays as the guide's tagline
            entry["tagline"] = existing.get("tagline") or existing.get("summary", "")
            tutorials[key].update(entry)
        else:
            key = key or (rec.get("design") or "").strip().title()
            if not key:
                continue
            tutorials[key] = entry
            aliases.setdefault(_norm(key), key)
        for a in rec.get("aliases") or []:
            a = _norm(a)
            if a and len(a) >= 4 and a not in aliases:     # short aliases match inside words
                aliases[a] = key
        touched.append(key)
    return touched
