"""
gamify.py — the Journey engine: XP, levels, streaks, badges, and the
Path to the Lion.

Pure module (no Streamlit) and fully derived: everything is computed from
the journal entries (and logged Spout Trainer drills), so there is no extra
state to store, migrate, or lose — delete nothing, cheat nothing. Log
pours, drill routes, earn your mane.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

from latte_coach.model.dataset import SCORE_COLUMNS

# ── XP & levels ────────────────────────────────────────────────────────────
# XP per pour: showing up is most of it (base), quality tops it up.
_XP_BASE = 10


def entry_xp(entry: dict) -> int:
    overall = entry.get("overall") or 0
    return _XP_BASE + int(round(float(overall) / 10.0))


def drill_xp(drill: dict) -> int:
    """A Spout Trainer drill is worth about half a pour: 5 + fidelity/20."""
    fidelity = drill.get("fidelity") or 0
    return 5 + int(round(float(fidelity) / 20.0))


# (threshold XP, level name) — the cub grows into the Lion.
LEVELS = [
    (0,    "Curious Cub"),
    (50,   "Playful Cub"),
    (120,  "Steady Paws"),
    (220,  "Night Prowler"),
    (360,  "Swift Hunter"),
    (550,  "Golden Coat"),
    (800,  "Pride Guard"),
    (1120, "Roaring Champion"),
    (1520, "Mane of Gold"),
    (2000, "The Lion"),
]


def level_for(xp: int) -> dict:
    """Current level, plus progress toward the next one."""
    idx = 0
    for i, (threshold, _) in enumerate(LEVELS):
        if xp >= threshold:
            idx = i
    threshold, name = LEVELS[idx]
    if idx + 1 < len(LEVELS):
        nxt_threshold, nxt_name = LEVELS[idx + 1]
        span = nxt_threshold - threshold
        progress = (xp - threshold) / span if span else 1.0
    else:
        nxt_threshold, nxt_name, progress = None, None, 1.0
    return {"number": idx + 1, "name": name, "xp": xp,
            "next_name": nxt_name, "next_at": nxt_threshold,
            "progress": round(min(progress, 1.0), 3)}


# ── streaks ────────────────────────────────────────────────────────────────
def streaks(entries: List[dict], today: Optional[date] = None,
            drills: Optional[List[dict]] = None) -> dict:
    """Current and best consecutive-day practice streaks. A day counts with
    a logged pour or a logged drill (dry practice is practice). The current
    streak survives until a full calendar day is skipped."""
    days = sorted({datetime.fromtimestamp(e["timestamp"]).date()
                   for e in [*entries, *(drills or [])] if e.get("timestamp")})
    if not days:
        return {"current": 0, "best": 0}
    best = run = 1
    for prev, cur in zip(days, days[1:]):
        run = run + 1 if (cur - prev).days == 1 else 1
        best = max(best, run)
    today = today or date.today()
    if days[-1] not in (today, today - timedelta(days=1)):
        current = 0
    else:
        current = 1
        for prev, cur in zip(reversed(days[:-1]), reversed(days[1:])):
            if (cur - prev).days == 1:
                current += 1
            else:
                break
    return {"current": current, "best": best}


# ── badges ─────────────────────────────────────────────────────────────────
def _n(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _design_done(entries, design, min_score):
    return any((e.get("design") == design and (_n(e.get("overall")) or 0) >= min_score)
               for e in entries)


BADGES = [
    {"id": "first_pour", "emoji": "🍼", "name": "First Pour",
     "hint": "Log your first pour.",
     "check": lambda es, st_, ds: len(es) >= 1},
    {"id": "ten_pours", "emoji": "🔟", "name": "Regular",
     "hint": "Log 10 pours.",
     "check": lambda es, st_, ds: len(es) >= 10},
    {"id": "fifty_pours", "emoji": "💯", "name": "Devoted",
     "hint": "Log 50 pours.",
     "check": lambda es, st_, ds: len(es) >= 50},
    {"id": "three_streak", "emoji": "🔥", "name": "Warming Up",
     "hint": "Practice 3 days in a row.",
     "check": lambda es, st_, ds: st_["best"] >= 3},
    {"id": "week_streak", "emoji": "🗓️", "name": "Full Week",
     "hint": "Practice 7 days in a row.",
     "check": lambda es, st_, ds: st_["best"] >= 7},
    {"id": "gold_cup", "emoji": "🏆", "name": "Gold Cup",
     "hint": "Score 85+ on any pour.",
     "check": lambda es, st_, ds: any((_n(e.get("overall")) or 0) >= 85 for e in es)},
    {"id": "straight_a", "emoji": "🎯", "name": "No Weak Link",
     "hint": "Every metric 70+ in a single pour.",
     "check": lambda es, st_, ds: any(
         all((_n(e.get(c)) or 0) >= 70 for c in SCORE_COLUMNS) for e in es)},
    {"id": "collector", "emoji": "🎨", "name": "Collector",
     "hint": "Log 4 different designs.",
     "check": lambda es, st_, ds: len({e.get("design") for e in es
                                   if e.get("design")}) >= 4},
    {"id": "monk", "emoji": "⭕", "name": "Monk's Blessing",
     "hint": "Monk's Head at 60+.",
     "check": lambda es, st_, ds: _design_done(es, "Monk's Head", 60)},
    {"id": "heart", "emoji": "❤️", "name": "Heartfelt",
     "hint": "Heart at 65+.",
     "check": lambda es, st_, ds: _design_done(es, "Heart", 65)},
    {"id": "tulip", "emoji": "🌷", "name": "Tulip Farmer",
     "hint": "Tulip at 65+.",
     "check": lambda es, st_, ds: _design_done(es, "Tulip", 65)},
    {"id": "rosetta", "emoji": "🌿", "name": "Fern Bender",
     "hint": "Rosetta at 70+.",
     "check": lambda es, st_, ds: _design_done(es, "Rosetta", 70)},
    {"id": "swan", "emoji": "🦢", "name": "Swan Song",
     "hint": "Swan at 70+.",
     "check": lambda es, st_, ds: _design_done(es, "Swan", 70)},
    {"id": "improver", "emoji": "📈", "name": "On the Rise",
     "hint": "Recent 5-pour average beats the previous 5 by 5+ points.",
     "check": lambda es, st_, ds: _improved(es, 5.0)},
    # Spout Trainer — earned by drilling routes, no milk required.
    {"id": "shadow_pourer", "emoji": "🫗", "name": "Shadow Pourer",
     "hint": "Complete 10 spout drills.",
     "check": lambda es, st_, ds: sum(1 for d in ds if d.get("finished", True)) >= 10},
    {"id": "choreographer", "emoji": "🧭", "name": "Choreographer",
     "hint": "Drill 5 different designs.",
     "check": lambda es, st_, ds: len({d.get("design") for d in ds
                                       if d.get("design")}) >= 5},
    {"id": "in_rhythm", "emoji": "🎼", "name": "In Rhythm",
     "hint": "A spout drill at 85+ fidelity.",
     "check": lambda es, st_, ds: any((_n(d.get("fidelity")) or 0) >= 85
                                      for d in ds)},
]


def _improved(entries, by):
    overalls = [v for e in sorted(entries, key=lambda e: e["timestamp"])
                if (v := _n(e.get("overall"))) is not None]
    if len(overalls) < 10:
        return False
    last5 = sum(overalls[-5:]) / 5.0
    prev5 = sum(overalls[-10:-5]) / 5.0
    return last5 - prev5 >= by


# ── the Path to the Lion ───────────────────────────────────────────────────
# Ordered quest ladder: master each design to unlock the next. The final
# step is the showpiece the whole app is named after.
PATH = [
    {"design": "Monk's Head", "target": 60, "emoji": "⭕",
     "title": "The Foundation",
     "brief": "Pour a clean Monk's Head scoring 60+."},
    {"design": "Heart", "target": 65, "emoji": "❤️",
     "title": "First Blood",
     "brief": "Pour a Heart scoring 65+."},
    {"design": "Tulip", "target": 65, "emoji": "🌷",
     "title": "Stop and Go",
     "brief": "Pour a Tulip scoring 65+ — clean flow stops between tiers."},
    {"design": "Rosetta", "target": 70, "emoji": "🌿",
     "title": "The Wiggle",
     "brief": "Pour a Rosetta scoring 70+."},
    {"design": "Swan", "target": 70, "emoji": "🦢",
     "title": "Line Work",
     "brief": "Pour a Swan scoring 70+ — wing, neck, head."},
    {"design": None, "target": 80, "emoji": "✨",
     "title": "Showpiece",
     "brief": "Pour any design scoring 80+."},
    {"design": None, "target": 85, "emoji": "🦁",
     "title": "The Lion",
     "brief": "An 85+ showpiece pour. Study the Lion guide in the library. "
              "Earn your mane."},
]


def path_status(entries: List[dict]) -> List[dict]:
    """PATH with ``done``/``active`` flags. Steps can be completed in any
    order (a great Rosetta counts even before the Heart step), but exactly
    one step — the first incomplete one — is ``active`` at a time."""
    out = []
    have_active = False
    for step in PATH:
        if step["design"] is not None:
            done = _design_done(entries, step["design"], step["target"])
        else:
            done = any((_n(e.get("overall")) or 0) >= step["target"]
                       for e in entries)
        active = not done and not have_active
        have_active = have_active or active
        out.append({**step, "done": done, "active": active})
    return out


# ── the one-call summary ───────────────────────────────────────────────────
def summary(entries: List[dict], today: Optional[date] = None,
            drills: Optional[List[dict]] = None) -> dict:
    """Everything the Journey tab renders, in one deterministic dict."""
    es = sorted(entries, key=lambda e: e.get("timestamp") or 0)
    ds = sorted(drills or [], key=lambda d: d.get("timestamp") or 0)
    xp = sum(entry_xp(e) for e in es) + sum(drill_xp(d) for d in ds)
    st_ = streaks(es, today, ds)
    earned = [b for b in BADGES if b["check"](es, st_, ds)]
    return {
        "pours": len(es),
        "drills": len(ds),
        "xp": xp,
        "level": level_for(xp),
        "streaks": st_,
        "badges": [{k: b[k] for k in ("id", "emoji", "name", "hint")}
                   for b in earned],
        "badges_total": len(BADGES),
        "path": path_status(es),
    }
