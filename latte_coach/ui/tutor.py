"""
tutor.py — the Pour Tutor: the Library's design gallery and its
step-by-step guide, drawn as flat illustrated cups.

Every picture is LEO's practice simulator pouring the design's route
(``pours``): the milk after each step is traced into two-tone vector shapes
(thick foam white, thin foam beige) inside a drawn cup, and the step's
spout path is laid over it as a sketched arrow. ``scripts/build_web.py``
writes these pages out for the web app (``pour_tutor/tutor.js`` shows them).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

R = 400                     # SVG units per cup radius
# A design points away from the barista, so the finished cup is shown turned round, as the guest gets it; these are the right way up
# for the one who pours.
AS_POURED = {"Cat", "Tomato", "Snail", "Bear", "Giraffe", "Lion", "Owl"}
_VIEW = "-580 -580 1160 1160"

# what each primitive is called in the tutor, and how it is done
TITLES = {
    "integrate": "Fill the base", "flood_drop": "Drop & flood", "push_drop": "Push a drop",
    "wiggle": "Wiggle", "draw_line": "Draw a line", "pull_through": "Pull through",
    "dot": "Dot",
}
HOW = {
    "integrate": "Pour from about 5 cm up in a thin, steady stream, circling gently, "
                 "until the cup is about half full.",
    "flood_drop": "Bring the spout right down to the surface and open the flow. "
                  "Hold still and let the white circle bloom.",
    "flood_drop_on": "Bring the spout right down to the surface and open the flow. Let the white "
                     "circle bloom while you ease forward along the arrow.",
    "push_drop": "Drop again just behind the last shape and give a short push forward.",
    "wiggle": "Rock the pitcher from the wrist, about 1 cm side to side, while you "
              "drift along the arrow.",
    "draw_line": "Lift 2–3 cm, thin the stream to a thread and draw along the arrow.",
    "draw_line_low": "Keep the spout low on the crema and run a thin, steady thread "
                     "along the arrow.",
    "pull_through": "Lift, thin the stream and draw one straight line through the shape.",
    "dot": "One short pulse of milk on the spot, then lift.",
}
HEIGHT = {"HIGH": "High · ~5 cm", "LOW": "Low · spout on the crema", "LIFT": "Lift"}
FLOW = {"THIN": "Thin stream", "OPEN": "Open flow", "PUSH": "Push", "PULSE": "Pulse",
        "STOP": "Stop"}
THEN = {"stop": "Then stop the flow completely.", "lift": "Then lift to cut cleanly."}


# ── text, tidied for showing ────────────────────────────────────────────────
# The corpus builder clipped cues at 90 characters and reasons at 220, some
# mid-word ('…small circles, to'); shown text ends on a whole word instead.
CUE_CLIP, WHY_CLIP = 90, 220


def tidy_cue(text: str, limit: int = CUE_CLIP) -> str:
    """Text the corpus builder cut at exactly ``limit`` characters (the
    signature of its clip) ends on a whole word and an ellipsis instead of
    mid-word; any other text is returned unchanged."""
    s = (text or "").strip()
    if limit - 1 <= len(s) <= limit and s[-1] not in ".!?)…\"'":
        head = s.rsplit(" ", 1)[0] if " " in s else s
        s = head.rstrip(",;:—-– ") + "…"
    return s


def tidy_milestone(m: str) -> str:
    """'3. <cue> — <why>.' with each part tidied (see ``tidy_cue``)."""
    import re
    hit = re.match(r"^(\d+\.\s+)(.*?)(?:\s—\s(.*?))?\.?$", m.strip(), flags=re.S)
    if not hit:
        return m
    num, cue, why = hit.group(1), hit.group(2), hit.group(3)
    cue = tidy_cue(cue, CUE_CLIP)
    out = num + cue
    if why:
        out += " — " + tidy_cue(why, WHY_CLIP)
    return out if out.endswith(("…", ".", "!", "?")) else out + "."


def intro_split(text: str, n: int = 2, max_chars: int = 320) -> tuple:
    """(the opening, the rest): a guide opens on at most ``n`` sentences and
    about ``max_chars`` characters (always at least one sentence); the pros'
    longer reasoning waits behind an expander."""
    import re
    parts = [p for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9'\"(])", (text or "").strip()) if p]
    k = 1 if parts else 0
    while k < min(n, len(parts)) and len(" ".join(parts[:k + 1])) <= max_chars:
        k += 1
    return " ".join(parts[:k]), " ".join(parts[k:])


# ── the foam, traced ────────────────────────────────────────────────────────
def _smooth(c: np.ndarray, w: int = 5) -> np.ndarray:
    """Circular moving average of a closed contour: no pixel staircase."""
    if len(c) < 2 * w:
        return c
    k = np.ones(w, np.float32) / w
    pad = np.concatenate([c[-(w // 2):], c, c[:w // 2]])
    return np.stack([np.convolve(pad[:, i], k, "valid") for i in (0, 1)], 1)


def _path_d(mask: np.ndarray, to_svg: float, offset: float, eps: float) -> str:
    """One SVG path (evenodd: holes included) tracing ``mask``, in
    integer SVG units with relative moves."""
    import cv2
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    parts = []
    for c in cs:
        if len(c) < 6:
            continue
        c = _smooth(c.reshape(-1, 2).astype(np.float32))
        c = cv2.approxPolyDP(c.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
        if len(c) < 3:
            continue
        pts = np.round((c + 0.5) * to_svg - offset).astype(int)
        d = np.diff(pts, axis=0)
        d = d[(d != 0).any(axis=1)]
        parts.append(f"M{pts[0][0]} {pts[0][1]}l" + " ".join(f"{x} {y}" for x, y in d) + "z")
    return "".join(parts)


def foam_paths(foam: np.ndarray, extent: float, *, upsample: int = 2,
               eps: float = 0.6) -> tuple:
    """(thin, thick) SVG path data for a simulator foam field covering
    ``[-extent, extent]`` cup radii: the same transfer the photo render
    uses, cut at two levels."""
    import cv2
    f = foam if upsample == 1 else cv2.resize(foam, None, fx=upsample, fy=upsample,
                                              interpolation=cv2.INTER_CUBIC)
    n = f.shape[0]
    t = np.clip((f - 0.40) / 0.38, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    ax = (np.arange(n, dtype=np.float32) + 0.5) / n * 2 * extent - extent
    inside = (ax[None, :] ** 2 + ax[:, None] ** 2) <= 0.985 ** 2
    to_svg = 2 * extent / n * R
    off = extent * R
    return (_path_d((t > 0.10) & inside, to_svg, off, eps),
            _path_d((t > 0.50) & inside, to_svg, off, eps))


def _pt(p) -> str:
    return f"{round(p[0] * R)} {round(p[1] * R)}"


def guide_svg(step) -> str:
    """The spout's path for one step, sketched: where it lands, which way
    it moves (a ring for a held drop, a dashed thread for a lifted line, the
    drift arrow over a faint zigzag for a wiggle)."""
    prim, path = step.primitive, [tuple(p) for p in step.path]
    if not path or prim in ("stop", "lift"):
        return ""
    out = []
    if prim == "integrate":
        cx = sum(p[0] for p in path) / len(path)
        cy = sum(p[1] for p in path) / len(path)
        r = max(math.hypot(p[0] - cx, p[1] - cy) for p in path) * R
        out.append(f'<circle cx="{round(cx * R)}" cy="{round(cy * R)}" r="{round(r + 40)}" '
                   'class="g-line g-dash" marker-end="url(#ah)"/>')
    elif step.hold or prim in ("flood_drop", "dot"):
        x, y = path[0]
        big = 46 if prim == "flood_drop" else 30
        out.append(f'<circle cx="{round(x * R)}" cy="{round(y * R)}" r="{big}" class="g-ring"/>'
                   f'<circle cx="{round(x * R)}" cy="{round(y * R)}" r="9" class="g-dot"/>')
        if len(path) > 1:
            out.append(f'<path d="M{_pt(path[0])} L{_pt(path[-1])}" class="g-line" marker-end="url(#ah)"/>')
    elif prim == "wiggle":
        zig = " ".join(_pt(p) for p in path)
        out.append(f'<polyline points="{zig}" class="g-zig"/>')
        out.append(f'<path d="M{_pt(path[0])} L{_pt(path[-1])}" class="g-line" marker-end="url(#ah)"/>'
                   if math.dist(path[0], path[-1]) > 0.08 else
                   f'<circle cx="{round(path[0][0] * R)}" cy="{round(path[0][1] * R)}" r="30" class="g-ring"/>')
        out.append(f'<circle cx="{round(path[0][0] * R)}" cy="{round(path[0][1] * R)}" r="11" class="g-dot"/>')
    else:                                              # push, draw, pull through
        d = "M" + " L".join(_pt(p) for p in path)
        cls = "g-line" if prim == "push_drop" else "g-line g-dash"
        out.append(f'<path d="{d}" class="{cls}" marker-end="url(#ah)"/>')
        out.append(f'<circle cx="{round(path[0][0] * R)}" cy="{round(path[0][1] * R)}" r="11" class="g-dot"/>')
    # the halo under every stroke keeps it readable on white foam and on crema
    body = "".join(out)
    return f'<g class="g-halo">{body}</g><g class="g-ink">{body}</g>'


_DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="5" '
         'markerHeight="5" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" '
         'class="g-head"/></marker></defs>')
# the cup: a handle at four o'clock, the rim, the crema
_CUP = ('<g transform="rotate(32)"><rect x="430" y="-46" width="128" height="92" rx="40" '
        'class="c-rim"/></g><circle r="452" class="c-rim"/><circle r="400" class="c-crema"/>')


def cup_svg(thin: str, thick: str, guide: str = "", label: str = "") -> str:
    lab = f' aria-label="{_esc(label)}"' if label else ' aria-hidden="true"'
    return (f'<svg viewBox="{_VIEW}" role="img"{lab} xmlns="http://www.w3.org/2000/svg">'
            f'{_DEFS if guide else ""}{_CUP}'
            f'<path d="{thin}" class="c-thin" fill-rule="evenodd"/>'
            f'<path d="{thick}" class="c-foam" fill-rule="evenodd"/>{guide}</svg>')


def _esc(s: str) -> str:
    return (s or "").replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")


def _extent(field: np.ndarray) -> float:
    """What ``foam_paths`` calls the extent, for one of foam.js's fields (its outer points lie at 1.08 R)."""
    n = len(field)
    return 1.08 * n / (n - 1)


def _served(key: str, field: np.ndarray) -> np.ndarray:
    """A finished design the right way up."""
    return field if key in AS_POURED else np.ascontiguousarray(np.rot90(field, 2))


def route_pictures(pour, key: str, steps: Sequence) -> tuple:
    """Pour a design's route once (``pour`` is ``pours.simulator``'s): ({step
    index: (thin, thick)} after every pouring step, as the barista sees them,
    (thin, thick) of the finished cup, the right way up)."""
    r = pour(steps)
    return {k: foam_paths(f, _extent(f)) for k, f in r["after"].items()}, foam_paths(_served(key, r["final"]), _extent(r["final"]))


def thumb_paths(pour, key: str, steps: Sequence) -> tuple:
    """A gallery thumbnail's (thin, thick) paths: coarser, a few KB."""
    f = pour(steps)["final"]
    return foam_paths(_served(key, f), _extent(f), eps=1.2)


# ── what the tutor page is handed ───────────────────────────────────────────
LEVELS = ("Beginner", "Intermediate", "Advanced", "Showpiece")
BLURB = {"Beginner": "Start here — one or two elements.",
         "Intermediate": "Clean stops, pushes and the wiggle.",
         "Advanced": "Several elements in one pour.",
         "Showpiece": "Animals and multi-part art."}
THUMBS = Path(__file__).parent / "assets" / "library" / "thumbs.json"


def load_thumbs() -> dict:
    """{design key: [thin, thick]} precomputed by ``demo.build_library_thumbs``."""
    import json
    try:
        return json.loads(THUMBS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def short_name(design_name: str) -> str:
    return design_name.split(" (")[0]


def _secs(s: float) -> str:
    return f"~{s:.0f} s" if s >= 1.5 else f"~{s:.1f} s"


def _plain(text: str, limit: int = 220) -> str:
    """A pro's reason, its first clause only: what follows a ';' and the
    parentheses are mostly who-said-what, which a learner mid-pour skips."""
    import re
    t = re.sub(r"\s*\([^()]*\)", "", tidy_cue(text or "", limit))
    t = re.sub(r"[\s,;:]*\([^()]*$", "…", t)                 # an aside the clip cut open
    t = re.split(r"(?<=[.!?])\s+|;\s+", re.sub(r"\s{2,}", " ", t).strip(), maxsplit=1)[0]
    return t if not t or t[-1] in ".!?…" else t + "."


def _lead(tut: dict) -> tuple:
    """(the overview's opening line, the longer description behind 'Why
    this works'): the library's own one-liner when the pros' text replaced
    it, else the description's first sentence."""
    summary = tut.get("summary", "")
    if tut.get("tagline"):
        return tut["tagline"], summary
    head, rest = intro_split(summary, n=1, max_chars=200)
    if len(head) > 200:
        clipped = head[:200].rsplit(" ", 1)[0].rstrip(",;:—-– ") + "…"
        return clipped, summary
    return tidy_cue(head), rest


def _whys(info) -> List[str]:
    """The pros' reason for each route step, when the route came from the
    corpus (its steps map one to one onto the record's valid actions)."""
    from latte_coach import guides
    if info.source.get("kind") != "corpus":
        return [""] * len(info.steps)
    rec = guides.guide_for(info.source.get("design") or "") or {}
    valid = [s for s in sorted(rec.get("steps", []), key=lambda s: s.get("order", 0))
             if s.get("action") in guides.ACTIONS]
    if len(valid) != len(info.steps):
        return [""] * len(info.steps)
    return [_plain((s.get("why") or "").strip()) for s in valid]


def tutor_data(key: Optional[str], title: str, tut: dict, info, pictures: tuple) -> dict:
    """One design's tutor: an overview, a page per pouring step (the cup
    after it, the spout's path, the cue, the pitcher's height/flow/time and
    the pros' reason) and the finish (key variable, mistakes, sources)."""
    from latte_coach.spout import route_seconds
    snaps, final = pictures
    steps, whys = info.steps, _whys(info)
    pages = []
    for k, s in enumerate(steps):
        if s.is_break or k not in snaps:
            continue
        nxt = steps[k + 1].primitive if k + 1 < len(steps) else ""
        chips = [HEIGHT.get(s.height, s.height), FLOW.get(s.flow, s.flow), _secs(s.seconds)]
        if s.wiggle and s.oscillations:
            chips.append(f"{s.oscillations} swings")
        title_k = TITLES.get(s.primitive, s.name.title())
        tip = tidy_cue(s.tip or "").replace(" - ", " — ")
        kind = "flood_drop_on" if s.primitive == "flood_drop" and not s.hold else s.primitive + "_low" * (s.height == "LOW")
        pages.append({
            "title": title_k, "tip": tip[:1].upper() + tip[1:],
            "how": HOW.get(kind) or HOW.get(s.primitive, ""),
            "then": THEN.get(nxt, ""), "why": whys[k], "chips": chips,
            "svg": cup_svg(*snaps[k], guide_svg(s), f"Step {len(pages) + 1}: {title_k}"),
        })
    head, rest = _lead(tut)
    used =list(dict.fromkeys(p["title"] for p in pages if p["title"] != TITLES["integrate"]))
    sources = [{"site": x.get("site") or x.get("url", ""), "url": x.get("url", "")}
               for x in tut.get("sources") or []]
    return {
        "mode": "tutor", "key": key or title, "title": title, "level": tut.get("difficulty", ""),
        "summary": head, "more": rest,
        "seconds": round(route_seconds(steps)), "uses": used,
        "final": cup_svg(*final, label=f"The finished {title}"), "turned": key not in AS_POURED,
        "steps": pages,
        "key_variable": tut.get("key_variable", ""),
        "mistakes": list(tut.get("common_mistakes") or []),
        "guide": [tidy_milestone(m) if str(m)[:1].isdigit() else str(m)
                  for m in tut.get("milestones") or []],
        "reasoning": list(tut.get("pro_reasoning") or []),
        "sources": sources,
        "sources_label": ("Distilled from published guides" if tut.get("confidence")
                          else "Technique references"),
    }
