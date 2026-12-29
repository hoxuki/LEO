"""Regenerate the generated files of leo_pours/ (the standalone, dependency-free
LEO Pours app) from LEO's simulator:

    PYTHONUTF8=1 python scripts/build_leo_pours.py

Writes foam.js (a byte copy of the trainer's), routes.js (every design's route
plus the three lessons), the icons (a heart poured by that foam.js) and the
wordmark (drawn with pour_sim's crema). index.html, app.css, app.js,
manifest.webmanifest and sw.js are hand-written. Python deps (cv2, numpy, PIL,
Playwright's Chromium) are needed to BUILD only; the app has none.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from latte_coach.pour_sim import DEFAULT, PourSurface  # noqa: E402
from latte_coach.spout import choreography_designs, design_title, resolve_design, resolve_route, route_json  # noqa: E402
from latte_coach.tutorials import TUTORIALS  # noqa: E402
from latte_coach.ui.pours import CUP, simulator  # noqa: E402

OUT = ROOT / "leo_pours"
FOAM_SRC = ROOT / "latte_coach" / "ui" / "touch_trainer" / "foam.js"
BREAKS = ("stop", "lift")


def steps_for(name):
    return resolve_route(name).steps


# ───────────────────────────── routes + lessons ──────────────────────────────
# Wording follows docs/pour_guide/README.md.  (title, do, look, mistake) per step; the time is added to each goal.
LESSON_TEXT = {
    "Monk's Head": {
        "goal": "One plain round white circle in the middle. The easiest design.",
        "steps": [
            ("Fill the base",
             "Pour from about 5 cm up (height slider high, or hold Shift) with a thin stream near the edge of the cup, circling gently.",
             "Only brown coffee rising. Nothing white should appear yet. That is right.",
             "Pouring too low, so white shows up early and the base never gets deep."),
            ("Drop and flood",
             "Bring the spout right down (height low) onto the exact centre and open the flow. Hold still: the white circle blooms and grows. Then lift.",
             "A fat round white blob in the middle.",
             "Moving the spout around, which smears the circle into an oval."),
        ],
    },
    "Heart": {
        "goal": "A round white blob cut by one line so it becomes a heart.",
        "steps": [
            ("Fill the base",
             "About 5 cm up with a thin stream, circling near the edge of the cup.",
             "Nothing white should appear yet. That is right.",
             "Starting the white too early on a shallow base."),
            ("Drop and flood",
             "Bring the spout down just in front of the centre (a touch toward you) and open the flow. Hold still.",
             "A round white blob.",
             "Drifting while it blooms, which makes an oval."),
            ("Pull through",
             "Lift to about 5 cm and thin the stream to a thread. Start at the edge of the blob nearest you and draw one straight line through the middle, away from you, to about two thirds of the way to the far rim. Then stop.",
             "The near edge dips between two lobes and the far end is drawn out into a point: a heart. It points away from you, so your guest sees it the right way up.",
             "Stopping the line inside the blob, so there is no point."),
        ],
    },
    "Tulip": {
        "goal": "Four white rounds, each pushed into the one before, cut by one line into petals with a heart on top.",
        "steps": [
            ("Fill the base",
             "About 5 cm up with a thin stream, circling near the edge.",
             "No white yet, only the coffee rising.",
             "Pouring too fast and ending with a cup too full to fit the rounds."),
            ("Drop and flood",
             "Spout down on the centre and open the flow. As the white grows, ease slowly away from you. Then stop and lift.",
             "A round white cushion on the far side of the centre.",
             "Leaving the milk running while you lift, which drags a tail."),
            ("Push a drop",
             "Low, push flow. Set down well behind the first round, on your side, and push forward into it. Then stop and lift.",
             "The first round bends into a wide half-moon, with a thin brown line between the two.",
             "Setting down inside the first round, which closes the brown line."),
            ("Push a drop again",
             "Low, push flow. Set down nearer to you again and give a shorter push. Then stop and lift.",
             "Three layers, each smaller than the one before.",
             "Starting where the last drop started, so the stack has no spacing."),
            ("Last drop",
             "Low, close to your side of the cup. Hardly push at all: let it grow round, and keep the flow going into the next step.",
             "A round on your side of the stack. It becomes the heart on top.",
             "Stopping the flow here, which leaves a gap before the cut."),
            ("Pull through",
             "Lift to about 5 cm and thin the stream. Draw one straight line from the nearest round through them all to the far rim, then stop.",
             "The stack is pulled into petals with a stem.",
             "Pulling too slowly or too low, which smears the rounds instead of cutting them."),
        ],
    },
}
FLOW_WORD = {"THIN": "thin", "OPEN": "open", "PUSH": "push", "PULSE": "pulse", "STOP": "stop"}


def groups(steps):
    """Pouring step -> [that step + the stop/lift steps after it] (make_pour_guide.groups)."""
    g = []
    for k, s in enumerate(steps):
        if s.primitive in BREAKS and g:
            g[-1].append(k)
        elif s.primitive not in BREAKS:
            g.append([k])
    return g


def build_routes():
    designs = choreography_designs()
    routes = []
    for name in designs:
        key = resolve_design(name)
        routes.append({"name": name, "title": design_title(name),
                       "difficulty": TUTORIALS.get(key, {}).get("difficulty", ""),
                       "steps": route_json(steps_for(name), 1.0)})
    lessons = {}
    for name, txt in LESSON_TEXT.items():
        grp = groups(steps_for(name))
        assert len(grp) == len(txt["steps"]), (name, len(grp))
        st = steps_for(name)
        out = []
        for g, (title, do, look, mistake) in zip(grp, txt["steps"]):
            s = st[g[0]]
            out.append({"title": title, "height": "LOW" if s.height == "LOW" else "HIGH",
                        "flow": FLOW_WORD.get(s.flow, s.flow.lower()),
                        "seconds": round(sum(st[k].seconds for k in g), 1),
                        "from": g[0], "to": g[-1], "do": do, "look": look, "mistake": mistake})
        lessons[name] = {"goal": f"{txt['goal']} About {sum(s.seconds for s in st):.0f} seconds.", "steps": out}
    (OUT / "routes.js").write_text(
        "/* generated by scripts/build_leo_pours.py: do not edit */\n"
        "window.LEO_ROUTES=" + json.dumps(routes, separators=(",", ":")).replace("</", "<\\/") + ";\n"
        "window.LEO_LESSONS=" + json.dumps(lessons, separators=(",", ":")).replace("</", "<\\/") + ";\n",
        encoding="utf-8")
    return len(routes)


# ──────────────────────────────── icons ──────────────────────────────────────
def build_icons():
    """A cup with a heart in it, from above and the right way up. It fills the icon, so a round (maskable) one shows just the cup."""
    from PIL import Image
    with simulator() as pour:
        cup = pour(steps_for("Heart"), size=1024, turn=180, n=384)["final"]
    m = round(1024 * (0.5 - 1.17 * CUP))                      # the cup's edge touches the icon's
    cup = cup[m:1024 - m, m:1024 - m]
    for fn, s in {"icon-512.png": 512, "icon-192.png": 192, "apple-touch-icon.png": 180, "favicon.png": 64}.items():
        im = Image.fromarray(cv2.resize(cup, (s, s), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy())
        im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG).save(OUT / fn, optimize=True)     # a third of the size


# ─────────────────────────────── wordmark ────────────────────────────────────
def text_mask(n, extent, text, width_units, dy_units=0.0):
    """The text as a 0..1 field (n x n over [-extent, extent]^2), centred, plus a pulled swash beneath."""
    from PIL import Image, ImageDraw, ImageFont
    font = None
    for f in ("ARLRDBD.TTF", "arialbd.ttf", "seguibl.ttf", "DejaVuSans-Bold.ttf"):
        try:
            font = f
            ImageFont.truetype(f, 20)
            break
        except OSError:
            font = None
    assert font, "no bold font found for the wordmark"
    ppu = n / (2 * extent)
    size = 40
    while ImageFont.truetype(font, size).getlength(text) < width_units * ppu:
        size += 4
    F = ImageFont.truetype(font, size)
    im = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(im)
    l, t, rr, b = d.textbbox((0, 0), text, font=F)
    d.text(((n - (rr - l)) / 2 - l, (n - (b - t)) / 2 - t + dy_units * ppu), text, font=F, fill=255,
           stroke_width=max(1, size // 90), stroke_fill=255)
    m = np.asarray(im, np.float32) / 255.0
    # the swash: a thin stem pulled under "Pours" like the cut through a rosetta, tapering to a point
    y0 = n / 2 + (dy_units + 0.205) * ppu
    x0, x1 = n / 2 - 0.72 * ppu, n / 2 + 0.80 * ppu
    pts = [(x0 + (x1 - x0) * u, y0 + 0.012 * ppu * np.sin(u * 3.2)) for u in np.linspace(0, 1, 60)]
    for k in range(len(pts) - 1):
        u = k / len(pts)
        cv2.line(m, (int(pts[k][0]), int(pts[k][1])), (int(pts[k + 1][0]), int(pts[k + 1][1])), 1.0,
                 max(3, int(0.034 * ppu * (1 - u) ** 0.45)), cv2.LINE_AA)
    return m


def build_wordmark():
    """'LEO Pours' poured in foam on crema: the letter mask is bent by a smooth random current so
    strokes wobble and ends round off like poured milk, then rendered by pour_sim (crema mottle,
    vignette, the dark crema line hugging each letter) as a full-bleed band."""
    cfg = dataclasses.replace(DEFAULT, n=900)
    n = cfg.n
    sim = PourSurface(cfg, 3)
    m = text_mask(n, cfg.extent, "LEO Pours", 1.56, dy_units=-0.045)
    rng = np.random.default_rng(11)

    def noise(sig):
        a = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), sig)
        return a / a.std()

    gx, gy = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
    m = cv2.remap(m, gx + noise(26) * 5.0, gy + noise(26) * 5.0, cv2.INTER_CUBIC)       # wobble
    m = cv2.GaussianBlur(m, (0, 0), n * 0.004)
    m = np.clip((m - 0.5) * 2.6 + 0.5, 0, 1)                                              # round the ends
    m = cv2.GaussianBlur(m, (0, 0), n * 0.002)
    sim.foam[:] = m * 0.95
    sim.foam[sim._outside] = 0.0
    size = 2600
    img = sim.render(size, {"noise": 0.0, "mottle": 22.0, "vignette": 0.34, "edge_dark": 0.42,
                            "transfer": (0.36, 0.64)}).astype(np.float32)
    cx, r = size // 2, int(size * 0.42)
    hw = int(0.92 * r)
    hh = hw // 4
    band = img[cx - hh:cx + hh, cx - hw:cx + hw]
    lum = band.mean(axis=2)
    f = np.clip((lum - 150.0) / 80.0, 0, 1)                                               # where the foam is
    fb = cv2.GaussianBlur(f, (0, 0), 5)
    sheen = np.clip(fb - np.roll(np.roll(fb, 14, 0), 14, 1), 0, 1)                        # light from top left
    band = band + 36.0 * cv2.GaussianBlur(sheen, (0, 0), 6)[:, :, None] * f[:, :, None]
    grain = cv2.GaussianBlur(rng.normal(0, 1, band.shape[:2]).astype(np.float32), (0, 0), 1.6) * 9.0
    band = np.clip(band + grain[:, :, None] * (1 - 0.6 * f[:, :, None]), 0, 255).astype(np.uint8)   # crema grain
    for fn, w in (("wordmark.png", 1200), ("wordmark-600.png", 600)):
        cv2.imwrite(str(OUT / fn), cv2.resize(band, (w, w // 4), interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    shutil.copyfile(FOAM_SRC, OUT / "foam.js")
    n = build_routes()
    build_icons()
    build_wordmark()
    print(f"leo_pours/: {n} routes, 3 lessons, icons, wordmark in {time.time() - t0:.0f}s")
