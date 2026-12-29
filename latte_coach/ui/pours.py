"""
pours.py — routes poured on the practice simulator (``touch_trainer/foam.js``), for the pictures LEO ships: the
Library's cups, the sample cups, the first screen's tulip, the app icon and the printed guide.

The simulator is JavaScript and draws with WebGL, so it runs in Playwright's Chromium, as it does in the app. Only
building those pictures needs that; the app itself just shows them.

    with simulator() as pour:
        pour(steps)                              # the milk: {"after": {step: field}, "final": field}, n x n, 0 to 1
        pour(steps, size=640)["final"]           # the finished cup from above (BGR)
        pour(steps, size=320, fps=10)["frames"]  # the pour: [(step, where the spout is or None, picture)]

Wiggles run at the pace people practise at (LeoFoam.ease), so a picture shows what the app's own practice pours. Cups are seen the
way the barista sees them, the far rim at the top; ``turn`` turns them, 180 is how the guest sees them.
"""
from __future__ import annotations

import base64
import contextlib
from pathlib import Path

import cv2
import numpy as np

FOAM_JS = Path(__file__).parent / "touch_trainer" / "foam.js"
CUP = 0.42                              # the cup's radius in a picture, as a share of its side
_JS = """([route, o]) => {
  const steps = route.map(LeoFoam.ease), f = new LeoFoam(o.n), dt = 1 / 60, S = o.size, c = document.createElement("canvas"), g = c.getContext("2d"), R = o.cup * S, after = {}, frames = [];
  c.width = c.height = Math.max(S, 1);
  const milk = () => { let s = ""; for (const v of f.foam) s += String.fromCharCode(Math.round(255 * Math.min(Math.max(v, 0), 1))); return btoa(s); };
  const ring = (r0, r1, stops) => { const a = g.createRadialGradient(0, 0, r0, 0, 0, r1); stops.forEach(([t, col]) => a.addColorStop(t, col)); return a; };
  const picture = () => {
    g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = "#4a3c33"; g.fillRect(0, 0, S, S); g.translate(S / 2, S / 2);
    g.fillStyle = ring(R * 1.1, R * 1.4, [[0, "rgba(20,12,8,.55)"], [1, "rgba(20,12,8,0)"]]); g.fillRect(-S / 2, -S / 2, S, S);      // its shadow on the table
    g.fillStyle = ring(R, R * 1.17, [[0, "#b9b0a5"], [0.25, "#f6f3ee"], [0.8, "#ece7e0"], [1, "#cfc7bd"]]); g.beginPath(); g.arc(0, 0, R * 1.17, 0, 7); g.fill();
    f.draw(g, 0, 0, R, o.turn * Math.PI / 180);
    return c.toDataURL("image/png").split(",")[1];
  };
  let t = 0;
  steps.forEach((s, k) => {
    const m = Math.max(1, Math.round(s.seconds / dt)), down = !LeoFoam.isBreak(s);
    for (let i = 0; i < m; i++, t++) {
      f.stepRoute(s, (i + 0.5) / m, dt, down);
      if (o.fps && t % Math.round(60 / o.fps) === 0) frames.push([k, down ? LeoFoam.pointAt(s, (i + 0.5) / m) : null, picture()]);
    }
    if (down && !S) after[k] = milk();
  });
  for (let i = 0; i < 90 && f.flowActive; i++) f.step(dt, null, 0, 0);
  return { after, frames, final: S ? picture() : milk() };
}"""


def _img(b64: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)


@contextlib.contextmanager
def simulator():
    """A function that pours a route: ``pour(steps, size=0, fps=0, turn=0, n=256)``. See the module's text."""
    from playwright.sync_api import sync_playwright
    from latte_coach.spout import route_json
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])      # the same picture on every computer
        page = browser.new_page()
        page.add_script_tag(content=FOAM_JS.read_text(encoding="utf-8"))

        def pour(steps, size: int = 0, fps: float = 0, turn: float = 0, n: int = 256) -> dict:
            r = page.evaluate(_JS, [route_json(steps), {"n": n, "size": size, "fps": fps, "turn": turn, "cup": CUP}])
            read = _img if size else lambda b: np.frombuffer(base64.b64decode(b), np.uint8).reshape(n, n).astype(np.float32) / 255
            return {"after": {int(k): read(b) for k, b in r["after"].items()}, "frames": [(k, at, read(b)) for k, at, b in r["frames"]], "final": read(r["final"])}

        try:
            yield pour
        finally:
            browser.close()
