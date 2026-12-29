"""
demo.py — the no-data "try it" path: four sample cups, the first screen's
animation and the Library's gallery.

Every cup is a design's own route poured on the simulator people practise on
(``pours``), seen the way a guest sees it. The images are precomputed and
committed under ``latte_coach/ui/assets/`` so every visitor sees (and grades)
the very same cup.

Rebuild the assets (after a route or simulator change; needs Playwright's Chromium):

    python -m latte_coach.ui.demo
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import cv2
import numpy as np

from latte_coach.spout import resolve_route
from latte_coach.ui.pours import simulator

ASSETS = Path(__file__).parent / "assets"
# How far each cup is turned for its picture: 180 is a guest's view. The swan stands with its neck up, a little further round.
SAMPLE_DESIGNS = {"Heart": 180, "Tulip": 180, "Rosetta": 180, "Swan": 210}
HERO = ASSETS / "hero_tulip.webp"
HERO_BUDGET = 250 * 1024          # bytes
SAMPLE_BUDGET = 120 * 1024


def sample_path(design: str) -> Path:
    return ASSETS / f"sample_{design.lower()}.jpg"


@functools.lru_cache(maxsize=4)
def sample_cup(design: str) -> np.ndarray:
    """The committed sample cup for ``design`` (BGR). Treat the array as read-only."""
    img = cv2.imread(str(sample_path(design)), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"{sample_path(design)}: run python -m latte_coach.ui.demo")
    img.setflags(write=False)
    return img


def build_hero(pour, size: int = 360, fps: int = 10) -> None:
    """The first screen's tulip. It opens on the finished cup (what a still
    screenshot or a slow first paint shows), then pours it, with the brown
    start cut to half a second, and rests on the finished cup again."""
    from PIL import Image
    r = pour(resolve_route("Tulip").steps, size=size, fps=fps, turn=180)
    base, rest = ([f for k, _, f in r["frames"] if (k == 0) == first] for first in (True, False))
    frames = [Image.fromarray(f[:, :, ::-1].copy()) for f in [r["final"], *base[-fps // 2:], *rest, r["final"]]]
    frames[0].save(HERO, save_all=True, append_images=frames[1:], loop=0, quality=40, method=6,
                   duration=[1500] + [round(1000 / fps)] * (len(frames) - 2) + [2000])


# ── the Library's gallery: every design's finished cup, precomputed ─────────
def build_library_thumbs(pour) -> None:
    """Pour every Library design's route once and keep its finished cup as
    traced foam paths (``tutor.THUMBS``), so the gallery draws a cup per
    design without ever simulating on open."""
    from latte_coach.tutorials import search_tutorials
    from latte_coach.ui import tutor
    thumbs = {key: list(tutor.thumb_paths(pour, key, info.steps)) for key in search_tutorials("")
              if (info := resolve_route(key)) is not None}
    tutor.THUMBS.parent.mkdir(parents=True, exist_ok=True)
    tutor.THUMBS.write_text(json.dumps(thumbs, separators=(",", ":")), encoding="utf-8")


def build_assets() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    with simulator() as pour:
        for design, turn in SAMPLE_DESIGNS.items():
            img = pour(resolve_route(design).steps, size=640, turn=turn)["final"]
            cv2.imwrite(str(sample_path(design)), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        build_hero(pour)
        build_library_thumbs(pour)
    for p in [*map(sample_path, SAMPLE_DESIGNS), HERO]:
        print(f"{p.stat().st_size / 1024:7.1f} KB  {p.name}")


if __name__ == "__main__":
    build_assets()
