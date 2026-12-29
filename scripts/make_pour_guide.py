"""Write docs/pour_guide/: the app's three lessons (LESSON_TEXT in build_leo_pours.py) as a page to read or print, every step
poured on the practice simulator.

    PYTHONUTF8=1 python scripts/make_pour_guide.py          (needs Playwright's Chromium)
"""
from __future__ import annotations

import re

import cv2
from PIL import Image

from build_leo_pours import FLOW_WORD, LESSON_TEXT, ROOT, groups, steps_for      # it also puts the repo on the path
from latte_coach.ui.pours import CUP, simulator

OUT = ROOT / "docs" / "pour_guide"
SIZE, FPS = 300, 12
HEAD = """# Latte art pour guide: Monk's Head, Heart, Tulip

All pictures here are **simulated**: LEO's practice simulator poured them, they are not photos. The step pictures show the cup from above, the way you see it: the far rim at the top, you at the bottom. The yellow mark is the pitcher's spout: a dot means the spout is low, on the surface; a ring means it is held high. The finished cup is turned round, the way your guest sees it.

## Before you pour

- Start with a cup about half full of espresso and silky milk (glossy, no big bubbles). Swirl the milk in the pitcher right before you pour.
- **Tilt the cup** toward the pitcher at the start (about 20 degrees), then bring it level while you pour, so the design ends in the middle of a full cup.
- **High pitcher** (about 5 cm above the cup) with a thin stream: the milk dives under the coffee. This only fills the cup; it makes no white yet.
- **Low pitcher** (spout almost touching the surface): the milk floats on top and makes white shapes.
- **Flow**: thin = a pencil-width stream; open = the full spout; push = open flow moved steadily forward. Keep the stream unbroken.
- Stop the flow and lift the pitcher between shapes, as the steps say.
"""
TAIL = """
## Practise it in LEO

Open Rehearse, then Free pour. Hold to pour low; hold Shift (or the right mouse button, or two fingers) to pour high. Watch shows the dot pouring the design, and Score compares your cup to it.

The rosetta comes next, once you can pour a tulip. Start with the Slosetta, a slow rosetta with fewer swings.

This page and its pictures are written by `python scripts/make_pour_guide.py` from the lessons in `scripts/build_leo_pours.py`.
"""


def mark(img, step, at):
    """The spout: a dot when it is low, a ring when it is held high."""
    if at is not None:
        c, low = tuple(round(SIZE * (0.5 + CUP * v)) for v in at), step.height == "LOW"
        cv2.circle(img, c, 7 if low else 9, (255, 255, 255) if low else (60, 220, 255), -1 if low else 2, cv2.LINE_AA)
        cv2.circle(img, c, 8 if low else 11, (60, 220, 255) if low else (40, 40, 40), 2 if low else 1, cv2.LINE_AA)
    return img


def save(path, frames):
    """An animation that opens on its last picture (what a printed page shows), then plays and rests there again."""
    im = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in [frames[-1], *frames, frames[-1]]]
    im[0].save(path, save_all=True, append_images=im[1:], loop=0, quality=60, method=6, duration=[1000] + [round(1000 / FPS)] * len(frames) + [1200])


def main() -> None:
    page = [HEAD]
    with simulator() as pour:
        for i, (name, lesson) in enumerate(LESSON_TEXT.items(), 1):
            steps, slug = steps_for(name), name.lower().replace("'", "").replace(" ", "_")
            d = OUT / slug
            d.mkdir(parents=True, exist_ok=True)
            frames = [(k, mark(f.copy(), steps[k], at)) for k, at, f in pour(steps, size=SIZE, fps=FPS)["frames"]]
            page.append(f"\n## {i}. {name} (about {sum(s.seconds for s in steps):.0f} seconds)\n\nGoal: {lesson['goal']}\n")
            for n, (g, (title, do, look, mistake)) in enumerate(zip(groups(steps), lesson["steps"]), 1):
                save(d / f"step{n}.webp", [f for k, f in frames if k in g])
                s, do = steps[g[0]], re.sub(r" \(height[^)]*\)", "", do)            # the app's own controls mean nothing on paper
                page.append(f"{n}. **{title}: {'LOW' if s.height == 'LOW' else 'HIGH'}, {FLOW_WORD[s.flow]} flow, {sum(steps[k].seconds for k in g):.1f} s.** "
                            f"{do} *Look for:* {look} *Common mistake:* {mistake}\n\n   ![{name} step {n}]({slug}/step{n}.webp)")
            save(d / "full.webp", [f for _, f in frames])
            cv2.imwrite(str(d / "final.jpg"), pour(steps, size=480, turn=180)["final"], [cv2.IMWRITE_JPEG_QUALITY, 88])
            page.append(f"\nThe whole pour, and the finished cup as your guest sees it:\n\n![{name}, the whole pour]({slug}/full.webp) ![{name}, finished]({slug}/final.jpg)")
    (OUT / "README.md").write_text("\n".join(page) + "\n" + TAIL, encoding="utf-8", newline="\n")
    for p in sorted(OUT.rglob("*.*")):
        print(f"{p.stat().st_size / 1024:6.0f} KB  {p.relative_to(OUT)}")


if __name__ == "__main__":
    main()
