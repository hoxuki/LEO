"""
segdata.py — training scenes for the learned foam segmenter.

The CV grader's foam mask fails on about half of real photos, and always the
same way: the white cup rim, the saucer or a bright table is taken for
foam, or the cup circle locks onto the saucer. Those are failures of the
SCENE, not of the latte art. So the segmenter's training images are
composites: the liquid (crema + foam, with its EXACT masks) comes from the
generators — procedural pours, physics-simulated pours and seam-model route
pours — and everything around it is drawn to look like the places real
latte photos are taken:

* backgrounds: wood grain, coffee beans, marble, granite speckle, checked
  cloth, a drip-tray grate, plain gradients, and patches cut from the
  corners of real pour photos (never from the benchmark photos);
* white and coloured saucers with shading and a highlight ring; the cup's
  ceramic rim with lighting, a specular arc and the inner wall that shows
  as a pale crescent when the liquid sits below the lip; handles;
* a lighter crema halo toward the rim; spoons, hands over the rim, stock
  photo bands, letterbox bars;
* oblique viewpoints (the cup becomes an ellipse), colour casts, blur,
  noise and JPEG.

Labels: 0 = anything that is not the liquid surface (rim, saucer, table,
hands), 1 = crema, 2 = foam — the three classes the segmenter predicts.

    python -m latte_coach.model.segdata --out data/seg_synth --n 4000 --workers 10
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

SCENE_SIZE = 224
REAL_POURS = Path("data/pours/images")
ROUTE_CONTENT = Path("data/synthetic_routes_seg")


# ─────────────────────────────── textures ─────────────────────────────────
def _noise(rng, size: int, scale: float) -> np.ndarray:
    k = max(2, int(size / max(scale, 1.0)))
    n = rng.normal(0, 1, (k, k)).astype(np.float32)
    return cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC)


def _wood(rng, s):
    base = np.array([rng.uniform(40, 160), rng.uniform(60, 170), rng.uniform(90, 200)], np.float32)
    if rng.uniform() < 0.3:                            # grey weathered wood
        base = np.full(3, rng.uniform(60, 170), np.float32)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    ang = rng.uniform(0, math.pi)
    u = xx * math.cos(ang) + yy * math.sin(ang)
    turb = _noise(rng, s, s / 6) * rng.uniform(4, 14)
    grain = np.sin((u + turb) * rng.uniform(0.15, 0.5)) * 0.5 + 0.5
    planks = (np.floor((xx * -math.sin(ang) + yy * math.cos(ang)) / rng.uniform(25, 70)) % 2) * rng.uniform(-18, 18)
    img = base[None, None, :] * (0.75 + 0.35 * grain[:, :, None]) + planks[:, :, None]
    return img


def _beans(rng, s):
    img = np.zeros((s, s, 3), np.float32)
    img[:] = (rng.uniform(10, 30), rng.uniform(15, 35), rng.uniform(25, 50))
    n = int(rng.uniform(120, 260) * (s / 224) ** 2)
    for _ in range(n):
        c = (int(rng.uniform(0, s)), int(rng.uniform(0, s)))
        a = int(rng.uniform(5, 11) * s / 224)
        b = int(a * rng.uniform(0.6, 0.8))
        ang = rng.uniform(0, 180)
        col = (rng.uniform(15, 50), rng.uniform(30, 70), rng.uniform(60, 120))
        cv2.ellipse(img, c, (a, b), ang, 0, 360, col, -1, cv2.LINE_AA)
        hi = tuple(min(255, v * 1.5) for v in col)
        cv2.ellipse(img, (c[0] - 1, c[1] - 1), (max(a // 2, 1), max(b // 3, 1)), ang, 0, 360, hi, -1, cv2.LINE_AA)
        dx, dy = math.cos(math.radians(ang)) * a * 0.8, math.sin(math.radians(ang)) * a * 0.8
        cv2.line(img, (int(c[0] - dx), int(c[1] - dy)), (int(c[0] + dx), int(c[1] + dy)), (8, 12, 20), 1, cv2.LINE_AA)
    return img


def _marble(rng, s):
    base = rng.uniform(170, 245)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    turb = _noise(rng, s, s / 4) * 20 + _noise(rng, s, s / 12) * 6
    v = np.abs(np.sin((xx * rng.uniform(0.01, 0.04) + yy * rng.uniform(0.01, 0.04)) + turb * 0.15))
    veins = (v < rng.uniform(0.06, 0.15)).astype(np.float32)
    veins = cv2.GaussianBlur(veins, (0, 0), 1.2)
    img = np.full((s, s, 3), base, np.float32) - veins[:, :, None] * rng.uniform(40, 110)
    img += _noise(rng, s, s / 20)[:, :, None] * 5
    return img


def _speckle(rng, s):
    base = rng.uniform(40, 220)
    img = np.full((s, s, 3), base, np.float32)
    dots = rng.uniform(0, 1, (s, s)) < rng.uniform(0.05, 0.25)
    img[dots] = rng.uniform(0, 255, 3)
    img[rng.uniform(0, 1, (s, s)) < 0.1] = rng.uniform(0, 80)
    return cv2.GaussianBlur(img, (0, 0), 0.7)


def _cloth(rng, s):
    a, b = rng.uniform(0, 255, 3), rng.uniform(150, 255, 3)
    k = rng.uniform(8, 30) * s / 224
    yy, xx = np.mgrid[0:s, 0:s]
    if rng.uniform() < 0.5:
        m = ((xx // k + yy // k) % 2).astype(np.float32)
    else:
        m = ((xx // k) % 2).astype(np.float32)
    img = a[None, None, :] * m[:, :, None] + b[None, None, :] * (1 - m[:, :, None])
    return cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)


def _grate(rng, s):
    img = np.full((s, s, 3), rng.uniform(90, 200), np.float32)
    img += _noise(rng, s, s / 3)[:, :, None] * 15
    step = rng.uniform(12, 24) * s / 224
    r = step * rng.uniform(0.25, 0.4)
    off = 0
    y = 0.0
    while y < s + step:
        x = off
        while x < s + step:
            cv2.circle(img, (int(x), int(y)), int(r), (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x - 1), int(y - 1)), int(r), (230, 230, 230), 1, cv2.LINE_AA)
            x += step
        off = step / 2 - off
        y += step * 0.87
    return img


def _muted(rng, lo=0, hi=255):
    c = rng.uniform(lo, hi, 3)
    return 0.45 * c + 0.55 * c.mean()


def _plain(rng, s):
    a, b = _muted(rng), _muted(rng)
    t = np.linspace(0, 1, s, dtype=np.float32)
    g = t[:, None] if rng.uniform() < 0.5 else t[None, :]
    g = np.broadcast_to(g, (s, s))
    return a[None, None, :] * (1 - g[:, :, None]) + b[None, None, :] * g[:, :, None]


def _real_patch(rng, s, pool: List[Path]):
    """A corner of a real pour photo (the table around the cup)."""
    for _ in range(6):
        p = pool[int(rng.integers(len(pool)))]
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        cs = int(min(h, w) * rng.uniform(0.2, 0.3))
        corner = int(rng.integers(4))
        y0 = 0 if corner < 2 else h - cs
        x0 = 0 if corner % 2 == 0 else w - cs
        patch = img[y0:y0 + cs, x0:x0 + cs]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        crema_like = ((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 25) & (hsv[:, :, 1] > 90)
                      & (hsv[:, :, 2] > 80)).mean()
        if crema_like > 0.25:
            continue
        # tile the patch (mirrored) up to the scene size
        t = cv2.resize(patch, (s // 2 + 1, s // 2 + 1))
        big = np.vstack([np.hstack([t, t[:, ::-1]]), np.hstack([t[::-1], t[::-1, ::-1]])])[:s, :s]
        return big.astype(np.float32)
    return _plain(rng, s)


_TEXTURES = [(_wood, 3.0), (_beans, 1.2), (_marble, 1.5), (_speckle, 1.0), (_cloth, 0.8),
             (_grate, 1.0), (_plain, 1.2)]


def background(rng, s: int, real_pool: Optional[List[Path]] = None) -> np.ndarray:
    if real_pool and rng.uniform() < 0.3:
        img = _real_patch(rng, s, real_pool)
    else:
        w = np.array([x[1] for x in _TEXTURES])
        fn = _TEXTURES[int(rng.choice(len(_TEXTURES), p=w / w.sum()))][0]
        img = fn(rng, s)
    return np.clip(img, 0, 255).astype(np.float32)


def real_background_pool(exclude: Optional[set] = None) -> List[Path]:
    """Real pour photos whose corners may serve as table texture — never
    the benchmark photos (they are what the segmenter is judged on)."""
    if not REAL_POURS.exists():
        return []
    ex = set(exclude or ())
    try:
        from latte_coach.model.benchmark import REAL_CSV
        with open(REAL_CSV, newline="", encoding="utf-8") as fh:
            ex |= {r["id"] for r in csv.DictReader(fh)}
    except OSError:
        pass
    return [p for p in sorted(REAL_POURS.glob("*.jpg")) if p.stem not in ex]


# ─────────────────────────────── content ──────────────────────────────────
def content_procedural(rng) -> Tuple[np.ndarray, np.ndarray]:
    from latte_coach.model import synthetic
    m: dict = {}
    pat = synthetic.PATTERNS[int(rng.integers(len(synthetic.PATTERNS)))]
    img, _ = synthetic.generate_sample(pat, float(rng.uniform(0.3, 1.0)), rng, size=384, masks=m)
    lab = np.zeros(img.shape[:2], np.uint8)
    lab[m["cup"] > 0] = 1
    lab[(m["foam"] > 0) & (m["cup"] > 0)] = 2
    return img, lab


def content_physics(rng) -> Tuple[np.ndarray, np.ndarray]:
    from latte_coach.model import synthetic
    m: dict = {}
    pat = synthetic.PATTERNS[int(rng.integers(len(synthetic.PATTERNS)))]
    img, _ = synthetic.generate_physics_sample(pat, float(rng.uniform(0.3, 1.0)), rng, size=384, masks=m)
    lab = np.zeros(img.shape[:2], np.uint8)
    lab[m["cup"] > 0] = 1
    lab[(m["foam"] > 0) & (m["cup"] > 0)] = 2
    return img, lab


def content_route(rng, root: Path = ROUTE_CONTENT) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    ids = sorted(p.stem for p in (root / "masks").glob("*.png")) if (root / "masks").exists() else []
    if not ids:
        return None
    i = ids[int(rng.integers(len(ids)))]
    img = cv2.imread(str(root / "images" / f"{i}.jpg"))
    lab = cv2.imread(str(root / "masks" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
    if img is None or lab is None:
        return None
    lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, lab


def _liquid_disc(img, lab, radius: int):
    """The liquid (label >= 1) resampled into a (2R+1)^2 square centred on
    the disc, with its labels."""
    cup = (lab >= 1).astype(np.uint8)
    m = cv2.moments(cup)
    if m["m00"] < 50:
        return None
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    r = math.sqrt(m["m00"] / math.pi)
    D = 2 * radius + 1
    s = D / (2 * r)
    M = np.float32([[s, 0, radius - cx * s], [0, s, radius - cy * s]])
    im = cv2.warpAffine(img, M, (D, D), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT)
    lb = cv2.warpAffine(lab, M, (D, D), flags=cv2.INTER_NEAREST, borderValue=0)
    return im.astype(np.float32), lb


# ─────────────────────────────── the scene ────────────────────────────────
def _shade(rng):
    return rng.uniform(0, 2 * math.pi), rng.uniform(0.1, 0.35)


def _ceramic_colour(rng):
    u = rng.uniform()
    if u < 0.6:
        v = rng.uniform(200, 250)
        return np.array([v, v, v]) * rng.uniform(0.95, 1.03, 3)
    if u < 0.8:                                          # black / grey / navy
        return np.array([rng.uniform(25, 90), rng.uniform(25, 80), rng.uniform(20, 70)])
    return _muted(rng, 40, 240)


def compose_scene(content: np.ndarray, clabel: np.ndarray, rng: np.random.Generator,
                  size: int = SCENE_SIZE, real_pool: Optional[List[Path]] = None
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """One photo-like scene around a generated liquid disc and its exact
    3-class label (see the module docstring)."""
    W = int(size * 1.6)                          # draw bigger, crop/warp down
    img = background(rng, W, real_pool)
    lab = np.zeros((W, W), np.uint8)
    R = int(W * rng.uniform(0.10, 0.30))
    cx = int(W / 2 + rng.uniform(-0.15, 0.15) * W)
    cy = int(W / 2 + rng.uniform(-0.15, 0.15) * W)
    light, shade_amt = _shade(rng)
    yy, xx = np.mgrid[0:W, 0:W].astype(np.float32)
    lx, ly = math.cos(light), math.sin(light)

    def shaded(colour, cx_, cy_, rad):
        g = ((xx - cx_) * lx + (yy - cy_) * ly) / max(rad, 1)
        return colour[None, None, :] * (1.0 - shade_amt * np.clip(g, -1, 1)[:, :, None] * 0.5)

    # shadow of the cup/saucer
    if rng.uniform() < 0.6:
        sh = np.zeros((W, W), np.float32)
        cv2.circle(sh, (int(cx + lx * R * 0.25), int(cy + ly * R * 0.25)), int(R * rng.uniform(1.3, 2.0)), 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), R * 0.25)
        img *= (1.0 - 0.35 * sh[:, :, None])
    # saucer
    if rng.uniform() < 0.55:
        sr = R * rng.uniform(1.45, 1.95)
        scol = _ceramic_colour(rng)
        sc = (int(cx + rng.uniform(-0.1, 0.1) * R), int(cy + rng.uniform(-0.1, 0.1) * R))
        m = np.zeros((W, W), np.uint8)
        cv2.circle(m, sc, int(sr), 255, -1, cv2.LINE_AA)
        a = (m.astype(np.float32) / 255.0)[:, :, None]
        img = img * (1 - a) + shaded(scol, sc[0], sc[1], sr) * a
        cv2.circle(img, sc, int(sr * rng.uniform(0.62, 0.8)), tuple(float(v) * 0.85 for v in scol), 2, cv2.LINE_AA)
        cv2.circle(img, sc, int(sr), tuple(min(255.0, float(v) * 1.1) for v in scol), 1, cv2.LINE_AA)
    # cup body + handle + rim
    ccol = _ceramic_colour(rng)
    rim = R * rng.uniform(1.07, 1.3)
    if rng.uniform() < 0.8:
        ang = rng.uniform(0, 2 * math.pi)
        hx, hy = cx + math.cos(ang) * rim * 1.15, cy + math.sin(ang) * rim * 1.15
        hl = int(R * rng.uniform(0.35, 0.55))
        cv2.ellipse(img, (int(hx), int(hy)), (hl, max(3, int(hl * 0.45))), math.degrees(ang), 0, 360,
                    tuple(float(v) * 0.9 for v in ccol), -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(hx + math.cos(ang) * hl * 0.2), int(hy + math.sin(ang) * hl * 0.2)),
                    (max(2, int(hl * 0.55)), max(2, int(hl * 0.2))), math.degrees(ang), 0, 360,
                    tuple(float(v) * 0.4 for v in img[min(max(int(hy), 0), W - 1), min(max(int(hx), 0), W - 1)]),
                    -1, cv2.LINE_AA)
    m = np.zeros((W, W), np.uint8)
    cv2.circle(m, (cx, cy), int(rim), 255, -1, cv2.LINE_AA)
    a = (m.astype(np.float32) / 255.0)[:, :, None]
    img = img * (1 - a) + shaded(ccol, cx, cy, rim) * a
    # specular arc on the rim
    if rng.uniform() < 0.6:
        a0 = math.degrees(light) + 180 + rng.uniform(-40, 40)
        cv2.ellipse(img, (cx, cy), (int(rim * 0.97), int(rim * 0.97)), 0, a0, a0 + rng.uniform(30, 90),
                    (255, 255, 255), max(1, int(R * 0.04)), cv2.LINE_AA)
    # inner wall: the liquid sits below the lip, off-centre on an oblique view
    wall_r = R * rng.uniform(1.0, 1.06)
    cv2.circle(img, (cx, cy), int(wall_r), tuple(float(v) * rng.uniform(0.7, 0.95) for v in ccol), -1, cv2.LINE_AA)
    off = rng.uniform(0, 0.06) * R
    oang = rng.uniform(0, 2 * math.pi)
    lcx, lcy = cx + math.cos(oang) * off, cy + math.sin(oang) * off
    # the liquid
    disc = _liquid_disc(content, clabel, int(R))
    if disc is None:
        return None
    lim, llb = disc
    D = lim.shape[0]
    # crema halo toward the rim
    if rng.uniform() < 0.5:
        yd, xd = np.mgrid[0:D, 0:D].astype(np.float32)
        rr = np.hypot(xd - R, yd - R) / max(R, 1)
        halo = np.clip((rr - rng.uniform(0.7, 0.9)) / 0.15, 0, 1) * rng.uniform(15, 45)
        crema_px = (llb == 1)[:, :, None]
        lim = np.where(crema_px, lim + halo[:, :, None], lim)
    # a dark line where the liquid meets the wall
    circ = np.zeros((D, D), np.uint8)
    cv2.circle(circ, (int(R), int(R)), int(R), 255, -1, cv2.LINE_AA)
    x0, y0 = int(round(lcx - R)), int(round(lcy - R))
    xs0, ys0, xs1, ys1 = max(0, x0), max(0, y0), min(W, x0 + D), min(W, y0 + D)
    if xs1 <= xs0 or ys1 <= ys0:
        return None
    src = (slice(ys0 - y0, ys1 - y0), slice(xs0 - x0, xs1 - x0))
    dst = (slice(ys0, ys1), slice(xs0, xs1))
    a = (circ[src].astype(np.float32) / 255.0)[:, :, None]
    img[dst] = img[dst] * (1 - a) + lim[src] * a
    inside = circ[src] > 127
    lab_d = lab[dst]
    lab_d[inside] = np.maximum(llb[src][inside], 1)
    lab[dst] = lab_d
    if rng.uniform() < 0.5:
        cv2.circle(img, (int(lcx), int(lcy)), int(R), (20, 30, 45), 1, cv2.LINE_AA)
    # occluders: a spoon, a hand over the rim (label 0 wherever they cover)
    if rng.uniform() < 0.25:
        ang = rng.uniform(0, 2 * math.pi)
        p0 = (int(cx + math.cos(ang) * rim * 1.05), int(cy + math.sin(ang) * rim * 1.05))
        p1 = (int(p0[0] + math.cos(ang + 0.4) * R * 1.2), int(p0[1] + math.sin(ang + 0.4) * R * 1.2))
        g = rng.uniform(150, 230)
        cv2.line(img, p0, p1, (g, g, g), max(2, int(R * 0.08)), cv2.LINE_AA)
        cv2.ellipse(img, p0, (int(R * 0.25), int(R * 0.14)), math.degrees(ang), 0, 360, (g, g, g), -1, cv2.LINE_AA)
    if rng.uniform() < 0.2:
        ang = rng.uniform(0, 2 * math.pi)
        hc = (cx + math.cos(ang) * rim * 1.25, cy + math.sin(ang) * rim * 1.25)
        pts = []
        for k in range(12):
            t = ang + math.pi + (k - 5.5) * 0.12
            rr = R * rng.uniform(0.35, 0.6)
            pts.append((hc[0] + math.cos(t) * rr * (1.6 if k in (5, 6) else 1.0),
                        hc[1] + math.sin(t) * rr * (1.6 if k in (5, 6) else 1.0)))
        pts = np.array(pts + [(hc[0] + math.cos(ang) * R, hc[1] + math.sin(ang) * R)], np.int32)
        skin = np.array([rng.uniform(90, 190), rng.uniform(120, 200), rng.uniform(160, 240)])
        hm = np.zeros((W, W), np.uint8)
        cv2.fillPoly(hm, [pts], 255, cv2.LINE_AA)
        a = (hm.astype(np.float32) / 255.0)[:, :, None]
        img = img * (1 - a) + shaded(skin, hc[0], hc[1], R) * a
        lab[hm > 127] = 0
    # the camera: an oblique view squashes the cup into an ellipse
    tilt = rng.uniform(0.62, 1.0) if rng.uniform() < 0.6 else 1.0
    rot = rng.uniform(0, 360)
    c0 = (W / 2.0, W / 2.0)
    A = cv2.getRotationMatrix2D(c0, rot, 1.0)
    A3 = np.vstack([A, [0, 0, 1]])
    S = np.array([[1, 0, 0], [0, tilt, c0[1] * (1 - tilt)], [0, 0, 1]], np.float64)
    k = W * rng.uniform(0.0, 0.06)
    src4 = np.float32([[0, 0], [W, 0], [W, W], [0, W]])
    P = cv2.getPerspectiveTransform(src4, (src4 + rng.uniform(-k, k, (4, 2))).astype(np.float32))
    zoom = rng.uniform(1.15, 1.55)
    crop = np.array([[zoom * size / W, 0, size / 2 - zoom * size / 2], [0, zoom * size / W, size / 2 - zoom * size / 2],
                     [0, 0, 1]], np.float64)
    H = crop @ P @ np.linalg.inv(A3) @ S @ A3
    fill = tuple(float(v) for v in img[int(rng.integers(W)), int(rng.integers(W))])
    out = cv2.warpPerspective(np.clip(img, 0, 255).astype(np.uint8), H, (size, size),
                              flags=cv2.INTER_AREA if zoom * size / W < 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    olab = cv2.warpPerspective(lab, H, (size, size), flags=cv2.INTER_NEAREST, borderValue=0)
    del fill
    # stock-photo band, letterbox bars
    if rng.uniform() < 0.12:
        h = int(size * rng.uniform(0.06, 0.12))
        v = 255 if rng.uniform() < 0.6 else int(rng.uniform(20, 120))
        out[size - h:] = v
        olab[size - h:] = 0
        cv2.putText(out, "stock photo 123456", (int(size * 0.3), size - h // 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3, (120, 120, 120), 1, cv2.LINE_AA)
    if rng.uniform() < 0.25:
        b = int(size * rng.uniform(0.05, 0.2))
        if rng.uniform() < 0.5:
            out[:b], out[size - b:], olab[:b], olab[size - b:] = 0, 0, 0, 0
        else:
            out[:, :b], out[:, size - b:], olab[:, :b], olab[:, size - b:] = 0, 0, 0, 0
    # photometrics
    f = out.astype(np.float32)
    f *= rng.uniform(0.85, 1.15, 3)[None, None, :]
    f = (f - f.mean()) * rng.uniform(0.75, 1.25) + f.mean() + rng.uniform(-25, 25)
    if rng.uniform() < 0.3:
        f = 255.0 * (np.clip(f, 0, 255) / 255.0) ** rng.uniform(0.7, 1.4)
    if rng.uniform() < 0.3:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 1.3))
    f += rng.normal(0, rng.uniform(0.5, 4.0), f.shape)
    out = np.clip(f, 0, 255).astype(np.uint8)
    if rng.uniform() < 0.5:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(50, 92))])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out, olab


def _scene_worker(args):
    out, idx, seed, mix = args
    rng = np.random.default_rng(seed)
    pool = real_background_pool()
    for _ in range(8):
        u = rng.uniform()
        if u < mix[0]:
            c = content_procedural(rng)
        elif u < mix[0] + mix[1]:
            c = content_physics(rng)
        else:
            c = content_route(rng) or content_procedural(rng)
        res = compose_scene(c[0], c[1], rng, SCENE_SIZE, pool)
        if res is not None and (res[1] >= 1).mean() > 0.02:
            img, lab = res
            cv2.imwrite(str(Path(out) / "images" / f"{idx:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
            cv2.imwrite(str(Path(out) / "masks" / f"{idx:05d}.png"), lab)
            return idx
    return None


def generate_seg_dataset(out: str = "data/seg_synth", n: int = 4000, seed: int = 31,
                         workers: int = 8, mix=(0.35, 0.3, 0.35)) -> int:
    """Write ``n`` composite scenes (images/*.jpg + masks/*.png, 0/1/2)."""
    outp = Path(out)
    for sub in ("images", "masks"):
        (outp / sub).mkdir(parents=True, exist_ok=True)
        for stale in (outp / sub).glob("*.*"):
            stale.unlink()
    seeds = np.random.SeedSequence(seed).generate_state(n)
    jobs = [(str(outp), i, int(s), tuple(mix)) for i, s in enumerate(seeds)]
    done = 0
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            for k, r in enumerate(pool.imap_unordered(_scene_worker, jobs, chunksize=8), 1):
                done += r is not None
                if k % 500 == 0:
                    print(f"  {k}/{n} scenes", flush=True)
    else:
        done = sum(_scene_worker(j) is not None for j in jobs)
    print(f"Wrote {done} segmentation scenes to {outp}")
    return done


def main():
    ap = argparse.ArgumentParser(description="Composite training scenes for the foam segmenter.")
    ap.add_argument("--out", default="data/seg_synth")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    generate_seg_dataset(args.out, args.n, args.seed, args.workers)


if __name__ == "__main__":
    main()
