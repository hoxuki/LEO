"""
build_benchmark_masks.py — rebuild the 30 hand-guided 3-class masks of the
real benchmark (``data/benchmark/masks/<id>.png``: 0 outside the liquid,
1 crema, 2 foam) from ``latte_coach/model/benchmarks/real_masks.json``.

Each record is what the annotator decided by eye, per photo, looking at
review overlays: the liquid surface's ellipse (normalised image
coordinates; ``no_snap`` when the traced ellipse is used as is, otherwise
it is snapped to the strongest crema -> rim edge within +-12% along 120
rays and robustly refitted), a foam threshold offset on a whiteness
channel (L - 0.6 x chroma, Otsu inside the liquid, then the annotator's
offset), and optional polygons forced to crema or foam. Neither the CV
grader's Hough/Otsu nor any network is involved, so the masks can judge
both.

    python scripts/build_benchmark_masks.py            # writes data/benchmark/masks
    python scripts/build_benchmark_masks.py --overlays # also review sheets
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = ROOT / "latte_coach" / "model" / "benchmarks" / "real_masks.json"
OUT = ROOT / "data" / "benchmark" / "masks"
POURS = ROOT / "data" / "pours" / "images"


def snap(img, cx, cy, ax, ay, ang, search=0.12, n_rays=120):
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    L = cv2.GaussianBlur(L, (0, 0), 1.5)
    h, w = L.shape
    pts = []
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    for t in np.linspace(0, 2 * np.pi, n_rays, endpoint=False):
        ex, ey = ax * np.cos(t), ay * np.sin(t)
        px, py = cx + ex * ca - ey * sa, cy + ex * sa + ey * ca
        dx, dy = px - cx, py - cy
        rs = np.linspace(1 - search, 1 + search, 60)
        xs, ys = cx + dx * rs, cy + dy * rs
        ok = (xs >= 1) & (xs < w - 2) & (ys >= 1) & (ys < h - 2)
        if ok.sum() < 10:
            continue
        vals = cv2.remap(L, xs[ok].astype(np.float32)[None], ys[ok].astype(np.float32)[None],
                         cv2.INTER_LINEAR)[0]
        g = np.diff(vals)
        k = int(np.argmax(g))
        if g[k] < 4:
            continue
        pts.append((xs[ok][k], ys[ok][k]))
    pts = np.array(pts, np.float32)
    if len(pts) < 12:
        return (cx, cy, ax, ay, ang)
    e = cv2.fitEllipse(pts)
    for _ in range(3):
        (ex, ey), (ea, eb), eang = e
        c, s = np.cos(np.radians(eang)), np.sin(np.radians(eang))
        d = pts - np.array([ex, ey])
        u = (d[:, 0] * c + d[:, 1] * s) / (ea / 2)
        v = (-d[:, 0] * s + d[:, 1] * c) / (eb / 2)
        res = np.abs(np.sqrt(u * u + v * v) - 1)
        keep = res < max(2.5 * np.median(res), 0.02)
        if keep.sum() < 12:
            break
        pts = pts[keep]
        e = cv2.fitEllipse(pts)
    (ex, ey), (ea, eb), eang = e
    return (ex, ey, ea / 2, eb / 2, eang)


def build(img, a: dict) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy, ax, ay, ang = a["ell"]
    px = (cx * w, cy * h, ax * w, ay * h, ang)
    ecx, ecy, eax, eay, eang = px if a.get("no_snap") else snap(img, *px)
    shrink = a.get("shrink", 0.985)
    cup = np.zeros((h, w), np.uint8)
    cv2.ellipse(cup, (int(round(ecx)), int(round(ecy))),
                (int(round(eax * shrink)), int(round(eay * shrink))), eang, 0, 360, 255, -1)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    chroma = np.hypot(lab[:, :, 1].astype(np.float32) - 128, lab[:, :, 2].astype(np.float32) - 128)
    white = cv2.GaussianBlur(lab[:, :, 0].astype(np.float32) - 0.6 * chroma, (0, 0), 1.0)
    vals = white[cup > 0]
    lo, hi = np.percentile(vals, 1), np.percentile(vals, 99)
    v8 = np.clip((vals - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(v8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = lo + (t / 255.0 + a.get("thr", 0.0)) * (hi - lo)
    foam = ((white > thr) & (cup > 0)).astype(np.uint8) * 255
    k = max(1, int(round(min(h, w) * 0.004)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    foam = cv2.morphologyEx(cv2.morphologyEx(foam, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)
    n, cc, st, _ = cv2.connectedComponentsWithStats(foam)
    area = max(int((cup > 0).sum()), 1)
    for j in range(1, n):
        if st[j, cv2.CC_STAT_AREA] < a.get("min_blob", 0.002) * area:
            foam[cc == j] = 0
    for key, val in (("foam", 255), ("crema", 0)):
        for poly in a.get(key, ()):
            p = (np.array(poly, np.float32) * [w, h]).astype(np.int32)
            m = np.zeros_like(foam)
            cv2.fillPoly(m, [p], 255)
            foam[(m > 0) & ((cup > 0) if val else True)] = val
    label = np.zeros((h, w), np.uint8)
    label[cup > 0] = 1
    label[(foam > 0) & (cup > 0)] = 2
    return label


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--overlays", action="store_true")
    args = ap.parse_args()
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for pid, a in spec.items():
        img = cv2.imread(str(POURS / f"{pid}.jpg"))
        if img is None:
            print(f"  {pid}: photo missing (rebuild data/pours first)")
            continue
        label = build(img, a)
        cv2.imwrite(str(OUT / f"{pid}.png"), label)
        if args.overlays:
            ov = img.copy()
            for cls, col in ((1, (0, 255, 0)), (2, (0, 0, 255))):
                cnts, _ = cv2.findContours((label >= cls).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(ov, cnts, -1, col, 2)
            cv2.imwrite(str(OUT / f"{pid}_overlay.jpg"), ov)
        n += 1
    print(f"{n} benchmark masks -> {OUT}")


if __name__ == "__main__":
    main()
