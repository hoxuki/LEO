"""
coach.py — classical-CV latte art grader (no ML dependencies).

Pipeline: blur gate → cup detection (Hough) → foam segmentation (Otsu,
k-means fallback) → eight metrics weighted into an overall
(see ``LatteArtCoach.WEIGHTS``). ``analyze_canvas_direct`` additionally
grades a pre-pour espresso canvas.

The expensive first half (resize, grey, focus, cup, LAB, foam) is one
``segment`` call that returns a ``Segmentation``; grading and the pour
reverse-engineer (``latte_coach.reverse``) both consume it, so a photo is
segmented once however many views of it the app builds.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from latte_coach.cvkit import K3, K5, K9, find_cup, sharpness


def working_image(image: np.ndarray, width: int = 800) -> np.ndarray:
    """The photo at the grader's working width (bilinear, as the grader
    always resized). A frame already at ``width`` comes back unchanged (as
    a copy), so a caller that pre-shrinks with this function (the video
    coach's final-frame window) grades exactly what a full-size frame
    would.

    INTER_AREA was tried for shrinking and reverted: on 21 real photos of
    1600 px and more it moved the grade further from the native-size grade
    than bilinear did (mean 1.3-1.7 points against 0.6-1.1, up to 21), cut
    the CV foam IoU on the hand-drawn masks (0.578 -> 0.557), and roughly
    halved the focus score, so the blur gate (calibrated on bilinear)
    asked real pours for a retake."""
    h, w = image.shape[:2]
    scale = width / w
    return cv2.resize(image, (width, int(h * scale)), interpolation=cv2.INTER_LINEAR)


@dataclass
class Segmentation:
    """Everything the metrics need, computed once per photo. ``error`` is
    set (and the masks empty) when the photo cannot be graded."""
    image: np.ndarray                       # BGR, resized to target width
    gray: np.ndarray
    focus: float
    lab: Optional[np.ndarray] = None
    l_channel: Optional[np.ndarray] = None
    cup_mask: Optional[np.ndarray] = None
    cup_center: Optional[Tuple[int, int]] = None
    cup_radius: int = 0
    foam_mask: Optional[np.ndarray] = None
    error: Optional[str] = None
    retake: bool = False
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> bool:
        return self.error is None

    def _memo(self, key: str, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    @property
    def l_masked(self) -> np.ndarray:
        return self._memo("l_masked", lambda: cv2.bitwise_and(
            self.l_channel, self.l_channel, mask=self.cup_mask))

    @property
    def crema_mask(self) -> np.ndarray:
        return self._memo("crema_mask", lambda: cv2.bitwise_and(
            self.cup_mask, cv2.bitwise_not(self.foam_mask)))

    @property
    def cup_area(self) -> int:
        return self._memo("cup_area", lambda: max(int(np.sum(self.cup_mask > 0)), 1))

    @property
    def foam_area(self) -> int:
        return self._memo("foam_area", lambda: int(np.sum(self.foam_mask > 0)))

    @property
    def error_dict(self) -> Dict:
        out = {"error": self.error}
        if self.retake:
            out["retake"] = True
        return out


class LatteArtCoach:

    # Quality metrics — weights sum to 1.0 and drive the overall score.
    # The choice of metrics and their weights are LEO's own, not a competition's.
    # "difficulty" is reported separately: an easy design is not a defect.
    WEIGHTS: Dict[str, float] = {
        "contrast":         0.18,
        "definition":       0.19,
        "symmetry":         0.15,
        "centering":        0.10,
        "surface_coverage": 0.07,
        "texture":          0.13,
        "sheen":            0.06,
        "crema_quality":    0.12,
    }

    # Tuning constants ------------------------------------------------------
    _CONTRAST_REF       = 100.0   # LAB-L delta mapping to 100 pts
    _CENTERING_ZERO_AT  = 0.55    # offset (fraction of radius) where score = 0
    _COVERAGE_IDEAL     = 0.65
    _BLUR_THRESHOLD     = 15.0    # Laplacian variance below this = retake
    _MIN_SIDE           = 120     # px: a smaller photo is a thumbnail (real pours start at 168)
    _GRADIENT_REF       = 45.0    # mean boundary gradient mapping to 100 pts
    _SHEEN_REF          = 35.0    # foam L 98th-50th pct lift mapping to 100 pts
    # -----------------------------------------------------------------------

    def __init__(self, target_width: int = 800):
        self.target_width = target_width

    # ------------------------------------------------------------------ API
    def analyze_photo(self, image_path: str) -> Dict:
        image = cv2.imread(image_path)
        if image is None:
            return {"error": "Could not load image"}
        return self.analyze_photo_direct(image)

    def analyze_photo_direct(self, image: np.ndarray,
                             segmentation: Optional[Segmentation] = None) -> Dict:
        """Grade a photo. Pass a ``Segmentation`` from ``segment`` to skip
        the (already done) segmentation."""
        seg = segmentation if segmentation is not None else self.segment(image)
        if not seg.ok:
            return seg.error_dict
        return self._extract_features(seg)

    def analyze_canvas_direct(self, image: np.ndarray) -> Dict:
        """Pre-pour espresso check: grade only the crema canvas and say
        whether it's worth pouring art onto. Verdicts: pour / ok / repull."""
        seg = self.segment(image, foam=False)
        if not seg.ok:
            if seg.retake:
                small = seg.focus == 0.0 and (seg.error or "").startswith("This photo is too small")
                return {"error": seg.error if small else
                        "Image is too blurry to judge the crema — retake with the camera held still.",
                        "retake": True}
            return {"error": "Could not detect the cup rim. Shoot top-down "
                             "with even lighting."}
        # Whole cup surface is crema before the pour (empty foam mask).
        crema = self._analyze_crema_quality(None, seg.cup_mask, lab=seg.lab,
                                            crema_mask=seg.cup_mask)
        if crema >= 70:
            verdict, advice = "pour", ("Rich, even canvas — pour now, while "
                                       "it stays that way (within ~30 s).")
        elif crema >= 50:
            verdict, advice = "ok", ("Workable but not ideal — pour promptly; "
                                     "expect slightly softer contrast.")
        else:
            verdict, advice = "repull", ("Pale, grey, or patchy crema — the "
                                         "art will wash out. Re-dial the "
                                         "grind and pull a fresh shot.")
        return {"crema_quality": crema, "verdict": verdict, "advice": advice}

    # ------------------------------------------------------------- pipeline
    def segment(self, image: np.ndarray, foam: bool = True) -> Segmentation:
        """Resize, blur-gate, find the cup, convert to LAB and segment the
        foam — once. ``foam=False`` leaves the foam mask empty (the whole
        cup is crema, as before a pour)."""
        if image is None or image.size == 0:
            return Segmentation(image=np.zeros((1, 1, 3), np.uint8),
                                gray=np.zeros((1, 1), np.uint8), focus=0.0,
                                error="Invalid image data")
        h0, w0 = image.shape[:2]
        if min(h0, w0) < self._MIN_SIDE:
            # a thumbnail blown up to the working width reads as "blurry";
            # say what is actually wrong
            seg = Segmentation(image=np.zeros((1, 1, 3), np.uint8),
                               gray=np.zeros((1, 1), np.uint8), focus=0.0)
            seg.error = (f"This photo is too small ({w0}×{h0} px) to judge the foam. "
                         "Upload one at least 400 px wide, taken from directly above the cup.")
            seg.retake = True
            return seg
        resized = working_image(image, self.target_width)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        focus = sharpness(gray)
        seg = Segmentation(image=resized, gray=gray, focus=focus)
        if focus < self._BLUR_THRESHOLD:
            seg.error = (
                "This photo is too blurry to judge the foam's texture and "
                "contrast. Please retake: hold the camera still, directly "
                "above the cup, with even lighting."
            )
            seg.retake = True
            return seg
        try:
            cup = find_cup(gray, shave=0.90)          # shave the lip
        except cv2.error:                             # absurd aspect ratios
            cup = None
        if cup is None:
            seg.error = ("Could not confidently detect the cup rim. "
                         "Try a top-down shot with even lighting and a plain background.")
            return seg
        x, y, r = cup
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (x, y), r, 255, -1)
        seg.cup_mask, seg.cup_center, seg.cup_radius = mask, (x, y), r
        seg.lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        seg.l_channel = seg.lab[:, :, 0]
        seg.foam_mask = (self._segment_foam(seg.l_channel, mask, seg.l_masked)
                         if foam else np.zeros_like(mask))
        return seg

    # --------------------------------------------------------- segmentation
    def _segment_foam(self, l_channel, mask, l_masked=None):
        """Otsu first; k-means fallback when the split is degenerate."""
        if l_masked is None:
            l_masked = cv2.bitwise_and(l_channel, l_channel, mask=mask)
        _, foam = cv2.threshold(l_masked, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        foam = cv2.bitwise_and(foam, mask)

        cup_area = max(np.sum(mask > 0), 1)
        frac = np.sum(foam > 0) / cup_area
        # Degenerate Otsu split (almost-all or almost-none) → washed-out pour
        if frac < 0.03 or frac > 0.97:
            px = l_channel[mask > 0].reshape(-1, 1).astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                        20, 1.0)
            # k-means++ seeds from OpenCV's global RNG: pin it so the same
            # photo always segments the same way (the grade must be
            # repeatable, and tests compare structures across calls)
            cv2.setRNGSeed(0)
            _, labels, centers = cv2.kmeans(px, 2, None, criteria, 3,
                                            cv2.KMEANS_PP_CENTERS)
            bright = int(np.argmax(centers.ravel()))
            foam = np.zeros_like(mask)
            foam[mask > 0] = np.where(labels.ravel() == bright, 255, 0)

        foam = cv2.morphologyEx(foam, cv2.MORPH_OPEN, K5)
        foam = cv2.morphologyEx(foam, cv2.MORPH_CLOSE, K5)
        return foam

    # ------------------------------------------------------------- features
    def _extract_features(self, seg: Segmentation) -> Dict:
        l_channel, foam_mask, mask = seg.l_channel, seg.foam_mask, seg.cup_mask
        contrast   = self._analyze_contrast(seg.l_masked, foam_mask, mask,
                                            crema_mask=seg.crema_mask)
        definition = self._analyze_definition(l_channel, foam_mask, seg.foam_area)
        symmetry   = self._analyze_symmetry_pca(foam_mask, seg.cup_center, seg.cup_radius)
        centering  = self._analyze_centering(foam_mask, seg.cup_center, seg.cup_radius)
        coverage   = self._analyze_surface_coverage(seg.foam_area, seg.cup_area)
        texture    = self._analyze_texture(l_channel, foam_mask)
        sheen      = self._analyze_sheen(l_channel, foam_mask)
        crema      = self._analyze_crema_quality(None, mask, lab=seg.lab,
                                                 crema_mask=seg.crema_mask)
        difficulty = self._analyze_difficulty(foam_mask)

        overall = round(sum([
            contrast   * self.WEIGHTS["contrast"],
            definition * self.WEIGHTS["definition"],
            symmetry   * self.WEIGHTS["symmetry"],
            centering  * self.WEIGHTS["centering"],
            coverage   * self.WEIGHTS["surface_coverage"],
            texture    * self.WEIGHTS["texture"],
            sheen      * self.WEIGHTS["sheen"],
            crema      * self.WEIGHTS["crema_quality"],
        ]), 1)

        return {
            "contrast_score":   contrast,
            "definition":       definition,
            "symmetry":         symmetry,
            "centering":        centering,
            "surface_coverage": coverage,
            "texture":          texture,
            "sheen":            sheen,
            "crema_quality":    crema,
            "difficulty":       difficulty,   # informational, not in overall
            "overall":          overall,
        }

    # ----------------------------------------------------------- contrast
    def _analyze_contrast(self, l_masked, foam_mask, cup_mask,
                          crema_mask=None) -> float:
        """``crema_mask`` (cup minus foam) is passed by the grader from its
        Segmentation; other callers give the cup mask and it is derived."""
        if crema_mask is None:
            crema_mask = cv2.bitwise_and(cup_mask, cv2.bitwise_not(foam_mask))
        foam_px, crema_px = l_masked[foam_mask > 0], l_masked[crema_mask > 0]
        if len(foam_px) == 0 or len(crema_px) == 0:
            return 0.0
        delta = abs(float(np.mean(foam_px)) - float(np.mean(crema_px)))
        base = min(100.0, delta / self._CONTRAST_REF * 100.0)
        brightness_factor = min(1.0, float(np.mean(foam_px)) / 210.0)
        return round(base * (0.65 + 0.35 * brightness_factor), 1)

    # ---------------------------------------------------------- definition
    def _analyze_definition(self, l_channel, foam_mask,
                            foam_area: Optional[int] = None) -> float:
        """
        Mean gradient magnitude along the foam–crema boundary, discounted
        by extreme boundary raggedness (perimeter²/area complexity).
        """
        if (foam_area if foam_area is not None else np.sum(foam_mask > 0)) == 0:
            return 0.0
        boundary = cv2.dilate(foam_mask, K5) - cv2.erode(foam_mask, K5)
        b = boundary > 0
        if not b.any():
            return 0.0
        gx = cv2.Sobel(l_channel, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(l_channel, cv2.CV_64F, 0, 1, ksize=3)
        bpx = np.sqrt(gx[b] ** 2 + gy[b] ** 2)      # only the boundary pixels
        sharp = min(1.0, float(np.mean(bpx)) / self._GRADIENT_REF)

        # Raggedness penalty: compare contour perimeter to the perimeter of
        # a circle of equal area, per connected component (capped).
        contours, _ = cv2.findContours(foam_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            return 0.0
        big = max(contours, key=cv2.contourArea)
        area = max(cv2.contourArea(big), 1.0)
        perim = cv2.arcLength(big, True)
        # circularity-style complexity: 1.0 = circle, larger = ragged.
        complexity = perim / (2.0 * np.sqrt(np.pi * area))
        # Patterns like rosettas are legitimately complex; only punish
        # extreme raggedness (complexity > 3).
        ragged_penalty = 1.0 if complexity <= 3.0 else max(
            0.5, 1.0 - 0.15 * (complexity - 3.0))

        return round(100.0 * sharp * ragged_penalty, 1)

    # ------------------------------------------------------------ symmetry
    @staticmethod
    def principal_rotation(mask) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The mask rotated so its principal axis is vertical, plus the
        centroid it was rotated about. None when there is too little foam.
        Shared by the symmetry metric and the reverse-engineer's banding."""
        ys, xs = np.nonzero(mask)
        if xs.size < 50:
            return None
        pts = np.column_stack([xs, ys]).astype(np.float32)
        mean = pts.mean(axis=0)
        cov = np.cov((pts - mean).T)
        evals, evecs = np.linalg.eigh(cov)
        principal = evecs[:, np.argmax(evals)]       # long axis of pattern
        angle = np.degrees(np.arctan2(principal[1], principal[0]))
        h, w = mask.shape
        M = cv2.getRotationMatrix2D(tuple(mean), angle - 90.0, 1.0)
        return cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST), mean

    def _analyze_symmetry_pca(self, foam_mask, cup_center, cup_radius,
                              rotated: Optional[np.ndarray] = None) -> float:
        """
        Bilateral symmetry about the pattern's own principal axis: rotate it
        vertical, Dice-score the left–right flip.
        """
        if rotated is None:
            rot = self.principal_rotation(foam_mask)
            if rot is None:
                return 0.0
            rotated = rot[0]
        h, w = foam_mask.shape
        # crop to the pattern's bounding box, centred on the centroid x
        ys2, xs2 = np.nonzero(rotated)
        if xs2.size == 0:
            return 0.0
        cx = int(np.round(xs2.mean()))
        half = max(cx - xs2.min(), xs2.max() - cx) + 1
        x1, x2 = max(0, cx - half), min(w, cx + half + 1)
        roi = rotated[ys2.min():ys2.max() + 1, x1:x2]
        # pad so the centroid column is the exact middle
        pad_r = (cx + half + 1) - x2 if (cx + half + 1) > w else 0
        if (cx - half) < 0 or pad_r:
            roi = cv2.copyMakeBorder(roi, 0, 0, int(abs(min(0, cx - half))),
                                     int(pad_r), cv2.BORDER_CONSTANT, value=0)

        flipped = cv2.flip(roi, 1)
        inter = np.sum((roi > 0) & (flipped > 0))
        union = np.sum(roi > 0) + np.sum(flipped > 0)
        dice = 2.0 * inter / (union + 1e-6)
        return round(min(100.0, dice * 100.0), 1)

    # ----------------------------------------------------------- centering
    def _analyze_centering(self, foam_mask, cup_center, cup_radius) -> float:
        m = cv2.moments(foam_mask)
        if m["m00"] == 0:
            return 0.0
        c = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
        offset = np.linalg.norm(c - np.array(cup_center)) / max(cup_radius, 1)
        return round(max(0.0, 100.0 *
                         (1.0 - (offset / self._CENTERING_ZERO_AT) ** 1.8)), 1)

    # ------------------------------------------------------------ coverage
    def _analyze_surface_coverage(self, foam_area, cup_area) -> float:
        """``foam_area``/``cup_area`` may be pixel counts or masks."""
        if isinstance(foam_area, np.ndarray):
            foam_area = np.sum(foam_area > 0)
        if isinstance(cup_area, np.ndarray):
            cup_area = np.sum(cup_area > 0)
        ratio = foam_area / max(cup_area, 1)
        ideal = self._COVERAGE_IDEAL
        if ratio <= ideal:
            score = ratio / ideal * 100.0
        else:
            excess = (ratio - ideal) / (1.0 - ideal)
            score = 100.0 * (1.0 - excess * 0.65)
        return round(max(0.0, min(100.0, score)), 1)

    # ------------------------------------------------------------- texture
    def _analyze_texture(self, l_channel, foam_mask) -> float:
        """
        Microfoam quality, judged on the *bright foam* only (an Otsu split
        keeps the pattern's own crema features — notches, leaf gaps — from
        being punished as defects). Two penalties: small dark blobs within
        the bright foam (bubbles; blobs >1% of the foam are pattern, not
        bubbles) and high local variance of L (mottled/stiff milk).
        """
        interior = cv2.erode(foam_mask, K9)
        if np.sum(interior > 0) < 500:   # not enough foam interior to judge
            return 50.0                  # neutral, don't punish tiny patterns

        # Split interior into bright foam vs dark pattern/crema.
        thr, _ = cv2.threshold(l_channel[interior > 0], 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = (interior > 0) & (l_channel >= thr)
        nb = int(np.sum(bright))
        if nb < 500:                     # almost no bright foam (dark pour)
            return 50.0

        # -- bubble blobs (small dark spots within bright foam)
        blur = cv2.medianBlur(l_channel, 5)
        dark = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                     cv2.THRESH_BINARY_INV, 21, 6)
        dark = cv2.bitwise_and(dark, bright.astype(np.uint8) * 255)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, K3)
        num, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        max_blob = 0.01 * nb             # bigger than 1% of foam → not a bubble
        bubble_area = sum(stats[i, cv2.CC_STAT_AREA] for i in range(1, num)
                          if stats[i, cv2.CC_STAT_AREA] <= max_blob)
        bubble_penalty = min(55.0, bubble_area / nb * 900.0)

        # -- mottle (local std of L across bright foam)
        lf = l_channel.astype(np.float32)
        mean = cv2.blur(lf, (15, 15))
        sq = cv2.blur(lf * lf, (15, 15))
        local_std = np.sqrt(np.maximum(sq - mean * mean, 0))
        mottle = float(np.mean(local_std[bright]))  # smooth foam ≲ 5
        mottle_penalty = min(35.0, max(0.0, (mottle - 5.0) * 3.5))

        return round(max(0.0, 100.0 - bubble_penalty - mottle_penalty), 1)

    # --------------------------------------------------------------- sheen
    def _analyze_sheen(self, l_channel, foam_mask) -> float:
        """
        Glossiness proxy: specular lift of the foam (98th − 50th percentile
        of L). The most lighting-dependent metric, hence its low weight.
        """
        px = l_channel[foam_mask > 0]
        if px.size < 200:
            return 50.0
        lift = float(np.percentile(px, 98) - np.percentile(px, 50))
        return round(min(100.0, lift / self._SHEEN_REF * 100.0), 1)

    # ------------------------------------------------------- crema quality
    def _analyze_crema_quality(self, image, cup_mask, foam_mask=None, *,
                               lab=None, crema_mask=None) -> float:
        """
        Crema colour of the exposed coffee surface, from LAB a*/b*: warmth
        (even hazelnut scores high) and uniformity (patchy/tiger-striped
        crema scores low). The grader passes its Segmentation's ``lab`` and
        ``crema_mask``; other callers pass the BGR image, the cup mask and
        the foam mask and both are derived.
        """
        if lab is None:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        if crema_mask is None:
            crema_mask = (cv2.bitwise_and(cup_mask, cv2.bitwise_not(foam_mask))
                          if foam_mask is not None else cup_mask)
        sel = crema_mask > 0
        a = lab[:, :, 1][sel].astype(np.float32)
        b = lab[:, :, 2][sel].astype(np.float32)
        if a.size < 200:
            return 50.0
        warmth = (np.clip((float(np.mean(a)) - 128) / 18.0, 0, 1) * 0.5 +
                  np.clip((float(np.mean(b)) - 128) / 40.0, 0, 1) * 0.5)
        spread = float(np.sqrt(np.std(a) ** 2 + np.std(b) ** 2))
        uniformity = float(np.clip(1.0 - (spread - 6.0) / 24.0, 0, 1))
        return round(100.0 * (0.45 * warmth + 0.55 * uniformity), 1)

    # ---------------------------------------------------------- difficulty
    def _analyze_difficulty(self, foam_mask) -> float:
        """
        Degree of difficulty (informational — never folded into overall, so
        simple patterns aren't marked down): deep convexity defects of the
        main contour count distinct elements (rosetta lobes, tulip tiers).
        """
        cnts, _ = cv2.findContours(foam_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return 0.0
        big = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(big) < 100 or len(big) < 5:
            return 0.0
        deep = _deep_defects(big, threshold=8.0)
        return round(min(100.0, deep * 12.0), 1)


def _deep_defects(contour, threshold: float) -> int:
    """Count convexity defects deeper than ``threshold`` pixels. Tolerates
    every shape OpenCV builds return for degenerate contours: None, an
    empty array, or a flat (N, 4) array instead of (N, 1, 4)."""
    try:
        hull = cv2.convexHull(contour, returnPoints=False)
        if hull is None or len(hull) < 3:
            return 0
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:
        return 0
    if defects is None or defects.size == 0:
        return 0
    depths = np.asarray(defects).reshape(-1, 4)[:, 3] / 256.0
    return int(np.sum(depths > threshold))


# ------------------------------------------------------------------- CLI
if __name__ == "__main__":
    coach = LatteArtCoach()
    path = sys.argv[1] if len(sys.argv) > 1 else "data/samples/heart_stock.png"
    print(json.dumps(coach.analyze_photo(path), indent=2))
