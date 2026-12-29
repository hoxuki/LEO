"""
spout.py — the Spout Trainer: track the pitcher spout with a phone camera
and choreograph it along the ideal pour path for any design.

Learning a new pattern is mostly learning where the spout goes, when, and
how it moves — and that can be drilled with an empty pitcher over an empty
cup, no milk wasted. This module:

  * tracks the spout tip per frame — a small coloured marker taped to the
    spout (robust on any phone, calibratable from the camera) or, as an
    experimental fallback, the bare steel pitcher entering the frame;
  * turns a design into a spout choreography: timed steps built from the
    same pour primitives the reverse-engineer uses (integrate, flood drop,
    pushed drop, wiggle, drawn line, pull-through, dot) plus the flow stops
    and lifts between them — from the pro corpus, hand-tuned for the
    library designs, composed by RouteNet or by the primitive grammar for
    any other name (``resolve_route`` walks that ladder exactly once);
  * runs a drill: a ghost spout leads along each step's path at the chosen
    tempo (each step first waits for you to reach its start dot), scores
    how closely your spout follows, and renders the HUD — live over WebRTC
    or burned into an uploaded clip; a trace made on the phone screen by
    the rhythm-game component is replayed through the same step machine;
  * summarises the drill: per-step fidelity, the wiggle's rate against the
    route's own target and its rhythm steadiness, leaves laid down, hold
    drift, tracking coverage, a your-path-vs-ideal trace image, and tips.

Coordinates follow video.py: cup units (x right, y down, origin at the cup
centre, 1.0 = cup radius). The camera looks down with the handle toward
the barista, so the far side of the cup is negative y (top of frame).
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from latte_coach import cvkit
from latte_coach.cvkit import (
    AMBER, BLUE, GHOST, GHOST_DIM, GREEN, K3, K5, PROCESS_WIDTH, SAMPLE_FPS,
    TARGET, CupTracker, Layer,
)
from latte_coach.oscillation import (
    analyze_oscillation, rate_verdict, steadiness_label, target_hz_for,
)
from latte_coach.reverse import compose_walkthrough
from latte_coach.tutorials import TUTORIALS, resolve_design, search_tutorials

Point = Tuple[float, float]

# Drill tolerances (fractions of cup radius) and timing.
PATH_TOL = 0.14          # spout within this of the ghost = "on path"
GATE_TOL = 0.18          # how close to a step's start dot before it begins
GATE_MAX_WAIT = 5.0      # seconds a step waits for the spout before starting anyway
HOLD_DRIFT_MAX = 0.08    # std of position during a hold above this = drifted
TRACK_MIN = 0.5          # tracked fraction below this caps a step's fidelity
TOUCH_FRAME = 640        # virtual square canvas for traces made on the phone screen
_FIDELITY_FREE = 0.06    # mean error up to this scores 100
_FIDELITY_SPAN = 0.40    # ... and fidelity falls to 0 over this much more
_RHYTHM_MIN = 45.0       # steadiness below this = "uneven rhythm"
_LEAVES_MIN = 0.6        # fewer reversals than this fraction of the design = bare stem

_USER = (110, 169, 200)     # caramel, BGR
_BREAKS = ("stop", "lift")


# ═══════════════════════════ spout tracking ═══════════════════════════════
# HSV ranges (OpenCV: H 0-179) for common tape colours. Pink/red wraps hue 0.
_PRESETS: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "blue tape":   [((95, 90, 70), (130, 255, 255))],
    "green tape":  [((40, 80, 60), (85, 255, 255))],
    "pink tape":   [((150, 80, 80), (179, 255, 255)), ((0, 80, 80), (8, 255, 255))],
    "orange tape": [((8, 110, 110), (25, 255, 255))],
}
MARKER_PRESETS = list(_PRESETS)
TRACK_MODES = ("marker", "pitcher")


@dataclass
class SpoutFix:
    x: int
    y: int
    confidence: float
    fresh: bool = True      # False when held over from a recent frame


class SpoutTracker:
    """Per-frame spout-tip locator with smoothing and short dropout hold.

    ``marker`` mode segments a coloured marker on the spout (preset tape
    colours, or ``calibrate`` from a patch of the camera image). ``pitcher``
    mode is marker-less: the largest bright, low-saturation blob touching a
    frame edge is taken as the steel pitcher and its point nearest the cup
    centre as the spout — experimental, lighting-dependent.
    """

    def __init__(self, mode: str = "marker", preset: str = "blue tape",
                 hold: float = 0.4):
        self.mode = mode if mode in TRACK_MODES else "marker"
        self.preset = preset if preset in _PRESETS else "blue tape"
        self.ranges = list(_PRESETS[self.preset])
        self._bounds = self._as_bounds(self.ranges)
        self.hold = hold
        self.calibrated = False
        self._smooth: Optional[Tuple[float, float]] = None
        self._last: Optional[SpoutFix] = None
        self._last_t = -10.0
        self._outlier = False

    @staticmethod
    def _as_bounds(ranges):
        return [(np.array(lo, np.uint8), np.array(hi, np.uint8)) for lo, hi in ranges]

    # ---------------------------------------------------------- calibration
    def calibrate(self, frame_bgr: np.ndarray,
                  box: Tuple[int, int, int, int]) -> bool:
        """Learn the marker colour from ``box`` = (x0, y0, x1, y1) pixels.
        Returns False (and keeps the old ranges) if the patch is too grey
        to track."""
        x0, y0, x1, y1 = box
        patch = frame_bgr[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
        # The marker is the most saturated thing in the box but need not be
        # the biggest (crema, skin and wood all outnumber a strip of tape):
        # find the hue clusters present, then keep the most saturated one
        # that is big enough to be a marker.
        cand = hsv[(hsv[:, 1] >= 40) & (hsv[:, 2] >= 40)]
        min_px = max(10, int(len(hsv) * 0.015))
        if len(cand) < min_px:
            return False
        hist = np.bincount(cand[:, 0], minlength=180)[:180].astype(float)
        idx = np.arange(180)
        best = None
        for _ in range(4):
            wrapped = np.concatenate([hist[-6:], hist, hist[:6]])
            smooth = np.convolve(wrapped, np.ones(13), mode="valid")
            h = int(np.argmax(smooth))
            if smooth[h] < min_px:
                break
            dh = np.abs(cand[:, 0] - h)
            cluster = cand[np.minimum(dh, 180 - dh) <= 12]
            if len(cluster) >= min_px:
                s_med = float(np.median(cluster[:, 1]))
                if best is None or s_med > best[0]:
                    best = (s_med, h, cluster)
            d = np.abs(idx - h)
            hist[np.minimum(d, 180 - d) <= 12] = 0.0
        if best is None:
            return False
        _, h, cluster = best
        s, v = (int(c) for c in np.median(cluster[:, 1:], axis=0))
        lo_h, hi_h = h - 10, h + 10
        s_lo, v_lo = max(35, s - 70), max(35, v - 90)
        if lo_h < 0:
            ranges = [((0, s_lo, v_lo), (hi_h, 255, 255)),
                      ((180 + lo_h, s_lo, v_lo), (179, 255, 255))]
        elif hi_h > 179:
            ranges = [((lo_h, s_lo, v_lo), (179, 255, 255)),
                      ((0, s_lo, v_lo), (hi_h - 180, 255, 255))]
        else:
            ranges = [((lo_h, s_lo, v_lo), (hi_h, 255, 255))]
        self.ranges = ranges
        self._bounds = self._as_bounds(ranges)
        self.mode = "marker"
        self.preset = "custom"
        self.calibrated = True
        return True

    # ------------------------------------------------------------ detection
    def _marker_mask(self, hsv: np.ndarray) -> np.ndarray:
        mask = None
        for lo, hi in self._bounds:
            m = cv2.inRange(hsv, lo, hi)
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        return mask

    def detect(self, frame_bgr: np.ndarray,
               cup: Tuple[int, int, int]) -> Optional[Tuple[int, int, float]]:
        """Raw (x, y, confidence) for this frame, or None. No smoothing."""
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        cx, cy, r = cup
        if self.mode == "marker":
            mask = self._marker_mask(hsv)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, K3)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, K5)
            n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
            if n <= 1:
                return None
            min_area = max(12, int(h * w * 0.00004))
            max_area = int(h * w * 0.05)
            best = None
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < min_area or area > max_area:
                    continue
                x, y = float(cents[i][0]), float(cents[i][1])
                score = float(area)
                if self._smooth is not None:          # prefer continuity
                    d = math.hypot(x - self._smooth[0], y - self._smooth[1])
                    score = area / (1.0 + d / max(r, 1))
                if best is None or score > best[0]:
                    best = (score, x, y, area)
            if best is None:
                return None
            _, x, y, area = best
            return int(round(x)), int(round(y)), min(1.0, area / (min_area * 6.0))

        # pitcher mode: bright + grey + touching a frame edge.
        sat, val = hsv[:, :, 1], hsv[:, :, 2]
        mask = ((sat <= 60) & (val >= 150)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, K5)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        min_area = int(h * w * 0.015)
        best = None
        for i in range(1, n):
            x0, y0, bw, bh, area = (int(v) for v in stats[i])
            if area < min_area:
                continue
            if not (x0 == 0 or y0 == 0 or x0 + bw >= w or y0 + bh >= h):
                continue
            if best is None or area > int(stats[best, cv2.CC_STAT_AREA]):
                best = i
        if best is None:
            return None
        ys, xs = np.nonzero(labels == best)
        d2 = (xs - cx) ** 2 + (ys - cy) ** 2
        k = int(np.argmin(d2))
        conf = 0.6 if math.sqrt(float(d2[k])) < 1.3 * r else 0.3
        return int(xs[k]), int(ys[k]), conf

    def update(self, frame_bgr: np.ndarray, t: float,
               cup: Tuple[int, int, int]) -> Optional[SpoutFix]:
        """Smoothed fix for this frame (held briefly across dropouts)."""
        raw = self.detect(frame_bgr, cup)
        r = max(cup[2], 1)
        if raw is None:
            return self._held(t)
        x, y, conf = raw
        if self._smooth is None or t - self._last_t > self.hold:
            self._smooth = (float(x), float(y))
        else:
            jump = math.hypot(x - self._smooth[0], y - self._smooth[1])
            if jump > 1.2 * r and not self._outlier:
                self._outlier = True                 # ignore one wild frame
                return self._held(t)
            a = 0.55 if conf >= 0.5 else 0.35
            self._smooth = (self._smooth[0] + a * (x - self._smooth[0]),
                            self._smooth[1] + a * (y - self._smooth[1]))
        self._outlier = False
        self._last_t = t
        self._last = SpoutFix(int(round(self._smooth[0])),
                              int(round(self._smooth[1])), conf, True)
        return self._last

    def _held(self, t: float) -> Optional[SpoutFix]:
        if self._last is not None and t - self._last_t <= self.hold:
            return SpoutFix(self._last.x, self._last.y,
                            self._last.confidence * 0.5, False)
        return None


# ═══════════════════════════ choreography ═════════════════════════════════
@dataclass
class Step:
    """One timed element of the spout route."""
    name: str                 # HUD label, e.g. "DROP & FLOOD"
    primitive: str            # integrate|flood_drop|push_drop|wiggle|draw_line|pull_through|dot|stop|lift
    path: List[Point]         # cup units; a single point = hold there
    seconds: float            # duration at tempo 1.0
    height: str               # HIGH | LOW | LIFT
    flow: str                 # THIN | OPEN | PUSH | STOP | PULSE
    wiggle: bool = False
    tip: str = ""
    amp: float = 0.0          # design amplitude for wiggle steps (cup units)
    wide: Optional[Tuple[float, float]] = None      # ... and on the simulator, at the start and the end (foam.js, LeoFoam.ease)
    _cum: List[float] = field(default_factory=list, repr=False)

    @property
    def hold(self) -> bool:
        return len(self.path) == 1

    @property
    def is_break(self) -> bool:
        return self.primitive in _BREAKS

    @property
    def oscillations(self) -> int:
        """Full side-to-side swings a wiggle step is drawn with (its zigzag
        has 2n+1 vertices)."""
        return (len(self.path) - 1) // 2 if self.wiggle else 0

    def target_hz(self, tempo: float = 1.0) -> float:
        """The wiggle rate the route asks for at this tempo."""
        return target_hz_for(self.oscillations, self.seconds, tempo) if self.wiggle else 0.0

    def axis(self) -> Tuple[Point, Point]:
        """(unit drift axis, unit perpendicular) of the step's path."""
        a, b = self.path[0], self.path[-1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return (0.0, 1.0), (1.0, 0.0)
        return (dx / length, dy / length), (-dy / length, dx / length)

    def _lengths(self) -> List[float]:
        if not self._cum:
            cum = [0.0]
            for a, b in zip(self.path, self.path[1:]):
                cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
            self._cum = cum
        return self._cum

    def point_at(self, p: float) -> Point:
        """Position along the route at progress ``p`` in [0, 1] — constant
        speed by arc length, so a ghost following it moves evenly."""
        if self.hold:
            return self.path[0]
        cum = self._lengths()
        total = cum[-1]
        if total <= 1e-9:
            return self.path[0]
        s = min(max(p, 0.0), 1.0) * total
        i = min(max(bisect.bisect_right(cum, s) - 1, 0), len(self.path) - 2)
        seg = cum[i + 1] - cum[i]
        f = (s - cum[i]) / seg if seg > 1e-9 else 0.0
        a, b = self.path[i], self.path[i + 1]
        return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)


# primitive -> (HUD name, height, flow, default tip)
_SPEC = {
    "integrate":    ("INTEGRATE", "HIGH", "THIN",
                     "~5 cm high, thin steady stream, small circles"),
    "flood_drop":   ("DROP & FLOOD", "LOW", "OPEN",
                     "spout touches the crema, open the flow, hold still"),
    "push_drop":    ("PUSHED DROP", "LOW", "PUSH",
                     "re-drop behind the last element, short burst forward"),
    "wiggle":       ("WIGGLE", "LOW", "OPEN",
                     "wrist only, ~1 cm side to side, drift with the ghost"),
    "draw_line":    ("DRAW", "HIGH", "THIN",
                     "lift 2-3 cm, thread-thin stream, whole-arm stroke"),
    "pull_through": ("PULL THROUGH", "HIGH", "THIN",
                     "lift, thin the stream, one straight stroke"),
    "dot":          ("DOT", "LOW", "PULSE", "one brief pulse of flow, then lift"),
    "stop":         ("STOP THE FLOW", "LIFT", "STOP",
                     "flow fully off - tilt the pitcher back"),
    "lift":         ("LIFT & CUT", "LIFT", "STOP", "lift cleanly to cut the element"),
}
STEP_PRIMITIVES = list(_SPEC)


def _S(prim: str, path: Optional[List[Point]], seconds: float,
       tip: Optional[str] = None, amp: float = 0.0) -> Step:
    name, height, flow, default_tip = _SPEC[prim]
    return Step(name=name, primitive=prim, path=list(path) if path else [],
                seconds=seconds, height=height, flow=flow,
                wiggle=(prim == "wiggle"), tip=tip or default_tip, amp=amp)


def _loops(centre: Point, radius: float, loops: int = 2, n: int = 24) -> List[Point]:
    cx, cy = centre
    return [(cx + radius * math.cos(a), cy + radius * math.sin(a))
            for a in np.linspace(0.0, 2 * math.pi * loops, n * loops + 1)]


def _zig(p0: Point, p1: Point, amp: float, n: int) -> List[Point]:
    """Zigzag from p0 to p1 with ``n`` full oscillations perpendicular to
    the axis (side-to-side in x for an in-place wiggle)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    px, py = (1.0, 0.0) if length < 1e-6 else (-dy / length, dx / length)
    pts = []
    for i in range(2 * n + 1):
        f = i / (2 * n)
        s = amp if i % 2 == 0 else -amp
        pts.append((p0[0] + dx * f + px * s, p0[1] + dy * f + py * s))
    return pts


def _clamp(p: Point, rmax: float = 0.85) -> Point:
    d = math.hypot(p[0], p[1])
    return p if d <= rmax else (p[0] * rmax / d, p[1] * rmax / d)


def _integrate() -> Step:
    return _S("integrate", _loops((0.0, 0.0), 0.22, 2), 4.0)


def _flood(x: float, y: float, secs: float = 3.0, tip: Optional[str] = None) -> Step:
    return _S("flood_drop", [(x, y)], secs, tip)


def _push(x: float, y: float, secs: float = 1.2, tip: Optional[str] = None) -> Step:
    return _S("push_drop", [(x, y + 0.06), (x, y - 0.06)], secs, tip)


def _wiggle(x0: float, y0: float, x1: float, y1: float, amp: float = 0.12,
            n: int = 10, secs: float = 4.0, tip: Optional[str] = None,
            wide: Optional[Tuple[float, float]] = None) -> Step:
    s = _S("wiggle", _zig((x0, y0), (x1, y1), amp, n), secs, tip, amp=amp)
    s.wide = wide
    return s


def _draw(pts: Sequence[Point], secs: float, tip: Optional[str] = None, *,
          low: bool = False) -> Step:
    """A drawn line; ``low`` drops the spout onto the crema so the thread
    floats foam (a swan's neck) instead of only dragging it."""
    s = _S("draw_line", list(pts), secs, tip)
    if low:
        s.height = "LOW"
    return s


def _pull(x0: float, y0: float, x1: float, y1: float, secs: float = 1.4,
          tip: Optional[str] = None) -> Step:
    return _S("pull_through", [(x0, y0), (x1, y1)], secs, tip)


def _dot(x: float, y: float, secs: float = 0.5, tip: Optional[str] = None) -> Step:
    return _S("dot", [(x, y)], secs, tip)


def _stop(secs: float = 0.7) -> Step:
    return _S("stop", None, secs)            # path filled in by _finalize


def _lift(secs: float = 0.6) -> Step:
    return _S("lift", None, secs)


def _finalize(steps: List[Step]) -> List[Step]:
    """Anchor stop/lift steps where the previous step ended."""
    last: Point = (0.0, 0.0)
    for s in steps:
        if not s.path:
            s.path = [last]
        last = s.path[-1]
    return steps


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, k: int) -> List[Point]:
    """k+1 points on a circle, a0 -> a1 in degrees (0 = right, 90 = toward
    the barista)."""
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a)))
            for a in np.linspace(a0, a1, k + 1)]


def _wiggle_chain(pts: Sequence[Point], amp: float, n: int, secs: float, tip: str,
                  more: str = "keep the rhythm - follow the curve") -> List[Step]:
    """One wiggle bent along ``pts``: straight segments poured back to back
    (each keeps a straight drift axis, which the trainer scores against),
    the oscillations and the time shared out by segment length."""
    lens = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    total = sum(lens) or 1.0
    return [_wiggle(a[0], a[1], b[0], b[1], amp, max(2, round(n * L / total)),
                    secs * L / total, tip if i == 0 else more)
            for i, ((a, b), L) in enumerate(zip(zip(pts, pts[1:]), lens))]


def _fan(focal: Point, angles: Sequence[float], r0: float, r1: float,
         amp: float, n: int, secs: float, what: str) -> List[Step]:
    """Short radial wiggle segments fanning out from ``focal`` with a lift
    between each — a lion's mane, a peacock's tail."""
    out: List[Step] = []
    for k, ang in enumerate(angles, 1):
        a = math.radians(ang)
        p0 = (focal[0] + r0 * math.cos(a), focal[1] + r0 * math.sin(a))
        p1 = (focal[0] + r1 * math.cos(a), focal[1] + r1 * math.sin(a))
        out.append(_S("wiggle", _zig(p0, p1, amp, n), secs,
                      f"{what} {k}/{len(angles)} - rotate the cup between segments",
                      amp=amp))
        if k < len(angles):
            out.append(_lift(0.5))
    return out


# Hand-tuned routes for the library designs (far side of the cup = -y).
_LIBRARY: Dict[str, Callable[[], List[Step]]] = {
    "Monk's Head": lambda: [
        _integrate(),
        _flood(0.0, 0.0, 3.5, "dead centre - the circle grows around a still spout"),
        _lift(),
    ],
    "Heart": lambda: [
        _integrate(), _flood(0.0, 0.05, 3.0),
        _pull(0.0, 0.55, 0.0, -0.6, 1.4, "high and thin, straight through to the far rim"),
    ],
    "Wave Heart": lambda: [
        _integrate(),
        _wiggle(0.0, 0.05, 0.0, 0.05, 0.10, 9, 3.0, "wiggle IN PLACE - no drift"),
        _pull(0.0, 0.55, 0.0, -0.6),
    ],
    "Tulip": lambda: [
        _integrate(), _flood(0.0, -0.05, 2.0, "the base - stop the flow dead after"),
        _stop(), _push(0.0, 0.2, 1.3), _stop(), _push(0.0, 0.4, 1.1), _stop(),
        _pull(0.0, 0.62, 0.0, -0.5, 1.4, "one stroke through every tier"),
    ],
    "Stacked Hearts": lambda: [
        _integrate(), _flood(0.0, 0.12, 1.8), _stop(), _push(0.0, 0.3, 1.1),
        _stop(), _push(0.0, 0.45, 0.9), _stop(), _push(0.0, 0.58, 0.8), _stop(),
        _pull(0.0, 0.72, 0.0, -0.45, 1.5, "straight down the column - every circle notches at once"),
    ],
    "Rosetta": lambda: [
        _integrate(),
        _wiggle(0.0, -0.35, 0.0, 0.45, 0.14, 12, 5.0,
                "start at the far third, drift toward you, constant wiggle"),
        _pull(0.0, 0.55, 0.0, -0.5, 1.4, "lift, thin, draw the stem through the leaves"),
    ],
    "Double Rosetta": lambda: [
        _integrate(),
        _wiggle(-0.32, -0.3, -0.32, 0.35, 0.10, 7, 3.0, "left fern - smaller and faster than a solo"),
        _lift(),
        _wiggle(0.32, -0.3, 0.32, 0.35, 0.10, 7, 3.0, "right fern - match the leaf count"),
        _lift(), _pull(-0.32, 0.45, -0.32, -0.4, 1.1, "left stem"),
        _lift(), _pull(0.32, 0.45, 0.32, -0.4, 1.1, "right stem"),
    ],
    "Framed Rosetta": lambda: [
        _integrate(), _flood(0.0, -0.15, 1.5, "a small clean circle past centre - this is the frame"),
        _stop(),
        _wiggle(0.0, 0.34, 0.0, 0.48, 0.09, 8, 2.7, "start wide behind the circle - the leaves push it open", (0.39, 0.2)),
        _pull(0.0, 0.6, 0.0, -0.75, 1.2, "stem the fern and notch the frame in one stroke"),
    ],
    "Winged Tulip": lambda: [
        _integrate(),
        _wiggle(-0.42, -0.3, -0.42, 0.35, 0.08, 7, 2.6, "left wing, down the edge"),
        _lift(),
        _wiggle(0.42, -0.3, 0.42, 0.35, 0.08, 7, 2.6, "mirror it on the right"),
        _lift(), _flood(0.0, -0.05, 1.6, "tulip base, down the centre channel"),
        _stop(), _push(0.0, 0.18, 1.1), _stop(), _push(0.0, 0.38, 1.0), _stop(),
        _pull(0.0, 0.58, 0.0, -0.45, 1.4, "cut the tulip only - the wings stay uncut"),
    ],
    "Swan": lambda: [
        _integrate(),
        _wiggle(-0.3, -0.25, -0.3, 0.35, 0.12, 8, 3.4, "the wing - one half of the cup only"),
        _draw([(-0.15, 0.45), (0.2, 0.25), (0.3, -0.1), (0.15, -0.35)], 2.2,
              "don't stop - thin the stream and sweep the neck"),
        _dot(0.1, -0.45, 0.6, "the head"),
    ],
    "Seahorse": lambda: [
        _integrate(),
        _wiggle(-0.05, -0.2, -0.05, 0.4, 0.11, 8, 3.2, "small fern - slow the drift so the tail curls"),
        _draw([(0.0, 0.5), (0.25, 0.15), (0.2, -0.25)], 2.0, "tight neck curve"),
        _dot(0.1, -0.4, 0.5, "the head"),
        _pull(0.15, -0.5, -0.05, 0.4, 1.4, "down the spine - snout to tail"),
    ],
    "Rabbit": lambda: [
        _integrate(), _flood(0.15, 0.25, 2.2, "the body - a round monk's head, lower right"),
        _stop(), _push(-0.12, -0.08, 0.9, "the head - nestle it against the body's upper-left edge"),
        _stop(),
        _draw([(-0.2, -0.2), (-0.42, -0.6)], 0.8, "left ear - long and thin, leaning out"),
        _lift(),
        _draw([(-0.1, -0.2), (-0.18, -0.65)], 0.8, "right ear - nearly straight up"),
        _lift(), _dot(0.45, 0.12, 0.5, "tail - one tiny dot off the body's right edge"),
    ],
    "Bear": lambda: [
        _integrate(), _flood(0.0, 0.1, 2.8, "the face - slightly below centre"), _stop(),
        _push(0.0, 0.35, 0.9, "muzzle, nested in the lower face"), _stop(),
        _dot(-0.42, -0.42, 0.5, "left ear - ten o'clock"),
        _dot(0.42, -0.42, 0.5, "right ear - two o'clock"),
        _dot(-0.15, -0.1, 0.4, "eye"), _dot(0.15, -0.1, 0.4, "eye"),
    ],
    "Peacock": lambda: [
        _integrate(),
        *_fan((0.0, 0.35), (-150, -110, -70, -30), 0.25, 0.85, 0.06, 4, 1.3,
              "tail segment"),
        _lift(),
        _draw([(0.0, 0.35), (-0.08, 0.1), (0.08, -0.15), (0.0, -0.4)], 1.8,
              "the neck - a thin S from the focal point"),
        _dot(0.0, -0.5, 0.5, "the head"),
        _draw([(0.0, -0.5), (0.12, -0.62)], 0.5, "a tiny flick for the beak"),
    ],
    "Phoenix": lambda: [
        _integrate(),
        _wiggle(-0.12, 0.05, -0.55, -0.5, 0.10, 7, 2.6, "left wing on the diagonal - flick at the end"),
        _lift(),
        _wiggle(0.12, 0.05, 0.55, -0.5, 0.10, 7, 2.6, "right wing - mirror the flick"),
        _lift(),
        _draw([(0.0, 0.45), (0.05, 0.1), (0.0, -0.2)], 1.6, "the body, thickening to the chest"),
        _dot(0.0, -0.35, 0.5, "the head"),
        _draw([(0.05, -0.42), (0.2, -0.6)], 0.6, "crest flick"),
        _lift(), _pull(0.0, 0.35, 0.0, 0.75, 0.8, "one thin tail stroke below the wings"),
    ],
    "Lion": lambda: [
        _integrate(),
        _wiggle(0.6, -0.15, 0.5, 0.35, 0.16, 6, 3.0, "the mane - a fat fern right of centre, wide wiggle"),
        _lift(),
        _wiggle(0.2, 0.0, -0.5, 0.05, 0.14, 8, 3.4, "the body - leaf rows marching left toward the tail"),
        _lift(),
        _draw([(-0.55, 0.05), (-0.7, -0.3), (-0.5, -0.5), (-0.2, -0.55)], 1.6,
              "the tail - one thin sweep up the rear and over the back"),
        _lift(),
        _wiggle(-0.2, -0.55, -0.05, -0.75, 0.07, 3, 0.8, "tail tuft - three quick leaves"),
        _lift(),
        _wiggle(0.15, -0.55, 0.35, -0.7, 0.07, 3, 0.8, "second tuft"),
        _lift(), _draw([(0.3, 0.2), (0.35, 0.55)], 0.6, "front leg"),
        _lift(), _draw([(0.1, 0.2), (0.05, 0.55)], 0.6, "front leg"),
        _lift(), _draw([(-0.2, 0.2), (-0.25, 0.55)], 0.6, "hind leg"),
        _lift(), _draw([(-0.45, 0.2), (-0.5, 0.5)], 0.6, "hind leg"),
        _lift(), _draw([(0.62, -0.25), (0.78, -0.12), (0.66, 0.0)], 0.7, "muzzle - a curled line at the front of the mane"),
        _dot(0.58, -0.28, 0.4, "eye"),
    ],
    "Squirrel": lambda: [
        _integrate(),
        _wiggle(-0.05, 0.5, -0.55, -0.25, 0.16, 8, 3.4, "the tail - a big fern sweeping up the left"),
        _lift(),
        _wiggle(0.1, 0.55, 0.55, 0.2, 0.10, 5, 1.8, "tail tip - a second, smaller fern curling under to the right"),
        _lift(), _flood(0.05, -0.05, 1.4, "the body - a small monk's head above the tail"),
        _stop(), _push(-0.15, -0.35, 0.8, "the head, nestled up-left of the body"),
        _stop(), _draw([(-0.2, -0.42), (-0.08, -0.5), (-0.05, -0.38)], 0.7, "a tiny curl for the cheek"),
        _lift(), _draw([(0.15, -0.2), (0.35, -0.1)], 0.6, "front paw"),
        _lift(), _draw([(0.12, -0.05), (0.32, 0.02)], 0.6, "second paw"),
        _lift(), _dot(-0.22, -0.55, 0.4, "ear"),
    ],
    "Tomato": lambda: [
        _integrate(),
        _flood(0.0, 0.12, 3.4, "the tomato - a touch toward you; hold dead still so it stays round"),
        _lift(),
        _dot(0.15, -0.46, 0.6, "the leaf - one small pulse just above the top edge"),
        _draw([(-0.02, -0.28), (0.02, -0.58)], 0.5,
              "the stem - a short, low thread straight up from the top", low=True),
    ],
    "Rose": lambda: [
        _integrate(),
        *_wiggle_chain([(-0.05, -0.62), (-0.6, -0.38), (-0.5, 0.08), (-0.12, -0.02),
                        (-0.28, -0.28)], 0.06, 13, 4.6,
                       "the bloom - start top, wiggle in a tightening spiral",
                       "keep wiggling and curl inward - the petals wrap"),
        _lift(),
        _draw([(-0.3, 0.05), (-0.05, 0.38), (0.2, 0.62)], 1.0,
              "the stem - drop low and lay a thin thread down and right", low=True),
        _lift(),
        _flood(0.32, -0.02, 0.9, "first leaf - a small drop right of the bloom"),
        _pull(0.2, -0.12, 0.52, 0.16, 0.5, "pull it out to a point"),
        _lift(),
        _flood(0.12, 0.38, 0.9, "second leaf, lower on the stem"),
        _pull(0.0, 0.28, 0.34, 0.56, 0.5, "pull it out to a point"),
    ],
    "Rosetta Swirl": lambda: [
        _integrate(),
        *_wiggle_chain(_arc(0.0, 0.0, 0.55, -65.0, 105.0, 4), 0.09, 13, 4.6,
                       "the rosetta - a narrow wiggle that bends down the right of the cup",
                       "keep wiggling and keep bending with the rim"),
        _lift(),
        *_wiggle_chain([(-0.42, -0.32), (-0.05, -0.38), (-0.1, 0.0), (-0.3, -0.12)],
                       0.05, 8, 2.6, "the swirl - inside the curve, a small spiral wiggle",
                       "curl it inward"),
        _lift(),
        _draw(_arc(0.0, 0.0, 0.55, 105.0, -65.0, 6), 1.6,
              "the stem - one thin stroke back along the curve, through every leaf"),
    ],
    "Wreath Tulip": lambda: [
        _integrate(),
        *_wiggle_chain(_arc(0.0, 0.0, 0.62, 100.0, 260.0, 3), 0.07, 10, 3.4,
                       "left half of the wreath - wiggle up along the rim, bottom to top",
                       "keep wiggling around the rim"),
        _lift(),
        *_wiggle_chain(_arc(0.0, 0.0, 0.62, 80.0, -80.0, 3), 0.07, 10, 3.4,
                       "right half - mirror it up the other side",
                       "keep wiggling around the rim"),
        _lift(),
        _flood(0.0, -0.12, 1.5, "the tulip - first drop in the middle of the ring"), _stop(),
        _push(0.0, 0.08, 1.0), _stop(),
        _push(0.0, 0.26, 0.9), _stop(),
        _pull(0.0, 0.4, 0.0, -0.36, 1.2, "cut the tulip only - stop short of the wreath"),
    ],
    "Two Swans": lambda: [
        _integrate(),
        _flood(-0.36, -0.22, 0.5, "left swan - sink the spout left of centre and let it bloom"),
        _wiggle(-0.36, -0.22, -0.5, 0.4, 0.08, 7, 2.6, "the wing - wiggle back toward you, curving left"),
        _lift(),
        _draw([(-0.36, 0.42), (-0.2, 0.22), (-0.14, -0.08), (-0.14, -0.36)], 0.9,
              "the neck - drop low, a quick thread up toward the middle", low=True),
        _flood(-0.12, -0.44, 0.5, "the head - stop moving, bloom a small disc"),
        _pull(-0.12, -0.55, -0.06, -0.38, 0.35, "a short cut down through it for the beak"),
        _lift(),
        _flood(0.36, -0.22, 0.5, "right swan - mirror it: sink right of centre"),
        _wiggle(0.36, -0.22, 0.5, 0.4, 0.08, 7, 2.6, "the second wing, curving right"),
        _lift(),
        _draw([(0.36, 0.42), (0.2, 0.22), (0.14, -0.08), (0.14, -0.36)], 0.9,
              "the second neck - the two curves meet like a heart", low=True),
        _flood(0.12, -0.44, 0.5, "the second head - beaks almost touching"),
        _pull(0.12, -0.55, 0.06, -0.38, 0.35, "the beak"),
    ],
    "Elephant": lambda: [
        _integrate(),
        _wiggle(0.34, -0.44, 0.28, -0.04, 0.14, 6, 2.6, "the ear - a wide, short wiggle upper right"),
        _lift(),
        _flood(-0.06, -0.2, 1.6, "the head - nested against the ear's left edge"), _stop(),
        *_wiggle_chain([(-0.12, 0.04), (-0.36, 0.3), (-0.2, 0.6)], 0.06, 8, 2.6,
                       "the trunk - a narrow wiggle curling down and back", "curl it round"),
        _draw([(-0.2, 0.62), (0.02, 0.66), (0.08, 0.5)], 0.7, "flick the tip of the trunk up"),
    ],
    "Giraffe": lambda: [
        _integrate(),
        _wiggle(-0.62, 0.3, -0.5, -0.45, 0.06, 8, 2.4, "a tree - a slim fern up the left rim"),
        _lift(),
        _wiggle(0.62, 0.3, 0.5, -0.45, 0.06, 8, 2.4, "a second tree up the right rim"),
        _lift(),
        _flood(-0.08, -0.38, 1.2, "the head - top of the neck"), _stop(),
        _push(-0.02, -0.18, 0.8, "the neck - stack small drops toward you"), _stop(),
        _push(0.04, 0.02, 0.8), _stop(),
        _push(0.1, 0.22, 0.8), _stop(),
        _push(0.16, 0.42, 0.8, "the last patch at the base"), _stop(),
        _draw([(-0.12, -0.44), (-0.32, -0.55)], 0.5, "draw the muzzle out to the left"),
        _lift(),
        _dot(-0.06, -0.62, 0.35, "a horn"), _dot(0.06, -0.6, 0.35, "the second horn"),
    ],
    "Snail": lambda: [
        _integrate(),
        _flood(0.35, -0.38, 1.3, "the shell - first drop high on the right"), _stop(),
        _push(0.38, -0.18, 1.0, "stack the next drop below, pushing up into the first"), _stop(),
        _push(0.38, 0.02, 0.9), _stop(),
        _push(0.34, 0.2, 0.8, "four tiers make the shell's coils"), _stop(),
        _wiggle(0.3, 0.48, -0.45, 0.42, 0.05, 7, 2.4,
                "the body - a low, narrow wiggle from under the shell out to the left"),
        _draw([(-0.45, 0.42), (-0.52, 0.12), (-0.42, -0.15)], 0.8, "lift and draw the head up"),
        _lift(),
        _dot(-0.5, -0.28, 0.35, "an eye"), _dot(-0.32, -0.25, 0.35, "the second eye"),
    ],
}


def _compose_generic(primitives: Sequence[str]) -> List[Step]:
    """Lay an arbitrary primitive sequence out on the cup: drops stack
    toward the barista, wiggles alternate halves, lines curve toward the
    empty side, dots accent the last element."""
    steps: List[Step] = []
    cursor: Point = (0.0, 0.05)
    drops = wiggles = 0
    prev = None
    for p in primitives:
        if p == "integrate":
            steps.append(_integrate())
            cursor = (0.0, 0.05)
        elif p == "flood_drop":
            if prev in ("flood_drop", "push_drop", "dot"):
                steps.append(_stop())
            y = 0.05 if drops == 0 else min(cursor[1] + 0.22, 0.6)
            steps.append(_flood(0.0, y, 2.6))
            cursor, drops = (0.0, y), drops + 1
        elif p == "push_drop":
            if prev in ("flood_drop", "push_drop"):
                steps.append(_stop())
            y = min(cursor[1] + 0.2, 0.6)
            steps.append(_push(0.0, y, 1.2))
            cursor, drops = (0.0, y), drops + 1
        elif p == "wiggle":
            if prev in ("wiggle", "draw_line"):
                steps.append(_lift())
            x = (0.0, -0.32, 0.32, -0.42, 0.42)[min(wiggles, 4)]
            centre = x == 0.0
            y0, y1 = (-0.35, 0.45) if centre else (-0.3, 0.35)
            steps.append(_wiggle(x, y0, x, y1, 0.12 if centre else 0.09,
                                 10 if centre else 7, 4.0 if centre else 3.0))
            cursor, wiggles = (x, y1), wiggles + 1
        elif p == "draw_line":
            if prev in ("wiggle", "draw_line"):
                steps.append(_lift())
            x0, y0 = cursor
            sign = 1.0 if x0 <= 0 else -1.0
            pts = [_clamp((x0, y0)), _clamp((x0 + sign * 0.3, y0 - 0.3)),
                   _clamp((x0 + sign * 0.25, y0 - 0.6))]
            steps.append(_draw(pts, 1.8))
            cursor = pts[-1]
        elif p == "pull_through":
            if prev in ("flood_drop", "push_drop", "dot"):
                steps.append(_stop())
            elif prev in ("wiggle", "draw_line"):
                steps.append(_lift())
            x = cursor[0] if (abs(cursor[0]) > 0.2 and wiggles > 1) else 0.0
            steps.append(_pull(x, 0.6, x, -0.55))
            cursor = (x, -0.55)
        elif p == "dot":
            x0, y0 = cursor
            if prev == "dot":
                pos = (-x0, y0)
            elif prev == "draw_line":
                pos = _clamp((x0, y0 - 0.12))
            else:
                pos = _clamp((x0 - 0.3, y0 - 0.35))
            steps.append(_dot(pos[0], pos[1]))
            cursor = pos
        prev = p
    return _finalize(steps)


# ═══════════════════════════ route resolution ═════════════════════════════
@dataclass
class RouteInfo:
    """A resolved route: the steps, where they came from, and the design's
    canonical key/title."""
    steps: List[Step]
    source: dict
    key: Optional[str]
    title: str


def _is_composite(design: str, key: Optional[str]) -> bool:
    """True when the name adds words to a known design ("winged swan",
    "tulip in a heart") — a new design to compose, not the library entry."""
    from latte_coach import guides
    from latte_coach.tutorials import key_norms
    norm = guides._norm(design or "")
    if not key or not norm:
        return False
    return norm not in key_norms(key)


def _routenet_route(design: str, tut: Optional[dict]):
    """RouteNet's route for a name, only if it honours the elements the
    name spells out (a "wing" needs a wiggle, a "heart" a pull-through)."""
    try:
        from latte_coach import guides
        from latte_coach.model import routes
        model = routes.load_route_net()
        if model is None:
            return None
        # honest refusal beats invention: the name must carry a word the
        # model was trained on, or elements the grammar recognises
        known = [w for w in guides.words_of(design or "") if w in model.w2i]
        if not known and tut is None:
            return None
        composed = routes.compose(design or "", model=model)
    except Exception:
        return None
    required = {p for p in (tut or {}).get("primitives", []) if p != "integrate"}
    if composed and len(composed) >= 2 and required <= {st.primitive for st in composed}:
        return composed
    return None


def _routenet_source() -> dict:
    from latte_coach.model import routes
    model = routes.load_route_net()
    return {"kind": "routenet", "trained_on": getattr(model, "meta", {})}


_ROUTE_MEMO: Dict[str, Tuple[list, Optional[RouteInfo]]] = {}   # holds the corpus it was built from


def resolve_route(design: str) -> Optional[RouteInfo]:
    """Walk the trust ladder once for a name: for a composite name RouteNet
    (learned from the corpus); then the corpus record (confidence ≥ 0.5);
    the hand-tuned library route; RouteNet; the primitive grammar. None
    when the name carries no pour vocabulary at all.

    Memoised per name against the live corpus object, so a rerun of the
    UI costs a dict lookup and a corpus rebuild (or a monkeypatched loader)
    is honoured immediately."""
    from latte_coach import guides
    corpus = guides.load_corpus()
    memo_key = guides._norm(design or "")
    hit = _ROUTE_MEMO.get(memo_key)
    if hit is not None and hit[0] is corpus:       # identity, with a live reference
        return hit[1]
    info = _resolve_route(design, corpus)
    if len(_ROUTE_MEMO) > 256:
        _ROUTE_MEMO.clear()
    _ROUTE_MEMO[memo_key] = (corpus, info)
    return info


def _resolve_route(design: str, corpus) -> Optional[RouteInfo]:
    from latte_coach import guides
    key = resolve_design(design or "")
    title = TUTORIALS[key]["design_name"] if key in TUTORIALS else (design or "").strip().title()
    tut = compose_walkthrough(design or "")
    composite = _is_composite(design, key)
    if composite:                              # "winged swan": compose, don't look up
        composed = _routenet_route(design, tut)
        if composed is not None:
            return RouteInfo(composed, _routenet_source(), key, title)
    rec = guides.guide_for(key or design or "", corpus)
    if rec and float(rec.get("confidence") or 0) >= guides.MIN_CONFIDENCE:
        steps = guides.guide_steps(rec)
        if len(steps) >= 2:
            source = {"kind": "corpus", "design": rec.get("design"),
                      "sources": [x.get("site") or x.get("url") for x in rec.get("sources") or []],
                      "confidence": float(rec.get("confidence") or 0)}
            if composite:
                source["fallback_from"] = (design or "").strip()
            return RouteInfo(steps, source, key, title)
    if key in _LIBRARY:
        source = {"kind": "library", "design": key}
        if composite:
            source["fallback_from"] = (design or "").strip()
        return RouteInfo(_finalize(_LIBRARY[key]()), source, key, title)
    composed = _routenet_route(design, tut)
    if composed is not None:
        return RouteInfo(composed, _routenet_source(), key, title)
    if tut is None:
        return None
    return RouteInfo(_compose_generic(tut["primitives"]), {"kind": "grammar"}, key, title)


def choreograph(design: str) -> Optional[List[Step]]:
    """The spout route for a design (see ``resolve_route``)."""
    info = resolve_route(design)
    return info.steps if info is not None else None


def route_source(design: str) -> dict:
    """Where ``choreograph`` gets a design's route from, for the UI:
    ``{"kind": "corpus"|"library"|"routenet"|"grammar"|None, ...}``."""
    info = resolve_route(design)
    return dict(info.source) if info is not None else {"kind": None}


def design_title(design: str) -> str:
    key = resolve_design(design or "")
    if key in TUTORIALS:
        return TUTORIALS[key]["design_name"]
    return (design or "").strip().title()


_DESIGNS_MEMO: Dict[str, Tuple[list, List[str]]] = {}


def choreography_designs() -> List[str]:
    """Designs with a ready route — from the pro corpus or hand-tuned —
    easiest first."""
    from latte_coach import guides
    corpus = guides.load_corpus()
    hit = _DESIGNS_MEMO.get("designs")
    if hit is None or hit[0] is not corpus:
        names = [n for n in search_tutorials("")
                 if n in _LIBRARY or guides.guide_for(n, corpus) is not None]
        hit = (corpus, names)
        _DESIGNS_MEMO["designs"] = hit
    return list(hit[1])


def route_seconds(steps: Sequence[Step], tempo: float = 1.0) -> float:
    return sum(s.seconds for s in steps) / max(tempo, 1e-6)


def route_json(steps: Sequence[Step], tempo: float = 1.0) -> List[dict]:
    """The route as plain data for the on-screen trainer: paths in cup
    units plus, for wiggle steps, the amplitude, oscillation count and the
    target rate at this tempo (one place computes it for the JS lane, the
    report table and the tips)."""
    out = []
    for s in steps:
        out.append({
            "name": s.name, "primitive": s.primitive,
            "path": [[round(x, 4), round(y, 4)] for x, y in s.path],
            "seconds": s.seconds, "tip": s.tip, "height": s.height,
            "flow": s.flow, "wiggle": s.wiggle, "amp": round(s.amp, 4),
            "osc": s.oscillations, "target_hz": round(s.target_hz(tempo), 3),
            **({"wide": list(s.wide)} if s.wide else {}),
        })
    return out


def route_wiggle_target(design: str, tempo: float = 1.0) -> Optional[dict]:
    """The wiggle a design's route asks for, pooled over its wiggle steps:
    ``{"hz", "leaves", "amp", "advance"}`` or None when it has none."""
    steps = choreograph(design)
    if not steps:
        return None
    wig = [s for s in steps if s.wiggle and s.seconds > 0]
    if not wig:
        return None
    osc = sum(s.oscillations for s in wig)
    secs = sum(s.seconds for s in wig)
    advance = [math.hypot(s.path[-1][0] - s.path[0][0], s.path[-1][1] - s.path[0][1])
               / (s.seconds / max(tempo, 1e-6)) for s in wig]
    return {"hz": round(target_hz_for(osc, secs, tempo), 3),
            "leaves": sum(len(s.path) - 1 for s in wig),
            "amp": round(sum(s.amp for s in wig) / len(wig), 4),
            "advance": round(sum(advance) / len(advance), 4)}


# ═══════════════════════════ the drill ════════════════════════════════════
@dataclass
class DrillFrame:
    t: float
    step: int
    progress: float
    running: bool                        # step timer live (not gating / done)
    spout: Optional[Tuple[int, int]]
    target: Tuple[int, int]
    err: Optional[float]                 # |spout - target| / r
    on_path: bool


@dataclass
class StepScore:
    index: int
    name: str
    primitive: str
    seconds: float
    frames: int
    tracked: float                       # fraction of frames with a spout fix
    mean_err: Optional[float]
    fidelity: Optional[float]            # 0-100, None when the step never ran
    wiggle_amp: Optional[float] = None   # measured, cup units
    wiggle_hz: Optional[float] = None
    target_amp: Optional[float] = None
    drift: Optional[float] = None        # std of position during a hold
    note: str = ""
    # wiggle rhythm (wiggle steps only)
    target_hz: Optional[float] = None
    steadiness: Optional[float] = None   # 0-100 rate consistency
    period_cv: Optional[float] = None
    leaves: Optional[int] = None         # reversals counted
    target_leaves: Optional[int] = None
    amp_cv: Optional[float] = None
    advance: Optional[float] = None      # drift speed along the axis, R/s
    target_advance: Optional[float] = None
    periods: List[float] = field(default_factory=list)
    extremes: List[List[float]] = field(default_factory=list)   # [t, perp] per reversal
    rate_verdict: Optional[str] = None


@dataclass
class DrillReport:
    design: str
    tempo: float
    mode: str
    duration: float
    finished: bool
    overall: Optional[float]
    tracked: float
    steps: List[StepScore]
    tips: List[str]
    frames: List[DrillFrame]
    trace: Optional[np.ndarray] = None   # RGB your-path-vs-ideal image
    annotated_path: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    game: Optional[dict] = None          # rhythm-game stats from the trace trainer
    sim_image: Optional[np.ndarray] = None   # RGB: the cup this trace would have poured
    sim_coverage: Optional[float] = None

    @property
    def wiggle_steps(self) -> List[StepScore]:
        return [s for s in self.steps if s.primitive == "wiggle" and s.wiggle_hz is not None]


_PRIM_TIPS = {
    "integrate": "Integration wandered: keep the spout high and circle "
                 "slowly around the centre — the canvas needs an even mix.",
    "flood_drop": "The flood strayed from its dot: drop to the crema and "
                  "stay with it — still where it rests, forward only where "
                  "it moves.",
    "push_drop": "Pushed drops landed off the stack: re-drop just behind "
                 "the last element, then a short burst forward — no more.",
    "wiggle": "The wiggle strayed from its line: the wrist oscillates, the "
              "arm only drifts — practise the drift line dry, then add "
              "the wiggle.",
    "draw_line": "Line work missed the curve: lift, thin the stream, and "
                 "draw with the whole arm — slow, deliberate, one stroke.",
    "pull_through": "The pull-through was off-axis: pick the far-rim spot "
                    "before you lift and draw straight to it.",
    "dot": "Dots landed wide: hover over the spot first, then pulse.",
}


class SpoutTrainer:
    """Stateful drill session: feed frames, read the HUD, then ``report``."""

    def __init__(self, design: str, tracker: Optional[SpoutTracker] = None,
                 tempo: float = 1.0, steps: Optional[List[Step]] = None):
        steps = steps if steps is not None else choreograph(design)
        if not steps:
            raise ValueError(
                f"No route for '{design}' — name the elements (e.g. "
                "'winged tulip', 'double rosetta', 'bear').")
        self.design = design_title(design)
        self.steps = list(steps)
        self.tracker = tracker or SpoutTracker()
        self.tempo = min(max(float(tempo), 0.25), 2.0)
        self._cups = CupTracker()
        self._i = 0
        self._gating = True
        self._gate_t0: Optional[float] = None
        self._t_step = 0.0
        self._done = False
        self._frames: deque = deque(maxlen=20_000)
        self._err_sum = 0.0             # running mean error over the frames kept
        self._err_n = 0
        self._trail: deque = deque(maxlen=24)
        self._path_px: deque = deque(maxlen=20_000)   # fixes for the trace (~27 min)
        self._ghost_cache: Optional[Tuple[Tuple, Layer]] = None
        self._last_small: Optional[np.ndarray] = None
        self._warnings: List[str] = []
        self._report_cache: Optional[Tuple[Tuple, DrillReport]] = None
        self.calibrate_box: Optional[Tuple[int, int, int, int]] = None
        self.calibrated_at: Optional[float] = None
        self.source = "camera"          # or "touch": a trace on the phone screen

    # ----------------------------------------------------------- geometry
    @property
    def cup(self) -> Optional[Tuple[int, int, int]]:
        return self._cups.cup

    def _px(self, unit: Point) -> Tuple[int, int]:
        return cvkit.cup_px(self._cups.cup, unit)

    @property
    def done(self) -> bool:
        return self._done

    @property
    def step_index(self) -> int:
        return min(self._i, len(self.steps) - 1)

    @property
    def frames_seen(self) -> int:
        return len(self._frames)

    # ------------------------------------------------------------ per frame
    def request_calibration(self, box: Optional[Tuple[int, int, int, int]] = None):
        """Sample the marker colour from ``box`` (default: centre patch) on
        the next processed frame."""
        self.calibrate_box = box or (-1, -1, -1, -1)

    def process_frame(self, frame_bgr: np.ndarray, t: float):
        frame = cvkit.downscale(frame_bgr)
        h, w = frame.shape[:2]
        gray = cvkit.to_gray(frame)
        cx, cy, r = self._cups.update(gray, t)
        if self._cups.estimated and not self._warnings:
            self._warnings.append(
                "Cup rim not detected — using a centred estimate. A plain "
                "background and a top-down camera help; a drawn circle on "
                "paper works for dry runs.")
        self._last_small = frame

        if self.calibrate_box is not None:
            box = self.calibrate_box
            if box[0] < 0:
                s = max(int(min(h, w) * 0.08), 8)
                box = (w // 2 - s, h // 2 - s, w // 2 + s, h // 2 + s)
            if self.tracker.calibrate(frame, box):
                self.calibrated_at = t
            self.calibrate_box = None

        fix = self.tracker.update(frame, t, (cx, cy, r))
        spout = (fix.x, fix.y) if fix is not None else None
        if fix is not None and fix.fresh:
            self._trail.append(spout)
            self._path_px.append(spout)

        rec, step = self._advance(spout, t)
        return self._draw_hud(frame, rec, step, fix), rec

    def _advance(self, spout: Optional[Tuple[int, int]], t: float,
                 forced: Optional[Tuple[int, float]] = None):
        """One tick of the drill: gate on the start dot, run the step at
        tempo, place the ghost, score this instant. Shared by the camera
        path (``process_frame``) and screen traces (``replay_touch``).
        ``forced`` = (step index, progress with -1 for "waiting at the
        gate") replays the timing the on-screen trainer actually showed."""
        _, _, r = self._cups.cup
        running = False
        progress = 0.0
        if forced is not None:
            fi, fp = forced
            self._i = min(max(int(fi), 0), len(self.steps) - 1)
            if fp is not None and fp >= 0 and not self._done:
                running, progress = True, min(max(float(fp), 0.0), 1.0)
                self._gating = False
            elif self._done:
                progress = 1.0
            else:
                self._gating = True
            idx = self.step_index
            step = self.steps[idx]
        else:
            idx = self.step_index                  # the step this tick is scored against
            step = self.steps[idx]
            if not self._done:
                if self._gating:
                    if step.is_break:
                        self._gating = False           # already where you are
                        self._t_step = t
                    else:
                        if self._gate_t0 is None:
                            self._gate_t0 = t
                        start = self._px(step.path[0])
                        near = spout is not None and math.hypot(
                            spout[0] - start[0], spout[1] - start[1]) <= GATE_TOL * r
                        if near or (t - self._gate_t0) >= GATE_MAX_WAIT:
                            self._gating = False
                            self._t_step = t
                if not self._gating:
                    running = True
                    duration = step.seconds / self.tempo
                    progress = (t - self._t_step) / max(duration, 1e-6)
                    if progress >= 1.0:
                        progress = 1.0
                        self._i += 1
                        self._gating, self._gate_t0 = True, None
                        if self._i >= len(self.steps):
                            self._done = True
                            self._i = len(self.steps) - 1
            else:
                progress = 1.0

        target = self._px(step.point_at(progress))
        err = None
        if spout is not None:
            err = math.hypot(spout[0] - target[0], spout[1] - target[1]) / max(r, 1)
        rec = DrillFrame(t=t, step=idx, progress=progress,
                         running=running, spout=spout, target=target, err=err,
                         on_path=(err is not None and err <= PATH_TOL))
        if len(self._frames) == self._frames.maxlen:
            old = self._frames[0]
            if old.running and old.err is not None:
                self._err_sum -= old.err
                self._err_n -= 1
        self._frames.append(rec)
        if rec.running and rec.err is not None:
            self._err_sum += rec.err
            self._err_n += 1
        return rec, step

    # ------------------------------------------------------------ touch
    def replay_touch(self, samples, done: Optional[bool] = None,
                     game: Optional[dict] = None) -> DrillReport:
        """Score a trace made on the phone screen with the pitcher spout or
        a stylus. ``samples`` are ``(t_seconds, x, y, down)`` in cup units
        (origin at the cup centre, 1.0 = cup radius, far side = -y); ``down``
        is 0 when the spout is lifted off the glass. Six-element samples
        ``(t, x, y, down, step, progress)`` carry the step and progress the
        screen showed at that instant (progress -1 = waiting at the start
        dot), so the replay scores exactly the ghost the player followed.
        Same step machine and scoring as the camera drill; lifts during
        stop/lift steps count as correct."""
        self.source = "touch"
        c, r = TOUCH_FRAME // 2, int(TOUCH_FRAME * 0.42)
        self._cups.cup, self._cups.estimated = (c, c, r), False
        last_forced = None
        for sample in samples:
            try:
                t, x, y, down = (float(sample[0]), float(sample[1]),
                                 float(sample[2]), bool(sample[3]))
                forced = None
                if len(sample) >= 6:
                    forced = (int(sample[4]), float(sample[5]))
            except (TypeError, ValueError, IndexError):
                continue
            spout = self._px((x, y)) if down else None
            if spout is not None:
                self._trail.append(spout)
                self._path_px.append(spout)
            self._advance(spout, t, forced)
            if forced is not None:
                last_forced = forced
        if done is not None and last_forced is not None:
            self._done = bool(done)
        rep = self.report()
        rep.game = game
        # the cup this trace would have poured: foam lands only while the
        # spout touched the glass, with the flow and height each step asks for
        try:
            from latte_coach.pour_sim import simulate_trace
            sim = simulate_trace(self.steps, samples, self.tempo)
            rep.sim_image = cv2.cvtColor(sim.render(512), cv2.COLOR_BGR2RGB)
            rep.sim_coverage = round(sim.coverage(), 3)
        except Exception as exc:                        # never lose the report over the picture
            rep.warnings.append(f"Couldn't simulate the pour: {exc}")
        return rep

    # ---------------------------------------------------------------- HUD
    def _ghost_layer(self, shape) -> Layer:
        key = (self._cups.cup, self.step_index, shape[:2])
        if self._ghost_cache is not None and self._ghost_cache[0] == key:
            return self._ghost_cache[1]
        layer = np.zeros(shape, np.uint8)
        _, _, r = self._cups.cup
        dot_r = max(int(r * 0.12), 4)
        for i, s in enumerate(self.steps):
            if s.is_break:
                continue
            current = i == self.step_index
            cvkit.draw_paths(layer, [[self._px(p) for p in s.path]],
                             GHOST if current else GHOST_DIM, 3 if current else 1, dot_r)
        self._ghost_cache = (key, Layer.of(layer))
        return self._ghost_cache[1]

    def _running_fidelity(self) -> Optional[float]:
        if self._err_n <= 0:
            return None
        return _fidelity(self._err_sum / self._err_n)

    def _draw_hud(self, frame, rec: DrillFrame, step: Step,
                  fix: Optional[SpoutFix]) -> np.ndarray:
        h, w = frame.shape[:2]
        cx, cy, r = self._cups.cup
        out = self._ghost_layer(frame.shape).blend_onto(frame, 0.55)
        cv2.circle(out, (cx, cy), r, cvkit.WHITE, 1, cv2.LINE_AA)

        n = len(self.steps)
        fid = self._running_fidelity()
        if self._done:
            banner, colour = f"DRILL COMPLETE - {self.design.upper()}", GREEN
            sub = (f"path fidelity {fid:.0f}/100 - stop the camera for the report"
                   if fid is not None else "stop the camera for the report")
        elif self._gating:
            start = self._px(step.path[0])
            pulse = 1.0 + 0.25 * math.sin(rec.t * 6.0)
            cv2.circle(out, start, int(r * 0.09 * pulse), BLUE, 2, cv2.LINE_AA)
            cv2.circle(out, start, 4, BLUE, -1, cv2.LINE_AA)
            banner = f"STEP {self.step_index + 1}/{n}  {step.name} - GO TO THE BLUE DOT"
            colour = BLUE
            sub = f"{step.height} spout - flow {step.flow} - {step.tip}"
            if fix is None:
                sub = "spout not seen - show the marker to the camera"
        else:
            banner = f"STEP {self.step_index + 1}/{n}  {step.name}"
            colour = GREEN if rec.on_path else AMBER
            sub = f"{step.height} spout - flow {step.flow} - {step.tip}"
            if rec.spout is not None and not rec.on_path:
                cv2.line(out, rec.spout, rec.target, AMBER, 2, cv2.LINE_AA)
            elif rec.spout is None:
                colour = AMBER
                sub = "spout lost - keep the marker facing the camera"
            if step.wiggle:
                banner += f"  ~{step.target_hz(self.tempo):.1f} Hz"

        # moving ghost spout
        cv2.circle(out, rec.target, max(int(r * 0.06), 7), TARGET, -1, cv2.LINE_AA)
        cv2.circle(out, rec.target, max(int(r * 0.10), 11), TARGET, 2, cv2.LINE_AA)
        # your spout + trail
        cvkit.draw_trail(out, self._trail)
        if rec.spout is not None:
            cvkit.draw_point(out, rec.spout, 6)

        if self.calibrate_box is not None or (
                self.calibrated_at is not None and rec.t - self.calibrated_at < 1.5):
            s = max(int(min(h, w) * 0.08), 8)
            cv2.rectangle(out, (w // 2 - s, h // 2 - s), (w // 2 + s, h // 2 + s),
                          TARGET, 2)
            cv2.putText(out, "MARKER SAMPLED" if self.calibrate_box is None
                        else "HOLD THE MARKER IN THE BOX", (w // 2 - s, h // 2 - s - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, TARGET, 1, cv2.LINE_AA)

        cvkit.banner(out, banner, colour, sub)
        label = f"{self.design}  |  {self.tempo:.2g}x  |  step {self.step_index + 1}/{n}"
        if fid is not None:
            label += f"  |  fidelity {fid:.0f}"
        cvkit.bottom_bar(out, label, rec.progress, TARGET if not self._done else GREEN)
        return out

    # ------------------------------------------------------------- reports
    def analyze(self, video_path, out_path=None,
                progress: Optional[Callable[[float], None]] = None) -> DrillReport:
        """Run the drill over a recorded clip; optionally write the HUD
        replay to ``out_path``."""
        clip = cvkit.run_clip(video_path, out_path,
                              lambda frame, t: self.process_frame(frame, t)[0],
                              progress)
        if clip.warning:
            self._warnings.append(clip.warning)
        rep = self.report()
        rep.annotated_path = clip.annotated_path
        return rep

    def report(self) -> DrillReport:
        """The drill so far (memoised per frame count, so a page that
        re-renders the same session costs nothing)."""
        key = (len(self._frames), self._done, self._cups.cup, self.source)
        if self._report_cache is not None and self._report_cache[0] == key:
            return self._report_cache[1]
        frames = list(self._frames)
        by_step: Dict[int, List[DrillFrame]] = defaultdict(list)
        run: List[DrillFrame] = []
        for f in frames:
            if f.running:
                by_step[f.step].append(f)
                run.append(f)
        scores = [self._score_step(i, s, by_step.get(i, [])) for i, s in enumerate(self.steps)]
        scored = [s for s in scores if s.fidelity is not None]
        if scored:
            wsum = sum(s.seconds for s in scored)
            overall = sum(s.fidelity * s.seconds for s in scored) / wsum
            if self.source == "touch":
                run = [f for f in run if not self.steps[f.step].is_break]
            tracked = (sum(1 for f in run if f.spout is not None) / len(run)
                       if run else 0.0)
        else:
            overall, tracked = None, 0.0
        rep = DrillReport(
            design=self.design, tempo=self.tempo, mode=self.tracker.mode,
            duration=frames[-1].t if frames else 0.0, finished=self._done,
            overall=None if overall is None else round(overall, 1),
            tracked=round(tracked, 3), steps=scores,
            tips=self._tips(scores, tracked, overall), frames=frames,
            trace=self.trace_image() if frames else None,
            warnings=list(self._warnings),
        )
        self._report_cache = (key, rep)
        return rep

    def _score_step(self, i: int, step: Step, fs: List[DrillFrame]) -> StepScore:
        """Score one step from its running frames (already filtered)."""
        _, _, r = self._cups.cup or (0, 0, 1)
        fixed = [f for f in fs if f.spout is not None and f.err is not None]
        sc = StepScore(index=i, name=step.name, primitive=step.primitive,
                       seconds=step.seconds, frames=len(fs),
                       tracked=(len(fixed) / len(fs)) if fs else 0.0,
                       mean_err=None, fidelity=None, target_amp=step.amp or None)
        if not fs:
            return sc
        notes = []
        if self.source == "touch" and step.is_break:
            lifted = sum(1 for f in fs if f.spout is None) / len(fs)
            sc.fidelity = round(100.0 * lifted, 1)
            sc.tracked = round(1.0 - lifted, 3)
            if lifted < 0.5:
                sc.note = "flow not cut - lift the spout off the glass"
            return sc
        if fixed:
            sc.mean_err = round(float(np.mean([f.err for f in fixed])), 3)
            sc.fidelity = _fidelity(sc.mean_err)
        else:
            sc.fidelity = 0.0
        if sc.tracked < TRACK_MIN:
            sc.fidelity = min(sc.fidelity, 50.0)
            notes.append(f"spout lost for {1 - sc.tracked:.0%} of the step")
        if step.wiggle and len(fixed) >= 8:
            self._score_wiggle(step, fixed, fs, r, sc, notes)
        if step.hold and not step.is_break and len(fixed) >= 4:
            pts = np.array([f.spout for f in fixed], dtype=np.float64) / max(r, 1)
            sc.drift = round(float(np.sqrt(np.sum(np.var(pts, axis=0)))), 3)
            if sc.drift > HOLD_DRIFT_MAX:
                notes.append("drifted during the hold")
        sc.note = "; ".join(notes)
        sc.fidelity = round(sc.fidelity, 1)
        return sc

    def _score_wiggle(self, step: Step, fixed: List[DrillFrame], fs: List[DrillFrame],
                      r: int, sc: StepScore, notes: List[str]) -> None:
        """Rate, rhythm, leaves and drift of a wiggle step against the
        route's own targets."""
        (ax, ay), (px, py) = step.axis()
        ts = [f.t for f in fixed]
        perp = [(f.spout[0] * px + f.spout[1] * py) / max(r, 1) for f in fixed]
        par = [(f.spout[0] * ax + f.spout[1] * ay) / max(r, 1) for f in fixed]
        o = analyze_oscillation(ts, perp)
        amp, hz = o.amplitude, o.frequency
        sc.wiggle_amp, sc.wiggle_hz = round(amp, 3), round(hz, 2)
        sc.target_hz = round(step.target_hz(self.tempo), 2)
        sc.target_leaves = len(step.path) - 1
        sc.leaves = o.reversals
        sc.steadiness = None if o.steadiness is None else round(o.steadiness, 1)
        sc.period_cv = None if o.period_cv is None else round(o.period_cv, 3)
        sc.amp_cv = None if o.amp_cv is None else round(o.amp_cv, 3)
        sc.periods = [round(p, 3) for p in o.periods]
        sc.extremes = [[round(t, 3), round(v, 4)] for t, v in o.extremes]
        span = ts[-1] - ts[0]
        if span > 0.3:
            sc.advance = round(float(np.polyfit(ts, par, 1)[0]), 4)
        length = math.hypot(step.path[-1][0] - step.path[0][0],
                            step.path[-1][1] - step.path[0][1])
        sc.target_advance = round(length / (step.seconds / self.tempo), 4)
        # Perfect following of a sampled zigzag measures ~0.6x the
        # design amplitude (triangle-wave RMS + tracker smoothing).
        if amp < 0.35 * step.amp:
            notes.append("wiggle too small")
        elif amp > 2.0 * step.amp:
            notes.append("wiggle too wide")
        else:
            verdict = rate_verdict(hz, sc.target_hz) if o.method == "turning-points" else None
            sc.rate_verdict = verdict
            if verdict == "slow" or (verdict is None and hz < 1.5 * self.tempo):
                notes.append(f"wiggle too slow ({hz:.1f} Hz, aim {sc.target_hz:.1f})")
            elif verdict == "fast":
                notes.append(f"wiggle too fast ({hz:.1f} Hz, aim {sc.target_hz:.1f})")
            elif (o.steadiness is not None and len(o.periods) >= 6
                  and o.steadiness < _RHYTHM_MIN):
                notes.append("uneven rhythm")
        finished = fs and fs[-1].progress >= 1.0
        if finished and sc.target_leaves and o.reversals < _LEAVES_MIN * sc.target_leaves:
            notes.append(f"too few leaves ({o.reversals} of {sc.target_leaves})")
        if (sc.advance is not None and sc.target_advance > 0.1
                and abs(sc.advance - sc.target_advance) > 0.4 * sc.target_advance):
            notes.append("drifted too fast" if sc.advance > sc.target_advance
                         else "drifted too slow")

    def _tips(self, scores: List[StepScore], tracked: float,
              overall: Optional[float]) -> List[str]:
        tips: List[str] = []
        if overall is None:
            return ["The drill never got going — bring the spout marker to "
                    "the blue start dot to begin each step."]
        if tracked < 0.6 and self.source == "touch":
            tips.append(
                "The spout left the glass for much of the drill. Keep the tip "
                "resting on the screen through every pouring step and lift "
                "only where the route says STOP or LIFT.")
        elif tracked < 0.6:
            tips.append(
                "Tracking lost the spout for much of the drill. Use a brighter "
                "marker (blue or green tape on the spout), even light, and "
                "keep the marker facing the camera — or re-calibrate the "
                "marker colour from the camera.")
        if any("flow not cut" in s.note for s in scores):
            tips.append("You kept pouring through a stop: every element needs "
                        "its own clean cut — lift the spout fully, then re-drop.")
        worst = sorted([s for s in scores if s.fidelity is not None
                        and s.primitive in _PRIM_TIPS],
                       key=lambda s: s.fidelity)[:2]
        for s in worst:
            if s.fidelity < 70:
                tips.append(_PRIM_TIPS[s.primitive])
        wig = [s for s in scores if s.primitive == "wiggle" and s.wiggle_hz is not None]
        for s in wig:
            if "wiggle too small" in s.note:
                tips.append("Your wiggle was too subtle to print leaves — "
                            "aim for ~1 cm side to side from the wrist.")
                break
            if "wiggle too wide" in s.note:
                tips.append("The wiggle was flailing — smaller, wrist-only "
                            "swings; the arm only drifts.")
                break
            if "wiggle too slow" in s.note:
                tips.append(f"Wiggle faster — this route wants about "
                            f"{s.target_hz:.1f} swings a second at this tempo; "
                            "a quicker, smaller wrist flick stacks crisp leaves.")
                break
            if "wiggle too fast" in s.note:
                tips.append(f"Wiggle a touch slower — about {s.target_hz:.1f} Hz "
                            "here, so every leaf has time to print.")
                break
        if any("uneven rhythm" in s.note for s in wig):
            s = next(s for s in wig if "uneven rhythm" in s.note)
            tips.append(f"Your wiggle rate wandered (rhythm {s.steadiness:.0f}/100, "
                        f"{steadiness_label(s.steadiness)}). Count one leaf per "
                        "beat with the metronome in the wiggle lab and keep the "
                        "wrist loose.")
        if any("too few leaves" in s.note for s in wig):
            tips.append("Wiggle for the whole drift — stopping early leaves a "
                        "bare stem.")
        if any("drifted too fast" in s.note for s in wig):
            tips.append("The arm drifted too fast for the wiggle: slow the walk "
                        "toward you so the leaves stack instead of stretch.")
        elif any("drifted too slow" in s.note for s in wig):
            tips.append("The arm barely moved during the wiggle: keep a steady "
                        "drift with the ghost so the leaves march up the cup.")
        if any("drifted during the hold" in s.note for s in scores):
            tips.append("You drifted while holding a drop: anchor the elbow "
                        "against your side and let the cup hand level.")
        if overall >= 85 and self.tempo < 1.0:
            tips.append("Clean at this tempo — raise it toward 1.0x, then "
                        "pour it for real and grade the cup in 🎯 Analyze.")
        elif overall >= 85:
            tips.append("Route learned. Pour it for real: film it in the "
                        "🎥 Video Pour Coach and grade the cup in 🎯 Analyze.")
        elif overall < 50 and self.tempo > 0.6:
            tips.append("Slow the tempo to 0.5x and drill the route dry until "
                        "the ghost stops getting away from you.")
        if not tips:
            tips.append("Solid drill — repeat it three times in a row at this "
                        "tempo before speeding up.")
        return tips

    def trace_image(self) -> Optional[np.ndarray]:
        """RGB picture of your spout path over the ideal route."""
        if self._cups.cup is None:
            return None
        cx, cy, r = self._cups.cup
        if self.source == "touch":
            base = np.full((TOUCH_FRAME, TOUCH_FRAME, 3), (30, 24, 20), np.uint8)
            cv2.circle(base, (cx, cy), r, (70, 60, 50), -1, cv2.LINE_AA)
        elif self._last_small is not None:
            base = (self._last_small * 0.35).astype(np.uint8)
        else:
            base = np.full((480, 640, 3), 45, np.uint8)
        cv2.circle(base, (cx, cy), r, (200, 200, 200), 1, cv2.LINE_AA)
        cvkit.draw_paths(base, [[self._px(p) for p in s.path] for s in self.steps
                                if not s.is_break], GHOST, 2, max(int(r * 0.12), 4))
        if len(self._path_px) >= 2:
            cv2.polylines(base, [np.array(list(self._path_px), np.int32)], False, _USER,
                          2, cv2.LINE_AA)
        cv2.putText(base, "ideal route", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    GHOST, 1, cv2.LINE_AA)
        cv2.putText(base, "your spout", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    _USER, 1, cv2.LINE_AA)
        return cv2.cvtColor(base, cv2.COLOR_BGR2RGB)


def _fidelity(mean_err: float) -> float:
    over = max(0.0, mean_err - _FIDELITY_FREE)
    return round(100.0 * min(max(1.0 - over / _FIDELITY_SPAN, 0.0), 1.0), 1)


_ROUTE_IMAGES: Dict[Tuple, np.ndarray] = {}


def render_route(steps: Sequence[Step], size: int = 480) -> np.ndarray:
    """RGB preview of a whole route on a blank cup, steps numbered — the
    map you study before picking up the pitcher. Memoised per route shape."""
    sig = (size, tuple((s.primitive, tuple(s.path)) for s in steps))
    hit = _ROUTE_IMAGES.get(sig)
    if hit is not None:
        return hit
    img = np.full((size, size, 3), (30, 24, 20), np.uint8)
    cx = cy = size // 2
    r = int(size * 0.42)
    cv2.circle(img, (cx, cy), r, (70, 60, 50), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(img, "far side", (cx - 30, cy - r - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(img, "handle / you", (cx - 45, cy + r + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)

    def px(p: Point) -> Tuple[int, int]:
        return int(round(cx + p[0] * r)), int(round(cy + p[1] * r))

    k = 0
    for s in steps:
        if s.is_break:
            continue
        k += 1
        pts = [px(p) for p in s.path]
        cvkit.draw_paths(img, [pts], GHOST, 2, max(int(r * 0.12), 4))
        if len(pts) > 1:
            cv2.circle(img, pts[0], 4, TARGET, -1, cv2.LINE_AA)
        anchor = pts[0]
        cv2.putText(img, str(k), (anchor[0] + 6, anchor[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TARGET, 1, cv2.LINE_AA)
    out = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if len(_ROUTE_IMAGES) > 64:
        _ROUTE_IMAGES.clear()
    _ROUTE_IMAGES[sig] = out
    return out
