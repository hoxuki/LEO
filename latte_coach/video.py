"""
video.py — Pour Video Coach: per-frame pour tracking + HUD rendering.

Classical CV per frame: Hough for the cup, adaptive brightness for foam fill
(bloom rate → flow cues), frame differencing for the pour point (its
side-to-side oscillation → wiggle cues, judged against the design's own
target rate and scored for rhythm consistency), plus a ghost overlay of the
design's ideal pour path. ``analyze`` processes a recorded video; the
stateful ``process_frame`` also drives the live WebRTC mode. Orientation
assumption: camera looks down with the handle toward the barista, so the
back of the cup is the top of the frame.

Frame preparation, cup tracking, HUD chrome and clip walking come from
``latte_coach.cvkit`` (shared with the spout trainer); wiggle analysis
from ``latte_coach.oscillation``.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from latte_coach import cvkit
from latte_coach.coach import LatteArtCoach, working_image
from latte_coach.cvkit import (  # noqa: F401  (re-exported for older callers)
    AMBER, GHOST, GREEN, INFO, K3, PROCESS_WIDTH, SAMPLE_FPS, TARGET,
    CupTracker, Layer, Writer as _Writer,
)
from latte_coach.oscillation import (  # noqa: F401  (shared analyser)
    Oscillation, OscillationTracker, estimate_oscillation, rate_verdict,
    steadiness_label, wiggle_cue,
)

# Cue thresholds (fractions of cup radius / fill-fraction per second).
_FLOW_POURING = 0.004      # motion energy below this = not pouring
_FLOW_TOO_HOT = 0.10       # integration-phase motion above this = too hard
_WIGGLE_MIN = 0.035        # min oscillation amplitude (of r) for wiggle designs
_WIGGLE_MAX = 0.30         # above this the wiggle is flailing
_STEADY_MAX = 0.08         # non-wiggle designs should stay under this
_AIM_TOL = 0.22            # pour-point distance (of r) before the aim arrow
_WIGGLE_FLOOR = 0.015      # of r: below this the pour point is "still"
_CUE_HOLD_FRAMES = 3       # a wiggle cue must persist this long to show
DEFAULT_WIGGLE_HZ = 3.0    # when a design's route holds no wiggle


def _zigzag(x: float, y0: float, y1: float, amp: float, steps: int = 8):
    """Rosetta-style oscillation path in cup coordinates."""
    return [(x + (amp if i % 2 == 0 else -amp), y0 + (y1 - y0) * i / steps)
            for i in range(steps + 1)]


# Per-design guidance in cup coordinates: x right, y down, units of cup
# radius, origin at cup centre. "Back of the cup" = negative y (top of frame).
#   bloom_path — where the spout should be as the bloom progresses (lerped).
#   ghost      — polylines to draw as the ideal pour path; single point = dot.
_GUIDES: Dict[str, Dict] = {
    "Monk's Head": dict(
        wiggle=False,
        bloom_path=((0.0, 0.0), (0.0, 0.0)),
        finish_target=(0.0, 0.0),
        ghost=[[(0.0, 0.0)]],
        bloom_rate=(0.030, 0.170),
        bloom_text="FLOOD AT CENTRE - HOLD POSITION",
        finish_text="CUT CLEANLY - LIFT AND STOP",
    ),
    "Heart": dict(
        wiggle=False,
        bloom_path=((0.0, 0.0), (0.0, 0.0)),
        finish_target=(0.0, 0.6),
        ghost=[[(0.0, 0.0)], [(0.0, -0.45), (0.0, 0.7)]],
        bloom_rate=(0.030, 0.170),
        bloom_text="BLOOM AT CENTRE - STEADY FLOW",
        finish_text="LIFT + THIN STREAM - PULL THROUGH",
    ),
    "Tulip": dict(
        wiggle=False,
        bloom_path=((0.0, 0.3), (0.0, -0.15)),
        finish_target=(0.0, -0.2),
        ghost=[[(0.0, 0.35)], [(0.0, 0.0)], [(0.0, -0.3)],
               [(0.0, 0.6), (0.0, -0.55)]],
        bloom_rate=(0.020, 0.150),
        bloom_text="STACK DROPS - FULL STOPS BETWEEN",
        finish_text="LIFT + PULL THROUGH THE STACK",
    ),
    "Rosetta": dict(
        wiggle=True,
        bloom_path=((0.0, -0.35), (0.0, 0.45)),
        finish_target=(0.0, 0.55),
        ghost=[_zigzag(0.0, -0.35, 0.5, 0.14), [(0.0, 0.6), (0.0, -0.5)]],
        bloom_rate=(0.030, 0.180),
        bloom_text="WIGGLE + DRIFT BACK TO FRONT",
        finish_text="LIFT + DRAW THE STEM THROUGH",
    ),
    "Swan": dict(
        wiggle=True,
        bloom_path=((-0.3, -0.2), (-0.3, 0.35)),
        finish_target=(0.15, -0.35),
        ghost=[_zigzag(-0.3, -0.25, 0.35, 0.12),
               [(-0.15, 0.45), (0.2, 0.25), (0.3, -0.1), (0.15, -0.35)],
               [(0.1, -0.45)]],
        bloom_rate=(0.030, 0.180),
        bloom_text="WIGGLE THE WING ON ONE HALF",
        finish_text="THIN STREAM - DRAW NECK, DROP HEAD",
    ),
    "Seahorse": dict(
        wiggle=True,
        bloom_path=((0.0, -0.25), (0.0, 0.35)),
        finish_target=(0.1, -0.35),
        ghost=[_zigzag(-0.05, -0.2, 0.4, 0.11),
               [(0.0, 0.5), (0.25, 0.15), (0.2, -0.25)], [(0.1, -0.4)]],
        bloom_rate=(0.030, 0.180),
        bloom_text="SMALL ROSETTA - CURL THE TAIL",
        finish_text="TIGHT NECK CURVE + SNOUT PULL",
    ),
    "Rabbit": dict(
        wiggle=False,
        bloom_path=((0.0, 0.25), (0.0, 0.25)),
        finish_target=(0.0, -0.35),
        ghost=[[(0.0, 0.25)], [(-0.13, -0.2), (-0.22, -0.62)],
               [(0.13, -0.2), (0.22, -0.62)], [(0.0, 0.72)]],
        bloom_rate=(0.030, 0.170),
        bloom_text="MONK'S HEAD BODY - LOWER CENTRE",
        finish_text="THIN STREAM - DRAW EARS, DOT TAIL",
    ),
}

VIDEO_DESIGNS = list(_GUIDES)


def wiggle_target_hz(design: str, tempo: float = 1.0) -> float:
    """The design's wiggle rate from its route (the pro corpus / library),
    or the 3 Hz rule of thumb when the route holds no wiggle."""
    try:
        from latte_coach.spout import route_wiggle_target
        target = route_wiggle_target(design, tempo)
    except Exception:
        target = None
    if target and target.get("hz"):
        return float(target["hz"])
    return DEFAULT_WIGGLE_HZ


@dataclass
class FrameRecord:
    t: float
    phase: str
    fill: float
    flow: float
    rate: Optional[float]
    pour_point: Optional[Tuple[int, int]]
    wiggle_amp: float          # fraction of cup radius
    wiggle_freq: float         # Hz
    aim_err: Optional[float]   # pour-point offset from target, fraction of r
    primary_text: str = ""
    warn: bool = False
    secondary_text: str = ""
    wiggle_steady: Optional[float] = None    # 0-100 rhythm steadiness (session so far)
    wiggle_leaves: int = 0                   # reversals counted so far


@dataclass
class PourReport:
    design: str
    duration: float
    frames: List[FrameRecord]
    events: List[str]
    tips: List[str]
    final_scores: Optional[Dict]
    annotated_path: Optional[str]
    keyframes: List[np.ndarray] = field(default_factory=list)   # RGB stills
    warnings: List[str] = field(default_factory=list)
    final_pattern: Optional[str] = None          # NN read of the final frame
    final_pattern_confidence: float = 0.0
    wiggle_summary: Optional[dict] = None        # Oscillation.as_dict() + target
    target_hz: Optional[float] = None


_FINAL_WINDOW = 24           # the final score reads the sharpest of the last N sampled frames


class _FinalWindow:
    """The sharpest of the last ``size`` frames pushed (the earliest on a
    tie, as ``max`` over the window would pick), held as a monotonic queue:
    a frame is dropped as soon as a newer, sharper one arrives, since it can
    never be the pick again — usually only a handful are held. If the held
    frames still pass ``MAX_BYTES`` (a steadily blurring tail of 4K
    frames), the oldest are shrunk to the grader's working width with
    ``coach.working_image``, which the grader applies anyway, so the CV
    grade is unchanged. The shipped deque held 24 raw frames: ~150 MB at
    1080p and ~600 MB at 4K on a 1 GB host."""

    MAX_BYTES = 32 << 20

    def __init__(self, size: int, width: int = LatteArtCoach().target_width):
        self.size, self.width = size, width
        self._q: deque = deque()            # (seq, sharpness, frame), sharpness non-increasing

    def push(self, seq: int, sharp: float, frame: np.ndarray) -> None:
        q = self._q
        while q and q[0][0] <= seq - self.size:
            q.popleft()
        while q and q[-1][1] < sharp:
            q.pop()
        q.append((seq, sharp, frame))
        total = sum(f.nbytes for _, _, f in q)
        for i in range(len(q)):             # oldest first
            if total <= self.MAX_BYTES:
                break
            s_, sh, f = q[i]
            if f.shape[1] > self.width:
                small = working_image(f, self.width)
                total -= f.nbytes - small.nbytes
                q[i] = (s_, sh, small)

    def held_bytes(self) -> int:
        return sum(f.nbytes for _, _, f in self._q)

    def best(self) -> Optional[np.ndarray]:
        return self._q[0][2] if self._q else None


class PourVideoCoach:
    """Stateful per-frame pour tracker + HUD renderer for one session."""

    def __init__(self, design: str = "Heart", target_hz: Optional[float] = None):
        self.design = design if design in _GUIDES else "Heart"
        self.guide = _GUIDES[self.design]
        self.target_hz = (float(target_hz) if target_hz
                          else (wiggle_target_hz(self.design) if self.guide["wiggle"] else None))
        self._cups = CupTracker()
        self._baseline: Optional[float] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._last_gray: Optional[np.ndarray] = None
        self._fill = 0.0
        self._flow = 0.0
        self._pt: Optional[Tuple[int, int]] = None
        self._pt_t = -10.0
        self._pt_gray: Optional[float] = None       # the stream's brightness, remembered
        self._fill_hist: deque = deque(maxlen=64)
        self._osc = OscillationTracker(window_s=1.4)
        self._trail: deque = deque(maxlen=14)
        # Bounded so an open-ended live session can't grow without limit
        # (10k records ≈ 13 min at the ~12.5 fps processing rate).
        self._frames: deque = deque(maxlen=10_000)
        self._warnings: List[str] = []
        self._ghost_cache: Optional[Tuple[Tuple, Layer]] = None
        self._mask_cache: Optional[Tuple] = None
        self._cue_pending: Optional[str] = None
        self._cue_count = 0
        self._cue_shown: str = ""
        self._report_cache: Optional[Tuple[int, PourReport]] = None

    # ------------------------------------------------------------ helpers
    def _cup_px(self, unit: Tuple[float, float]) -> Tuple[int, int]:
        cx, cy, r = self._cups.cup
        return int(cx + unit[0] * r), int(cy + unit[1] * r)

    def _masks(self, shape: Tuple[int, int]):
        """(cup mask, wide mask, cup pixel count, cup bool) — cached per cup+shape."""
        key = (self._cups.cup, shape)
        if self._mask_cache is None or self._mask_cache[0] != key:
            cx, cy, r = self._cups.cup
            cup = np.zeros(shape, np.uint8)
            cv2.circle(cup, (cx, cy), r, 255, -1)
            wide = np.zeros(shape, np.uint8)
            cv2.circle(wide, (cx, cy), int(r * 1.1), 255, -1)
            self._mask_cache = (key, cup, wide,
                                max(int(np.count_nonzero(cup)), 1), cup > 0)
        return self._mask_cache[1:]

    def _target(self, phase: str) -> Tuple[int, int]:
        g = self.guide
        if phase == "finish":
            return self._cup_px(g["finish_target"])
        if phase == "bloom":
            (x0, y0), (x1, y1) = g["bloom_path"]
            p = min(1.0, max(0.0, (self._fill - 0.05) / 0.50))
            return self._cup_px((x0 + (x1 - x0) * p, y0 + (y1 - y0) * p))
        return self._cup_px((0.0, 0.0))

    def _wiggle(self, t: float) -> Oscillation:
        """Recent pour-point oscillation (amplitude in px)."""
        return self._osc.window()

    def _pour_point(self, motion: np.ndarray, gray: np.ndarray,
                    r: int) -> Optional[Tuple[int, int]]:
        """The moving milk stream among the motion blobs. Only COMPACT blobs
        count as a stream (the expanding bloom's rim is a thin ring with a
        huge bounding box); among those, prefer the one that is bright in
        the current frame (milk, not the crema it just left) and closest
        to the last pour point. With no compact blob at all, fall back to
        the biggest region so tracking never goes dark."""
        n, _, stats, cents = cv2.connectedComponentsWithStats(motion, 8)
        if n <= 1:
            return None
        best_i, best_score, best_gray = None, -1.0, 0.0
        fallback_i, fallback_area = None, -1
        h, w = gray.shape
        for i in range(1, n):
            x, y, bw, bh, area = (int(v) for v in stats[i])
            if area > fallback_area:
                fallback_i, fallback_area = i, area
            if area < 20:
                continue
            compact = area / max(bw * bh, 1)
            if compact < 0.4 or math.hypot(bw, bh) > 0.35 * r:
                continue                                  # a rim, not a stream
            cx, cy = float(cents[i][0]), float(cents[i][1])
            gx, gy = min(max(int(cx), 0), w - 1), min(max(int(cy), 0), h - 1)
            g = float(gray[gy, gx])
            # Frame differencing lights up both where the stream IS and where
            # it WAS: the stream's own brightness (remembered from the last
            # fix, else "the brightest thing") tells the two apart.
            if self._pt_gray is None:
                look = g / 255.0
            else:
                look = 1.0 - min(abs(g - self._pt_gray), 64.0) / 64.0
            score = 2.0 * look + compact
            if self._pt is not None:
                d = math.hypot(cx - self._pt[0], cy - self._pt[1])
                if d < 0.6 * r:
                    score += 0.5 * (1.0 - d / (0.6 * r))  # continuity, as a tie-break
            if score > best_score:
                best_i, best_score, best_gray = i, score, g
        i = best_i if best_i is not None else fallback_i
        if i is None:
            return None
        if best_i is not None:
            self._pt_gray = (best_gray if self._pt_gray is None
                             else 0.8 * self._pt_gray + 0.2 * best_gray)
        return int(cents[i][0]), int(cents[i][1])

    # ------------------------------------------------------------ analysis
    def process_frame(self, frame_bgr: np.ndarray, t: float):
        """Update tracker state with one frame; return (annotated, record)."""
        frame = cvkit.downscale(frame_bgr)
        gray = cvkit.to_gray(frame)
        h, w = gray.shape
        self._last_gray = gray

        cx, cy, r = self._cups.update(gray, t)
        if self._cups.estimated and not self._warnings:
            self._warnings.append(
                "Cup rim not detected — using a centred estimate. Film "
                "more top-down with even lighting for better tracking.")
        cup_mask, wide_mask, cup_px_count, cup_bool = self._masks((h, w))
        if self._osc.floor == 0.0:
            self._osc.floor = _WIGGLE_FLOOR * r

        # Foam fill fraction (adaptive: crema baseline + Otsu floor).
        px = gray[cup_bool]
        if self._baseline is None:
            self._baseline = float(np.percentile(px, 30))
        otsu_thr, _ = cv2.threshold(px.reshape(-1, 1), 0, 255,
                                    cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(float(otsu_thr), self._baseline + 28.0)
        fill_raw = float(np.count_nonzero(px >= thr)) / len(px)
        self._fill = 0.65 * self._fill + 0.35 * fill_raw
        self._fill_hist.append((t, self._fill))

        # Bloom rate: fill change against the oldest sample ~0.4-1.6 s back.
        rate: Optional[float] = None
        old = [(tt, f) for tt, f in self._fill_hist if 0.4 <= t - tt <= 1.6]
        if old:
            tt, f = old[0]
            rate = (self._fill - f) / (t - tt)

        # Pour point + flow from frame differencing.
        flow_raw, pour_pt = 0.0, None
        if self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            diff = cv2.GaussianBlur(diff, (7, 7), 0)
            _, motion = cv2.threshold(diff, 16, 255, cv2.THRESH_BINARY)
            motion = cv2.bitwise_and(motion, wide_mask)
            motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, K3)
            area = int(np.count_nonzero(motion))
            flow_raw = area / cup_px_count
            if area >= 50:
                pour_pt = self._pour_point(motion, gray, r)
        self._prev_gray = gray
        self._flow = 0.6 * self._flow + 0.4 * flow_raw

        if pour_pt is not None:
            self._osc.push(t, float(pour_pt[0]))     # raw: the swing must not be smoothed away
            if self._pt is not None and \
                    math.hypot(pour_pt[0] - self._pt[0],
                               pour_pt[1] - self._pt[1]) < 0.6 * r:
                pour_pt = (int(0.5 * (pour_pt[0] + self._pt[0])),
                           int(0.5 * (pour_pt[1] + self._pt[1])))
            self._pt, self._pt_t = pour_pt, t
            self._trail.append(pour_pt)
        elif self._pt is not None and t - self._pt_t > 0.5:
            self._pt = None

        osc = self._wiggle(t)
        amp = osc.amplitude / max(r, 1)
        freq = osc.frequency

        phase = ("integrate" if self._fill < 0.05
                 else "bloom" if self._fill < 0.55 else "finish")
        target = self._target(phase)
        aim_err = None
        if self._pt is not None:
            aim_err = math.hypot(self._pt[0] - target[0],
                                 self._pt[1] - target[1]) / max(r, 1)

        primary, warn, secondary = self._cues(phase, rate, osc, amp, aim_err)
        session = self._osc.session() if self.guide["wiggle"] else None
        rec = FrameRecord(t=t, phase=phase, fill=self._fill, flow=self._flow,
                          rate=rate, pour_point=self._pt, wiggle_amp=amp,
                          wiggle_freq=freq, aim_err=aim_err,
                          primary_text=primary, warn=warn,
                          secondary_text=secondary,
                          wiggle_steady=(session.steadiness if session else None),
                          wiggle_leaves=(session.reversals if session else 0))
        self._frames.append(rec)
        annotated = self._draw_hud(frame, rec, target)
        return annotated, rec

    def _held_cue(self, cue: Optional[str]) -> str:
        """Show a wiggle cue only once it has persisted a few frames (the
        1.4 s window holds ~4 cycles, so single-frame verdicts flicker)."""
        if cue == self._cue_pending:
            self._cue_count += 1
        else:
            self._cue_pending, self._cue_count = cue, 1
        if self._cue_count >= _CUE_HOLD_FRAMES:
            self._cue_shown = cue or ""
        return self._cue_shown

    def _cues(self, phase, rate, osc: Oscillation, amp: float, aim_err):
        g = self.guide
        pouring = self._flow >= _FLOW_POURING
        warn = False
        secondary = ""

        if phase == "integrate":
            primary = "INTEGRATE - THIN STEADY STREAM, ~5 CM HIGH"
            if pouring and self._flow > _FLOW_TOO_HOT:
                primary, warn = "EASE OFF - GENTLE STREAM WHILE FILLING", True
        elif phase == "bloom":
            lo, hi = g["bloom_rate"]
            primary = g["bloom_text"]
            if pouring and rate is not None:
                if rate < lo:
                    primary, warn = "POUR FASTER - OPEN THE FLOW", True
                elif rate > hi:
                    primary, warn = "SLOW DOWN - EASE THE FLOW", True
                else:
                    primary = "GOOD FLOW - KEEP IT UP"
            if g["wiggle"] and pouring:
                _, _, r = self._cups.cup
                scaled = Oscillation(amp, osc.frequency, osc.cycles, osc.reversals,
                                     periods=osc.periods, period_cv=osc.period_cv,
                                     steadiness=osc.steadiness, n=osc.n,
                                     method=osc.method)
                secondary = self._held_cue(
                    wiggle_cue(scaled, self.target_hz, _WIGGLE_MIN, _WIGGLE_MAX))
            elif not g["wiggle"] and pouring and amp > _STEADY_MAX:
                secondary = "HOLD STEADY - NO WIGGLE HERE"
        else:
            primary = g["finish_text"]

        if pouring and aim_err is not None and aim_err > _AIM_TOL:
            if not secondary:
                secondary = "AIM AT THE MARKER"
        return primary, warn, secondary

    # ------------------------------------------------------------- drawing
    def _ghost_layer(self, shape) -> Layer:
        key = (self._cups.cup, shape[:2])
        if self._ghost_cache is not None and self._ghost_cache[0] == key:
            return self._ghost_cache[1]
        layer = np.zeros(shape, np.uint8)
        _, _, r = self._cups.cup
        cvkit.draw_paths(layer, [[self._cup_px(p) for p in path]
                                 for path in self.guide["ghost"]],
                         GHOST, 2, max(int(r * 0.13), 4))
        self._ghost_cache = (key, Layer.of(layer))
        return self._ghost_cache[1]

    def _draw_hud(self, frame: np.ndarray, rec: FrameRecord,
                  target: Tuple[int, int]) -> np.ndarray:
        cx, cy, r = self._cups.cup
        out = self._ghost_layer(frame.shape).blend_onto(frame, 0.5)

        cv2.circle(out, (cx, cy), r, cvkit.WHITE, 1, cv2.LINE_AA)
        cv2.drawMarker(out, target, TARGET, cv2.MARKER_CROSS, 18, 2)
        cv2.circle(out, target, 9, TARGET, 1, cv2.LINE_AA)

        cvkit.draw_trail(out, self._trail)
        if rec.pour_point is not None:
            cvkit.draw_point(out, rec.pour_point, 5)
            if rec.aim_err is not None and rec.aim_err > _AIM_TOL:
                cv2.arrowedLine(out, rec.pour_point, target, AMBER, 2,
                                cv2.LINE_AA, tipLength=0.25)

        # Top banner: primary cue, colour-coded.
        colour = AMBER if rec.warn else (
            GREEN if rec.primary_text.startswith("GOOD") else INFO)
        cvkit.banner(out, rec.primary_text, colour, rec.secondary_text or None)

        # Bottom bar: phase + fill progress (+ wiggle meter for wiggle designs).
        label = f"{self.design}  |  {rec.phase.upper()}  |  fill {rec.fill:.0%}"
        if self.guide["wiggle"] and rec.wiggle_amp > 0:
            label += f"  |  wiggle {rec.wiggle_amp:.2f}R @ {rec.wiggle_freq:.1f}Hz"
            if self.target_hz:
                label += f" (aim {self.target_hz:.1f})"
            if rec.wiggle_steady is not None:
                label += f"  rhythm {rec.wiggle_steady:.0f}"
        cvkit.bottom_bar(out, label, rec.fill, GREEN)
        return out

    # ------------------------------------------------------------- session
    def analyze(self, video_path, out_path=None,
                progress: Optional[Callable[[float], None]] = None,
                engine=None) -> PourReport:
        """Process a recorded pour video; returns the report (and writes the
        HUD-annotated video to ``out_path`` when possible). ``engine`` is
        the photo grader for the final frame (default: the shared hybrid
        engine when a checkpoint exists, else the CV grader)."""
        keyframes: List[np.ndarray] = []
        state = {"last_phase": None, "last_annotated": None, "last_raw": None,
                 "n_frames": 0, "step": 1, "seq": 0}
        finals = _FinalWindow(_FINAL_WINDOW)

        def process(frame, t):
            annotated, rec = self.process_frame(frame, t)
            if rec.phase != state["last_phase"] and len(keyframes) < 6:
                keyframes.append(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                state["last_phase"] = rec.phase
            state["last_annotated"] = annotated
            return annotated

        def on_open(src_fps, n_frames, step):
            state["n_frames"], state["step"] = n_frames, step

        def on_frame(idx, t, raw, annotated):
            # the final score reads the sharpest of the last few sampled
            # frames. Only frames that can still be among them are scored
            # (the container's frame count says where the tail starts), and
            # the window holds only frames that can still win (_FinalWindow).
            state["seq"] += 1
            state["last_raw"] = raw
            n, step = state["n_frames"], state["step"]
            if n > 0 and idx < n - (_FINAL_WINDOW + 1) * step:
                return
            # sharpness from the working-size grey process_frame computed
            finals.push(state["seq"], cvkit.sharpness(self._last_gray), raw)

        clip = cvkit.run_clip(video_path, out_path, process, progress,
                              on_frame=on_frame, on_open=on_open)
        if state["last_annotated"] is not None:
            keyframes.append(cv2.cvtColor(state["last_annotated"], cv2.COLOR_BGR2RGB))

        final_scores = None
        final_pattern, final_conf = None, 0.0
        best = finals.best()
        if best is None and state["last_raw"] is not None:
            # the container over-reported its length and the tail was never
            # reached: read the last frame rather than nothing
            best = working_image(state["last_raw"], LatteArtCoach().target_width)
        if best is not None:
            if engine is None:
                try:
                    from latte_coach.model import load_coach
                    engine = load_coach()
                except Exception:
                    engine = None
            engine = engine or LatteArtCoach()
            result = engine.analyze_photo_direct(best)
            if "error" not in result and "engine_note" not in result:
                final_scores = result
                final_pattern = result.get("pattern_identified")
                final_conf = float(result.get("pattern_confidence", 0.0))
            elif "pattern_identified" in result:       # NN estimate only
                final_pattern = result.get("pattern_identified")
                final_conf = float(result.get("pattern_confidence", 0.0))

        if clip.warning:
            self._warnings.append(clip.warning.replace(
                ".", "; showing annotated keyframes instead.", 1))
        rep = self._build_report(list(self._frames), clip.duration)
        rep.final_scores = final_scores
        rep.annotated_path = clip.annotated_path
        rep.keyframes = keyframes
        rep.final_pattern = final_pattern
        rep.final_pattern_confidence = final_conf
        return rep

    def session_report(self) -> PourReport:
        """Summarise a live session driven through ``process_frame`` (no
        video file involved): coaching timeline + takeaways only. Cached
        per frame count, so a page that re-renders costs nothing."""
        n = len(self._frames)
        if self._report_cache is not None and self._report_cache[0] == n:
            return self._report_cache[1]
        frames = list(self._frames)
        rep = self._build_report(frames, frames[-1].t if frames else 0.0)
        if not frames:
            rep.tips = []
        self._report_cache = (n, rep)
        return rep

    def _build_report(self, frames: List[FrameRecord], duration: float) -> PourReport:
        summary = None
        if self.guide["wiggle"]:
            s = self._osc.session()
            if s.measured:
                _, _, r = self._cups.cup or (0, 0, 1)
                summary = s.as_dict()
                summary["amplitude"] = round(s.amplitude / max(r, 1), 4)
                summary["drift"] = round(s.drift / max(r, 1), 4)
                summary["extremes"] = [[t, round(v / max(r, 1), 4)] for t, v in summary["extremes"]]
                summary["target_hz"] = self.target_hz
                summary["verdict"] = rate_verdict(s.frequency, self.target_hz)
                summary["label"] = steadiness_label(s.steadiness)
        return PourReport(
            design=self.design, duration=duration, frames=frames,
            events=self._build_events(frames), tips=self._build_tips(frames),
            final_scores=None, annotated_path=None, warnings=list(self._warnings),
            wiggle_summary=summary, target_hz=self.target_hz,
        )

    # ------------------------------------------------------------- summary
    @staticmethod
    def _build_events(frames) -> List[str]:
        def fmt(sec: float) -> str:
            return f"{int(sec // 60)}:{int(sec % 60):02d}"

        events, cur, start, last_t = [], None, 0.0, 0.0
        for rec in frames:
            issue = rec.primary_text if rec.warn else (rec.secondary_text or None)
            if issue != cur:
                if cur and last_t - start >= 0.6:
                    events.append(f"{fmt(start)}-{fmt(last_t)}  {cur}")
                cur, start = issue, rec.t
            last_t = rec.t
        if cur and last_t - start >= 0.6:
            events.append(f"{fmt(start)}-{fmt(last_t)}  {cur}")
        return events

    def _build_tips(self, frames) -> List[str]:
        g = self.guide
        tips: List[str] = []
        bloom = [f for f in frames
                 if f.phase == "bloom" and f.flow >= _FLOW_POURING]
        rated = [f for f in bloom if f.rate is not None]
        if rated:
            lo, hi = g["bloom_rate"]
            slow = sum(1 for f in rated if f.rate < lo) / len(rated)
            fast = sum(1 for f in rated if f.rate > hi) / len(rated)
            if slow > 0.4:
                tips.append(
                    "Most of your bloom was under-poured. Commit to the flood: "
                    "drop the spout to the surface, open the flow, and keep the "
                    "cup tilted so the foam floats instead of sinking.")
            if fast > 0.3:
                tips.append(
                    "You flooded too hard for stretches of the bloom — the "
                    "pattern washes out. Ease the tilt of the pitcher; control "
                    "flow with pitcher angle, not wrist height.")
        if g["wiggle"] and bloom:
            amps = [f.wiggle_amp for f in bloom if f.wiggle_amp > 0]
            if amps and float(np.mean(amps)) < _WIGGLE_MIN:
                tips.append(
                    "Your oscillation was too subtle to stack leaves. Drill the "
                    "wrist wiggle away from the machine: ~1 cm side-to-side at "
                    f"about {self.target_hz or DEFAULT_WIGGLE_HZ:.0f} Hz, from the "
                    "wrist — the arm only drifts backward.")
            s = self._osc.session()
            if s.measured and s.method == "turning-points":
                verdict = rate_verdict(s.frequency, self.target_hz)
                if verdict == "slow":
                    tips.append(
                        f"You averaged {s.frequency:.1f} Hz; this design wants about "
                        f"{self.target_hz:.1f} — a quicker, smaller wrist flick "
                        "stacks more leaves in the same drift.")
                elif verdict == "fast":
                    tips.append(
                        f"You averaged {s.frequency:.1f} Hz against a target of "
                        f"{self.target_hz:.1f} — slow the wrist so each leaf has "
                        "time to print.")
                if s.steadiness is not None and s.steadiness < 60:
                    tips.append(
                        f"Your wiggle rate wandered (rhythm {s.steadiness:.0f}/100, "
                        f"{steadiness_label(s.steadiness)}). Count one leaf per beat "
                        "— the Spout Trainer's wiggle lab has a metronome for it.")
        if not g["wiggle"]:
            amps = [f.wiggle_amp for f in bloom if f.wiggle_amp > 0]
            if amps and float(np.mean(amps)) > _STEADY_MAX:
                tips.append(
                    f"The {self.design} needs a stationary spout, but your pour "
                    "point oscillated. Anchor your elbow against your side and "
                    "let the cup hand do the levelling.")
        errs = [f.aim_err for f in frames
                if f.aim_err is not None and f.flow >= _FLOW_POURING]
        if errs and float(np.mean(errs)) > 0.3:
            tips.append(
                "Your pour point drifted well off the target zone. Before "
                "pouring, pick the landing spot and keep your eyes on it — "
                "steer with small wrist corrections, not the whole arm.")
        if not tips:
            tips.append("Clean session — flow, aim and rhythm all tracked "
                        "inside the target bands. Chase consistency now: same "
                        "cup, same dose, ten pours in a row.")
        return tips
