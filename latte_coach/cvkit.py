"""
cvkit.py — the frame-level toolkit shared by every camera path.

The photo grader, the video coach and the spout trainer all start from the
same few operations: shrink the frame, find the cup rim with a Hough
transform, keep a cup estimate alive across frames, draw a route as ghost
lines, paint the HUD bars, and walk a clip at a sampled frame rate while
writing the annotated replay. Each used to carry its own copy; this module
is the one implementation they all call, so a fix or a speed-up lands
everywhere at once and identical work is never done twice per frame.

Everything here is Streamlit-free and importable on its own.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence, Tuple

import cv2
import numpy as np

PROCESS_WIDTH = 640          # every camera frame is analysed at this width
SAMPLE_FPS = 12.0            # clips are sampled down to about this rate

# Structuring elements, built once (cv2 never mutates them).
K3 = np.ones((3, 3), np.uint8)
K5 = np.ones((5, 5), np.uint8)
K9 = np.ones((9, 9), np.uint8)

# HUD colours (BGR) shared by the video coach and the spout trainer.
GREEN = (70, 170, 80)
AMBER = (30, 140, 255)
BLUE = (190, 120, 40)
INFO = (150, 110, 50)
GHOST = (255, 220, 150)
GHOST_DIM = (120, 105, 80)
TARGET = (60, 220, 255)
WHITE = (255, 255, 255)
BAR_BG = (30, 30, 30)
SUB_BG = (40, 40, 40)
SUB_FG = (80, 220, 255)

Point = Tuple[float, float]
Cup = Tuple[int, int, int]


# ═══════════════════════════ frames ════════════════════════════════════════
def downscale(frame_bgr: np.ndarray, width: int = PROCESS_WIDTH) -> np.ndarray:
    """Resize to ``width`` with even dimensions (H.264 needs them)."""
    h0, w0 = frame_bgr.shape[:2]
    scale = width / w0
    w = width - (width % 2)
    h = int(h0 * scale)
    h -= h % 2
    return cv2.resize(frame_bgr, (w, max(h, 2)))


def to_gray(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


def sharpness(gray: np.ndarray) -> float:
    """Focus measure: variance of the Laplacian (higher = sharper).

    The 3x3 Laplacian of 8-bit pixels is a small integer, exact in float32,
    and ``cv2.meanStdDev`` accumulates in double: the same value as
    ``Laplacian(CV_64F).var()`` to ~1e-15 relative at twice the speed (the
    video coach scores every final-window frame with it)."""
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    _, sd = cv2.meanStdDev(lap)
    return float(sd[0, 0]) ** 2


# ═══════════════════════════ the cup ═══════════════════════════════════════
def find_cup(gray: np.ndarray, shave: float = 0.92) -> Optional[Cup]:
    """The cup rim closest to the frame centre via a Hough circle search,
    with the radius shaved by ``shave`` to step inside the lip. None when
    no circle of a cup-like size is found."""
    h, w = gray.shape[:2]
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min(h, w) // 2,
        param1=50, param2=40,
        minRadius=int(min(h, w) * 0.18), maxRadius=int(min(h, w) * 0.55))
    if circles is None:
        return None
    centre = np.array([w // 2, h // 2])
    x, y, r = min(np.round(circles[0]).astype(int),
                  key=lambda c: np.linalg.norm(c[:2] - centre))
    return int(x), int(y), int(r * shave)


def fallback_cup(h: int, w: int) -> Cup:
    """A centred guess for frames where no rim can be found."""
    return (w // 2, h // 2, int(min(h, w) * 0.38))


class CupTracker:
    """Keep a cup estimate alive across frames: detect once, re-check every
    ``recheck`` seconds and drift-blend toward a nearby new detection; while
    only an estimate is held, keep trying every frame until a real rim
    replaces it."""

    def __init__(self, recheck: float = 2.0, shave: float = 0.92):
        self.cup: Optional[Cup] = None
        self.estimated = False
        self.recheck = recheck
        self.shave = shave
        self._last_t = -10.0

    def update(self, gray: np.ndarray, t: float) -> Cup:
        h, w = gray.shape[:2]
        if self.cup is None or self.estimated or (t - self._last_t) > self.recheck:
            found = find_cup(gray, self.shave)
            self._last_t = t
            if found is not None:
                if self.cup is None or self.estimated:
                    self.cup, self.estimated = found, False
                else:
                    fx, fy, fr = found
                    cx, cy, r = self.cup
                    if math.hypot(fx - cx, fy - cy) < 0.3 * r:
                        self.cup = (int(0.7 * cx + 0.3 * fx),
                                    int(0.7 * cy + 0.3 * fy),
                                    int(0.7 * r + 0.3 * fr))
        if self.cup is None:
            self.cup, self.estimated = fallback_cup(h, w), True
        return self.cup


def cup_px(cup: Cup, unit: Point) -> Tuple[int, int]:
    """Cup units (origin at the centre, 1.0 = radius) -> pixel."""
    cx, cy, r = cup
    return int(round(cx + unit[0] * r)), int(round(cy + unit[1] * r))


# ═══════════════════════════ drawing ═══════════════════════════════════════
def draw_paths(canvas: np.ndarray, paths: Sequence[Sequence[Tuple[int, int]]],
               colour, thick: int, dot_r: int) -> None:
    """Polylines for multi-point paths, a ring for single points."""
    for pts in paths:
        if len(pts) == 1:
            cv2.circle(canvas, pts[0], dot_r, colour, thick, cv2.LINE_AA)
        elif len(pts) > 1:
            cv2.polylines(canvas, [np.array(pts, np.int32)], False, colour,
                          thick, cv2.LINE_AA)


@dataclass
class Layer:
    """A cached overlay plus the box that holds its non-zero pixels, so a
    blend touches only that region instead of the whole frame."""
    image: np.ndarray
    box: Tuple[int, int, int, int]      # y0, y1, x0, x1

    @classmethod
    def of(cls, image: np.ndarray) -> "Layer":
        ys, xs = np.nonzero(image.any(axis=2))
        if ys.size == 0:
            return cls(image, (0, 0, 0, 0))
        return cls(image, (int(ys.min()), int(ys.max()) + 1,
                           int(xs.min()), int(xs.max()) + 1))

    def blend_onto(self, frame: np.ndarray, alpha: float) -> np.ndarray:
        out = frame.copy()
        y0, y1, x0, x1 = self.box
        if y1 > y0 and x1 > x0:
            out[y0:y1, x0:x1] = cv2.addWeighted(
                frame[y0:y1, x0:x1], 1.0, self.image[y0:y1, x0:x1], alpha, 0)
        return out


def banner(out: np.ndarray, text: str, colour, sub: Optional[str] = None) -> None:
    """Top banner (and optional second line) of the HUD."""
    w = out.shape[1]
    cv2.rectangle(out, (0, 0), (w, 34), colour, -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2,
                cv2.LINE_AA)
    if sub:
        cv2.rectangle(out, (0, 34), (w, 58), SUB_BG, -1)
        cv2.putText(out, sub[:90], (10, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    SUB_FG, 1, cv2.LINE_AA)


def bottom_bar(out: np.ndarray, label: str, frac: float, bar_colour) -> None:
    """Bottom status bar with a small progress meter on the right."""
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, h - 28), (w, h), BAR_BG, -1)
    cv2.putText(out, label, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (220, 220, 220), 1, cv2.LINE_AA)
    x0, x1 = w - 150, w - 10
    cv2.rectangle(out, (x0, h - 20), (x1, h - 10), (90, 90, 90), 1)
    cv2.rectangle(out, (x0, h - 20),
                  (x0 + int((x1 - x0) * min(max(frac, 0.0), 1.0)), h - 10),
                  bar_colour, -1)


def draw_point(out: np.ndarray, pt: Tuple[int, int], r: int = 6) -> None:
    """The tracked point: a white dot with a dark rim."""
    cv2.circle(out, pt, r, WHITE, -1, cv2.LINE_AA)
    cv2.circle(out, pt, r + 1, (30, 30, 30), 1, cv2.LINE_AA)


def draw_trail(out: np.ndarray, trail: Sequence[Tuple[int, int]]) -> None:
    if len(trail) >= 2:
        cv2.polylines(out, [np.array(trail, np.int32)], False, WHITE, 1, cv2.LINE_AA)


# ═══════════════════════════ clips ═════════════════════════════════════════
class Writer:
    """H.264 via imageio-ffmpeg when available, else OpenCV mp4v fallback."""

    def __init__(self, path: Path, fps: float, size: Tuple[int, int]):
        self._imageio = None
        self._cv = None
        try:
            import imageio.v2 as iio
            self._imageio = iio.get_writer(
                str(path), fps=fps, codec="libx264", quality=7,
                macro_block_size=1,
            )
        except Exception:
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, size)
            if vw.isOpened():
                self._cv = vw

    @property
    def ok(self) -> bool:
        return self._imageio is not None or self._cv is not None

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._imageio is not None:
            self._imageio.append_data(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        elif self._cv is not None:
            self._cv.write(frame_bgr)

    def close(self) -> None:
        if self._imageio is not None:
            self._imageio.close()
        elif self._cv is not None:
            self._cv.release()


@dataclass
class ClipResult:
    processed: int
    duration: float             # seconds of source covered
    src_fps: float
    step: int                   # every ``step``-th source frame was processed
    annotated_path: Optional[str]
    warning: Optional[str]


DECODE_THREADS = 2                 # video decoder threads (see open_clip)


def open_clip(video_path) -> Tuple[cv2.VideoCapture, float, int, int]:
    """(capture, source fps, frame count, sampling step) or ValueError.

    The FFmpeg decoder is capped at DECODE_THREADS: by default it runs
    one thread per CPU it can see, and decoding a 4K H.264 clip alone
    peaked at ~570 MB with 16 threads against ~190-245 MB with 2 — on a
    1 GB host that is the difference."""
    cap = None
    try:
        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_N_THREADS, DECODE_THREADS])
    except (cv2.error, TypeError, AttributeError):   # an OpenCV without open params
        cap = None
    if cap is None or not cap.isOpened():             # another backend, default threads
        cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the video file — try MP4/MOV.")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 1 or src_fps > 240:
        src_fps = 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(src_fps / SAMPLE_FPS))
    return cap, float(src_fps), n_frames, step


def run_clip(video_path, out_path,
             process: Callable[[np.ndarray, float], np.ndarray],
             progress: Optional[Callable[[float], None]] = None,
             on_frame: Optional[Callable[[int, float, np.ndarray, np.ndarray], None]] = None,
             on_open: Optional[Callable[[float, int, int], None]] = None,
             ) -> ClipResult:
    """Walk a clip at the sampled rate, run ``process(frame, t)`` on each
    kept frame, write the annotated frames to ``out_path`` (when given) and
    report progress. ``on_frame(idx, t, raw, annotated)`` lets a caller
    collect extras (keyframes, sharp stills) without a second pass;
    ``on_open(src_fps, n_frames, step)`` runs once before the first frame
    (``n_frames`` is the container's estimate, 0 when unknown)."""
    cap, src_fps, n_frames, step = open_clip(video_path)
    if on_open is not None:
        on_open(src_fps, n_frames, step)
    writer: Optional[Writer] = None
    idx = processed = 0
    try:
        while True:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = idx / src_fps
                annotated = process(frame, t)
                processed += 1
                if out_path is not None:
                    if writer is None:
                        hh, ww = annotated.shape[:2]
                        writer = Writer(Path(out_path), src_fps / step, (ww, hh))
                    writer.write(annotated)
                if on_frame is not None:
                    on_frame(idx, t, frame, annotated)
                if progress and n_frames > 0 and processed % 10 == 0:
                    try:
                        progress(min(idx / n_frames, 1.0))
                    except Exception:
                        pass
            idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.close()
    if processed == 0:
        raise ValueError("No readable frames in the video.")
    annotated_path = None
    warning = None
    if out_path is not None and writer is not None and writer.ok \
            and Path(out_path).exists():
        annotated_path = str(out_path)
    elif out_path is not None:
        warning = ("Could not encode the annotated video (install imageio + "
                   "imageio-ffmpeg).")
    return ClipResult(processed=processed, duration=idx / src_fps, src_fps=src_fps,
                      step=step, annotated_path=annotated_path, warning=warning)


def iter_clip(video_path) -> Iterator[Tuple[int, float, np.ndarray]]:
    """(index, seconds, frame) for every sampled frame of a clip."""
    cap, src_fps, _, step = open_clip(video_path)
    idx = 0
    try:
        while True:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield idx, idx / src_fps, frame
            idx += 1
    finally:
        cap.release()
