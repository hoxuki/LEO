"""
oscillation.py — one analyser for every wiggle in the app.

The rosetta (and every fern-family design) is printed by a wrist
oscillation: leaves stack cleanly only when the side-to-side swing keeps a
steady RATE and a steady AMPLITUDE while the arm drifts slowly along the
cup. Three parts of the app watch that swing — the video coach's pour
point, the Spout Trainer's tracked marker, and the trace made on the phone
screen — and they all used to share a single rough estimate (zero
crossings of a detrended window). This module replaces it with one
turning-point analyser that reports what a barista actually needs to know:

  * amplitude and frequency,
  * the period of EVERY cycle, so rate consistency can be scored
    (``period_cv`` and a 0-100 ``steadiness``),
  * per-half-cycle amplitudes and their consistency (``amp_cv``),
  * the drift speed along the wiggle axis, and the number of leaves
    (reversals) laid down.

``analyze_oscillation`` works on a finished trace; ``OscillationTracker``
does the same job incrementally for a live camera feed (one push per
frame, cheap windowed reads for the HUD); ``rate_verdict`` /
``wiggle_cue`` turn a measurement against a design's target into the
words the HUD shows. The JavaScript trace trainer mirrors the same
turning-point rule so the rhythm lane on the phone judges reversals the
way the report does.

Units are whatever the caller feeds in (pixels or cup radii for ``xs``,
seconds for ``ts``); frequencies are Hz.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

# Hysteresis for reversal detection, as a fraction of the swing amplitude:
# a turn only counts once the signal has come back this far from the
# extreme, so sensor jitter riding on a leaf never reads as extra leaves.
HYSTERESIS_FRACTION = 0.30
# Fewer periods than this and the rate is reported but its consistency
# is not (a coefficient of variation over two numbers means nothing).
MIN_PERIODS_FOR_CV = 3
# Below this many samples per cycle the per-cycle timing is too coarse to
# judge consistency (a 3.9 Hz wiggle at 12 fps is 3 samples per cycle).
MIN_SAMPLES_PER_CYCLE = 4.0
# Steadiness = 100 at a robust period CV of _CV_CLEAN, 0 at _CV_CLEAN + _CV_SPAN.
_CV_CLEAN = 0.03
_CV_SPAN = 0.35
# Rate bands relative to the target: below/above these the cue fires.
RATE_SLOW = 0.75
RATE_FAST = 1.35
# A wrist cannot reverse faster than this (6 Hz): two turning points closer
# together are one noisy plateau, not a leaf — same for a pair whose swing
# is under this fraction of a typical swing.
MIN_HALF_PERIOD = 1.0 / 12.0
MIN_SWING_FRACTION = 0.8


@dataclass
class Oscillation:
    """What a wiggle trace measured to."""
    amplitude: float            # RMS-derived swing (units of xs)
    frequency: float            # Hz (median cycle period; zero-crossing fallback)
    cycles: float               # full cycles seen
    reversals: int              # turning points = leaves laid down
    periods: List[float] = field(default_factory=list)      # seconds, per cycle
    period_cv: Optional[float] = None                        # std/mean of periods
    steadiness: Optional[float] = None                       # 0-100, rate consistency
    amp_cv: Optional[float] = None                           # std/mean of half-swings
    drift: float = 0.0          # units of xs per second along the fitted trend
    span: float = 0.0           # seconds covered
    n: int = 0                  # samples used
    samples_per_cycle: float = 0.0
    method: str = "none"        # 'turning-points' | 'crossings' | 'none'
    extremes: List[Tuple[float, float]] = field(default_factory=list, repr=False)

    @property
    def measured(self) -> bool:
        return self.n > 0 and self.frequency > 0

    def as_dict(self) -> dict:
        return {
            "amplitude": round(self.amplitude, 4),
            "frequency": round(self.frequency, 3),
            "cycles": round(self.cycles, 2),
            "reversals": self.reversals,
            "periods": [round(p, 3) for p in self.periods],
            "period_cv": None if self.period_cv is None else round(self.period_cv, 3),
            "steadiness": None if self.steadiness is None else round(self.steadiness, 1),
            "amp_cv": None if self.amp_cv is None else round(self.amp_cv, 3),
            "drift": round(self.drift, 4),
            "span": round(self.span, 3),
            "n": self.n,
            "samples_per_cycle": round(self.samples_per_cycle, 2),
            "method": self.method,
            "extremes": [[round(t, 3), round(v, 4)] for t, v in self.extremes],
        }


_EMPTY = Oscillation(0.0, 0.0, 0.0, 0)


# ═══════════════════════ turning-point detection ═══════════════════════════
def refine_extreme(before: Tuple[float, float], ext: Tuple[float, float],
                   after: Tuple[float, float], kind: int) -> float:
    """Sub-sample time of an extreme from a parabola through its neighbours
    (``kind`` +1 peak / -1 trough). Falls back to the sample time when the
    three points do not curve the right way."""
    (t0, v0), (t1, v1), (t2, v2) = before, ext, after
    denom = v0 - 2.0 * v1 + v2
    if abs(denom) < 1e-12 or (kind > 0 and denom > 0) or (kind < 0 and denom < 0):
        return t1
    dt = 0.5 * (t2 - t0)
    if dt <= 0:
        return t1
    delta = 0.5 * (v0 - v2) / denom * dt
    return t1 + min(max(delta, -0.5 * dt), 0.5 * dt)


class Reversals:
    """Incremental peak/trough detector with hysteresis.

    Feed samples in time order; ``extremes`` accumulates ``(t, value)``
    turning points, alternating peak/trough, each timed to sub-sample
    precision from the samples either side of it. A turn is confirmed only
    once the signal has retreated ``hysteresis`` from the candidate
    extreme, so a jittery plateau produces one reversal, not five.
    """

    __slots__ = ("h", "dir", "ext_v", "ext_t", "extremes", "first_is_sample",
                 "_maxv", "_tmax", "_minv", "_tmin", "_hist", "_n")

    def __init__(self, hysteresis: float):
        self.h = max(float(hysteresis), 1e-9)
        self.dir = 0                    # +1 rising, -1 falling, 0 unknown
        self.ext_v = 0.0                # running extreme in the current direction
        self.ext_t = 0.0
        self.extremes: List[Tuple[float, float]] = []
        self.first_is_sample = False    # first extreme was the very first sample
        self._maxv = -math.inf          # running max/min while the direction is unknown
        self._tmax = 0.0
        self._minv = math.inf
        self._tmin = 0.0
        self._hist: Deque[Tuple[float, float]] = deque(maxlen=48)
        self._n = 0

    def _confirm(self, t_ext: float, v_ext: float, kind: int) -> Tuple[float, float]:
        before = after = None
        hist = self._hist
        for i in range(len(hist)):
            if hist[i][0] == t_ext:
                if i > 0:
                    before = hist[i - 1]
                if i + 1 < len(hist):
                    after = hist[i + 1]
                break
        t_ref = (refine_extreme(before, (t_ext, v_ext), after, kind)
                 if before is not None and after is not None else t_ext)
        point = (t_ref, v_ext)
        self.extremes.append(point)
        return point

    def push(self, t: float, x: float) -> Optional[Tuple[float, float]]:
        """Add a sample; returns the turning point just confirmed, if any."""
        self._hist.append((t, x))
        self._n += 1
        if self.dir == 0:
            if x > self._maxv:
                self._maxv, self._tmax = x, t
            if x < self._minv:
                self._minv, self._tmin = x, t
            if self._maxv - x >= self.h:            # rose, now falling: a peak
                self.first_is_sample = self._tmax == self._hist[0][0] and self._n <= self._hist.maxlen
                self.dir, self.ext_v, self.ext_t = -1, x, t
                return self._confirm(self._tmax, self._maxv, 1)
            if x - self._minv >= self.h:            # fell, now rising: a trough
                self.first_is_sample = self._tmin == self._hist[0][0] and self._n <= self._hist.maxlen
                self.dir, self.ext_v, self.ext_t = 1, x, t
                return self._confirm(self._tmin, self._minv, -1)
            return None
        if self.dir > 0:
            if x >= self.ext_v:
                self.ext_v, self.ext_t = x, t
            elif self.ext_v - x >= self.h:
                t_ext, v_ext = self.ext_t, self.ext_v
                self.dir, self.ext_v, self.ext_t = -1, x, t
                return self._confirm(t_ext, v_ext, 1)
            return None
        if x <= self.ext_v:
            self.ext_v, self.ext_t = x, t
        elif x - self.ext_v >= self.h:
            t_ext, v_ext = self.ext_t, self.ext_v
            self.dir, self.ext_v, self.ext_t = 1, x, t
            return self._confirm(t_ext, v_ext, -1)
        return None


def prune_extremes(extremes: Sequence[Tuple[float, float]], amplitude: float,
                   min_gap: float = MIN_HALF_PERIOD) -> List[Tuple[float, float]]:
    """Drop turning-point PAIRS that are too close in time or too small in
    swing to be a real wrist reversal (removing a pair keeps the
    peak/trough alternation intact). Mirrored in the trace trainer's JS."""
    ext = list(extremes)
    min_swing = MIN_SWING_FRACTION * amplitude
    changed = True
    while changed and len(ext) >= 3:
        changed = False
        for k in range(1, len(ext)):
            gap = ext[k][0] - ext[k - 1][0]
            swing = abs(ext[k][1] - ext[k - 1][1])
            if gap < min_gap or swing < min_swing:
                del ext[k - 1:k + 1]
                changed = True
                break
    return ext


def steadiness_from_cv(cv: Optional[float]) -> Optional[float]:
    if cv is None:
        return None
    return 100.0 * min(max(1.0 - (cv - _CV_CLEAN) / _CV_SPAN, 0.0), 1.0)


def _robust_cv(values: Sequence[float]) -> Optional[float]:
    """1.4826 * MAD / median — one doubled or halved period cannot swing it."""
    if len(values) < MIN_PERIODS_FOR_CV:
        return None
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    if med <= 0:
        return None
    return float(1.4826 * np.median(np.abs(arr - med)) / med)


def _summarise(extremes: Sequence[Tuple[float, float]], amplitude: float,
               span: float, n: int, drift: float, fallback_hz: float,
               drop_first_period: bool = False) -> Oscillation:
    """Turn a list of turning points into an ``Oscillation``."""
    ext = prune_extremes(extremes, amplitude)
    reversals = len(ext)
    periods: List[float] = []
    half_amps: List[float] = []
    for k in range(1, reversals):
        half_amps.append(abs(ext[k][1] - ext[k - 1][1]) / 2.0)
    for k in range(2, reversals):                     # peak->peak, trough->trough
        p = ext[k][0] - ext[k - 2][0]
        if p > 1e-6:
            periods.append(p)
    if drop_first_period and periods:
        periods = periods[1:]                          # the start-up partial
    if periods:
        frequency = 1.0 / float(np.median(periods))
        method = "turning-points"
    else:
        frequency = fallback_hz
        method = "crossings" if fallback_hz > 0 else "none"
    cycles = (reversals - 1) / 2.0 if reversals >= 2 else 0.0
    spc = ((n - 1) / span) / frequency if (span > 0 and frequency > 0 and n > 1) else 0.0
    period_cv = steadiness = amp_cv = None
    if len(periods) >= MIN_PERIODS_FOR_CV and spc >= MIN_SAMPLES_PER_CYCLE:
        mean_p = float(np.mean(periods))
        period_cv = float(np.std(periods) / mean_p) if mean_p > 0 else None
        steadiness = steadiness_from_cv(_robust_cv(periods))
    if len(half_amps) >= MIN_PERIODS_FOR_CV:
        mean_a = float(np.mean(half_amps))
        amp_cv = float(np.std(half_amps) / mean_a) if mean_a > 0 else None
    return Oscillation(amplitude=float(amplitude), frequency=float(frequency),
                       cycles=cycles, reversals=reversals, periods=periods,
                       period_cv=period_cv, steadiness=steadiness, amp_cv=amp_cv,
                       drift=float(drift), span=float(span), n=int(n),
                       samples_per_cycle=float(spc), method=method, extremes=ext)


# ═══════════════════════════ offline analysis ══════════════════════════════
def analyze_oscillation(ts: Sequence[float], xs: Sequence[float],
                        min_points: int = 8, min_span: float = 0.6,
                        hysteresis: Optional[float] = None) -> Oscillation:
    """Full analysis of a 1-D position trace.

    The linear trend (the arm's drift) is removed first; amplitude is the
    RMS-derived swing of the residual (``std * sqrt 2``, exactly the old
    estimate, so amplitude thresholds tuned before still hold); frequency
    is the median cycle period between like turning points, falling back
    to zero crossings when fewer than two cycles were seen.
    """
    if len(ts) < min_points or len(ts) != len(xs):
        return _EMPTY
    t = np.asarray(ts, dtype=np.float64)
    x = np.asarray(xs, dtype=np.float64)
    span = float(t[-1] - t[0])
    if span < min_span:
        return _EMPTY
    slope, intercept = np.polyfit(t, x, 1)
    resid = x - (slope * t + intercept)
    amplitude = float(np.std(resid) * math.sqrt(2.0))
    crossings = int(np.sum(np.abs(np.diff(np.signbit(resid)))))
    fallback_hz = crossings / (2.0 * span)
    h = hysteresis if hysteresis is not None else HYSTERESIS_FRACTION * amplitude
    det = Reversals(max(h, 1e-6))
    for tt, xx in zip(t.tolist(), resid.tolist()):
        det.push(tt, xx)
    return _summarise(det.extremes, amplitude, span, len(t), float(slope),
                      fallback_hz, drop_first_period=det.first_is_sample)


def estimate_oscillation(ts, xs, min_points: int = 8,
                         min_span: float = 0.6) -> Tuple[float, float]:
    """(amplitude, frequency in Hz) — the compact form the HUDs use."""
    osc = analyze_oscillation(ts, xs, min_points=min_points, min_span=min_span)
    return osc.amplitude, osc.frequency


# ═══════════════════════════ streaming tracker ═════════════════════════════
class OscillationTracker:
    """Per-frame wiggle tracking for a live feed.

    ``push(t, x)`` is O(1): the drift is removed with an exponential
    high-pass (time constant ``highpass_s``, slow next to any wiggle), the
    swing amplitude is tracked as an exponentially weighted residual power
    (time constant ``power_s``, so a still phase before the wiggle cannot
    shrink the hysteresis for the rest of the session), and a
    ``Reversals`` detector accumulates turning points for the whole
    session once the swing clears ``floor``. ``window(t)`` analyses just
    the last ``window_s`` seconds for the instantaneous HUD readout (cached
    between pushes); ``session()`` summarises everything seen so far.
    """

    def __init__(self, window_s: float = 1.4, highpass_s: float = 0.6,
                 floor: float = 0.0, power_s: float = 1.5, read_every: int = 3):
        self.window_s = window_s
        self.highpass_s = highpass_s
        self.power_s = power_s
        self.floor = floor
        self.read_every = max(int(read_every), 1)
        self.reset()

    def reset(self) -> None:
        self._samples: Deque[Tuple[float, float]] = deque()
        self._ema: Optional[float] = None
        self._ema_t = 0.0
        self._power: Optional[float] = None
        self._det: Optional[Reversals] = None
        self._n = 0
        self.first_t: Optional[float] = None
        self.last_t: Optional[float] = None
        self._x0: Optional[float] = None
        self._last_x: Optional[float] = None
        self._win_cache: Optional[Tuple[int, Oscillation]] = None

    @property
    def amplitude(self) -> float:
        return math.sqrt(2.0 * self._power) if self._power else 0.0

    def push(self, t: float, x: float) -> None:
        if self.first_t is None:
            self.first_t, self._x0 = t, x
        self.last_t, self._last_x = t, x
        self._n += 1
        self._samples.append((t, x))
        while self._samples and t - self._samples[0][0] > self.window_s:
            self._samples.popleft()
        if self._ema is None:
            self._ema, self._ema_t = x, t
            dt = 0.0
        else:
            dt = max(t - self._ema_t, 0.0)
            self._ema += (1.0 - math.exp(-dt / max(self.highpass_s, 1e-3))) * (x - self._ema)
            self._ema_t = t
        resid = x - self._ema
        if self._power is None:
            self._power = resid * resid
        else:
            a = 1.0 - math.exp(-dt / max(self.power_s, 1e-3))
            self._power += a * (resid * resid - self._power)
        amp = self.amplitude
        if amp < self.floor:
            return                                   # still: nothing to count yet
        h = max(HYSTERESIS_FRACTION * amp, self.floor * HYSTERESIS_FRACTION, 1e-6)
        if self._det is None:
            self._det = Reversals(h)
            for tt, xx in self._samples:             # catch up on the window
                self._det.push(tt, xx - self._ema)
            return
        self._det.h = h
        self._det.push(t, resid)

    def window(self, t: Optional[float] = None,
               window_s: Optional[float] = None) -> Oscillation:
        """Analysis of the last ``window_s`` seconds (default: the tracker's).
        Recomputed every ``read_every`` pushes; in between the last reading
        is returned (HUD text cannot change faster anyway)."""
        if not self._samples:
            return _EMPTY
        if window_s is None and t is None and self._win_cache is not None \
                and self._n - self._win_cache[0] < self.read_every:
            return self._win_cache[1]
        t = self.last_t if t is None else t
        w = self.window_s if window_s is None else window_s
        pts = [(tt, xx) for tt, xx in self._samples if tt >= t - w]
        osc = analyze_oscillation([p[0] for p in pts], [p[1] for p in pts],
                                  min_points=6, min_span=min(0.5, w * 0.4))
        if osc.amplitude < self.floor:
            osc = Oscillation(osc.amplitude, 0.0, 0.0, 0, n=osc.n, span=osc.span)
        if window_s is None:
            self._win_cache = (self._n, osc)
        return osc

    def session(self) -> Oscillation:
        """Everything since the first push: rate, leaves and consistency."""
        if self._det is None or self.first_t is None or self.last_t is None:
            return _EMPTY
        span = self.last_t - self.first_t
        drift = (((self._last_x or 0.0) - (self._x0 or 0.0)) / span) if span > 0 else 0.0
        return _summarise(self._det.extremes, self.amplitude, span, self._n, drift, 0.0,
                          drop_first_period=self._det.first_is_sample)


# ═══════════════════════════ cues and verdicts ═════════════════════════════
def rate_verdict(measured_hz: float, target_hz: Optional[float]) -> Optional[str]:
    """'slow' | 'fast' | 'ok' against the design's target rate, or None
    when there is nothing to compare."""
    if not target_hz or target_hz <= 0 or not measured_hz or measured_hz <= 0:
        return None
    ratio = measured_hz / target_hz
    if ratio < RATE_SLOW:
        return "slow"
    if ratio > RATE_FAST:
        return "fast"
    return "ok"


def wiggle_cue(osc: Oscillation, target_hz: Optional[float],
               amp_min: float, amp_max: float,
               steadiness_min: float = 45.0) -> Optional[str]:
    """The one thing to fix right now, HUD-sized. Amplitude first (no
    leaves print without it), then rate against the target, then rhythm.
    A rate that only came from zero crossings is never judged."""
    if not osc.measured:
        return None
    if osc.amplitude < amp_min:
        return "WIGGLE HARDER <->"
    if osc.amplitude > amp_max:
        return "SMALLER WIGGLE - WRIST ONLY"
    if osc.method != "turning-points":
        return None
    verdict = rate_verdict(osc.frequency, target_hz)
    if verdict == "slow":
        return f"WIGGLE FASTER - AIM {target_hz:.1f} HZ"
    if verdict == "fast":
        return f"WIGGLE SLOWER - AIM {target_hz:.1f} HZ"
    if osc.steadiness is not None and osc.steadiness < steadiness_min:
        return "KEEP THE RHYTHM EVEN"
    return None


def steadiness_label(steadiness: Optional[float]) -> str:
    if steadiness is None:
        return "not enough cycles"
    if steadiness >= 80:
        return "metronome"
    if steadiness >= 60:
        return "steady"
    if steadiness >= 40:
        return "uneven"
    return "erratic"


def target_hz_for(oscillations: float, seconds: float, tempo: float = 1.0) -> float:
    """A route step's designed rate: ``oscillations`` full swings over
    ``seconds`` of route time, played at ``tempo``."""
    if seconds <= 0:
        return 0.0
    return float(oscillations) * float(tempo) / float(seconds)
