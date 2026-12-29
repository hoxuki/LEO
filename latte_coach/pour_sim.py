"""
pour_sim.py — a surface-flow model of the milk pour.

Latte art is drawn on a thin, mobile layer: the crema surface with foam
floating on it. Three things move that layer, and they are enough to grow a
monk's head, notch a heart, stack a tulip and comb a rosetta:

  * **Injection.** A LOW spout with the flow open floats foam at the landing
    spot; a HIGH, thin stream dives under the crema and surfaces almost
    nothing (``phi``, the surfacing fraction, carries the height).
  * **Radial outflow.** Milk arriving at the landing spot spreads the
    surface layer outward — a 2-D point source, velocity ~ Q / r. That is
    what pushes the previous tier away when the next drop lands behind it,
    and turns a flooded circle into the nested crescents of a tulip.
  * **Drag.** The stream carries the surface along with the spout's own
    motion. A thin stream pulled through a pattern drags the foam ahead of
    it and thins it behind — the heart's notch, the tulip's stem, the
    rosetta's spine.
  * **The surface current** (``latte_coach.fluid``). That drag is not
    instantaneous: the stream stirs an inertial, incompressible current
    that keeps moving after the spout has passed and returns around its
    track as a vortex pair — the curl of a heart's lobes into the notch,
    the folds a wiggle sheds into a rosetta's leaves, the crema seams
    between pushed tulip tiers.

Plus a slow drift as the cup is levelled (the pattern floats toward the far
rim) and a little diffusion so edges soften the way foam does. The foam
field is advected semi-Lagrangian (unconditionally stable), so a frame is
one ``cv2.remap`` — real time at 160×160 on a laptop and, in the trainer's
JavaScript port at 80×80, on a phone.

Two drivers: ``simulate_route`` plays a ``Step`` route the way the ghost
would pour it (guide animations, synthetic training pours); ``simulate_trace``
plays the samples a barista actually traced on the phone — foam only lands
while the spout touches the glass, so every hesitation, every lift and every
flow left running through a stop shows in the cup. ``render`` turns the
field into a photo-like top-down image the grader can score.

Performance notes (the cloud host has two slow cores, and a replay, a guide
animation and every synthetic training pour run through here):

  * ``step`` does only the work a frame needs, with results bit-identical
    to the straightforward version (the tests pin that with a frozen copy):
    the remap base grids are built once, the spout distance field is
    computed once and shared by outflow, entrainment and injection, the
    speed cap runs only when some cell actually exceeds it, a frame with no
    motion skips the (identity) remap, and a levelling-only frame remaps
    with one scalar shift instead of two velocity fields.
  * ``render`` caches the static layers (table, rim, crema + mottle, disc
    alpha, vignette) per surface look and geometry, so an animation frame
    only composites the foam.
  * ``route_media`` pours a route once and collects both the animation
    frames and the per-step stills (``route_frames`` and ``step_stills``
    used to simulate it twice); ``frames_to_mp4`` encodes them as a small
    H.264 clip (tens of KB where a GIF was megabytes).
"""
from __future__ import annotations

import io
import math
import os
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from latte_coach.fluid import SurfaceFlow

Point = Tuple[float, float]

# Flow as a fraction of a fully open pitcher, per route flow word.
FLOW_Q = {"THIN": 0.35, "OPEN": 1.0, "PUSH": 0.85, "PULSE": 0.7, "STOP": 0.0}
# Fraction of the milk that surfaces as foam, per spout height.
HEIGHT_PHI = {"HIGH": 0.04, "LOW": 1.0, "LIFT": 0.0}
# The far side of the cup is -y (top of the route frame); the handle is +y.
FAR = (0.0, -1.0)


@dataclass
class SimConfig:
    n: int = 192                 # grid cells per side
    extent: float = 1.08         # half-width of the grid in cup radii
    k_inj: float = 0.125         # R^2 of foam per second at Q=1, phi=1
    inj_radius: float = 0.035    # new foam surfaces in a soft disc this big around the impact (R);
    inj_sigma: float = 0.015     # ... the outflow, not the footprint, does the spreading
    k_push: float = 1.0          # outflow speed relative to area conservation (1 = exact)
    push_floor: float = 0.30     # a diving stream still pushes this much
    r0: float = 0.08             # source core radius (R)
    k_entrain: float = 7.0       # foam pulled under at the impact, per second at Q=1 (high jet)
    entrain_low: float = 0.08    # ... a low spout resting on the surface entrains only this much
    entrain_sigma: float = 0.04  # radius of the impact's dark spot (R)
    drag_sigma_min: float = 0.05 # a thin stream drags a narrow channel (R) ...
    drag_sigma_q: float = 0.02   # ... a fat one drags a little wider (added per unit Q)
    k_drag: float = 1.0          # fraction of the spout's speed the surface takes
    tilt_gain: float = 0.0045    # R of far-ward drift per degree of levelling
    diffusion: float = 0.05      # blur sigma per second (cells)
    max_speed: float = 3.5       # R/s cap on any surface velocity
    # the surface current (latte_coach/fluid.py): inertia + incompressibility
    k_couple: float = 30.0       # 1/s: how fast the stream drags the surface up to its own speed
    damping: float = 4.0         # 1/s: how fast the current dies once the stream has passed
    couple_high: float = 0.7     # share of the coupling a lifted stream keeps (it plunges, not skims)
    force_speed: float = 2.5     # R/s: the fastest hand the current follows (a wiggle's swings are faster)
    jacobi_iters: int = 30       # pressure sweeps per frame
    flow_n: int = 80             # current grid (the phone's foam grid)


DEFAULT = SimConfig()

# Below this an entrainment dip leaves 1 - dip == 1.0 in float32 (half an
# ulp under 1 is 2^-25; a factor 4 of slack covers exp's rounding) ...
_ENT_NEGLIGIBLE = 2.0 ** -27
# ... and tanh(x) is exactly 1.0 from x ~ 10 on in float32 and ~ 19 in
# float64 (a numpy-float64 spout makes the distance field float64).
_TANH_ONE = {np.dtype(np.float32): 16.0, np.dtype(np.float64): 24.0}

# The look of a render; ``style`` overrides any of these.
RENDER_STYLE = {"crema": (28, 72, 142), "white": (238, 243, 246), "table": (60, 70, 85),
                "rim": (225, 228, 232), "mottle": 9.0, "edge_dark": 0.18,
                "vignette": 0.10, "noise": 1.5}
# Static render layers, keyed by the surface's mottle and the geometry and
# look that shape them (see ``PourSurface._background``). LRU, bounded by
# bytes: a 512 px entry is about 9 MB, a 280 px animation entry about 3 MB.
_RENDER_BG: "OrderedDict[tuple, tuple]" = OrderedDict()
_RENDER_BG_BYTES = 24 << 20
_RENDER_BG_LOCK = threading.Lock()      # Streamlit sessions render from threads


class PourSurface:
    """The foam field on the crema, advanced one frame at a time."""

    def __init__(self, config: SimConfig = DEFAULT, seed: int = 0):
        self.cfg = config
        n = config.n
        self.foam = np.zeros((n, n), np.float32)
        self.t = 0.0
        self.poured = 0.0                       # R^2 of foam floated so far
        self._rng = np.random.default_rng(seed)
        ax = np.linspace(-config.extent, config.extent, n, dtype=np.float32)
        self.gx, self.gy = np.meshgrid(ax, ax)          # cup units, y down
        self.cell = ax[1] - ax[0]
        self.inside = (self.gx ** 2 + self.gy ** 2) <= 1.0
        self._outside = ~self.inside
        # the remap's identity grids (cell indices), built once per surface
        self._bx = np.arange(n, dtype=np.float32)[None, :].repeat(n, 0)
        self._by = np.arange(n, dtype=np.float32)[:, None].repeat(n, 1)
        self._prev_spout: Optional[Point] = None
        self.tilt = 0.0                                  # degrees, for the drift
        # per-cell crema mottle so a render looks like coffee, not a fill
        mottle = self._rng.normal(0, 1, (n // 8, n // 8)).astype(np.float32)
        mottle = cv2.resize(mottle, (n, n), interpolation=cv2.INTER_CUBIC)
        self.mottle = cv2.GaussianBlur(mottle, (0, 0), n / 40.0)
        self._mottle_key: Optional[tuple] = None
        self.flow = SurfaceFlow(min(config.flow_n, n), config.extent)

    # ------------------------------------------------------------ physics
    def step(self, dt: float, spout: Optional[Point] = None, q: float = 0.0,
             phi: float = 0.0, spout_vel: Optional[Point] = None,
             tilt: Optional[float] = None) -> None:
        """Advance ``dt`` seconds. ``spout`` in cup units (None = not
        pouring), ``q`` the flow (0..1), ``phi`` the surfacing fraction
        (height), ``spout_vel`` the spout's motion in R/s (defaults to the
        difference from the last call), ``tilt`` the cup tilt in degrees.

        Every expression below is evaluated in the same order and dtype as
        the plain formulation (velocity fields built from zeros, capped
        everywhere, one remap per frame), so the field is bit-identical to
        it; the savings come only from work whose result is known — see the
        module docstring and the ``pour_sim: fast step`` test."""
        cfg = self.cfg
        dt = float(min(max(dt, 0.0), 0.1))
        if dt <= 0.0:
            return
        if spout is not None and spout_vel is None:
            spout_vel = ((0.0, 0.0) if self._prev_spout is None
                         else ((spout[0] - self._prev_spout[0]) / dt,
                               (spout[1] - self._prev_spout[1]) / dt))
        self._prev_spout = spout
        pouring = spout is not None and q > 0.0
        # levelling drift: the pattern floats toward the far rim as the cup
        # levels — a uniform velocity, kept as two scalars
        drift_x = drift_y = 0.0
        if tilt is not None:
            dtilt = self.tilt - tilt
            self.tilt = tilt
            if dtilt > 0:
                drift_x = FAR[0] * cfg.tilt_gain * dtilt / dt
                drift_y = FAR[1] * cfg.tilt_gain * dtilt / dt
        r2 = r = None
        strength = 0.0
        if pouring:
            strength = cfg.k_push * cfg.k_inj * q * (cfg.push_floor + (1.0 - cfg.push_floor) * phi)
        cur = self.flow.step(dt, cfg, spout if pouring else None, spout_vel, q, phi,
                             strength, (drift_x, drift_y))
        if cur is not None:
            cur = self.flow.sample(cfg.n)
        if pouring:
            px, py = spout
            dx, dy = self.gx - px, self.gy - py
            r2 = dx * dx + dy * dy                  # shared by outflow, entrainment, injection
            r = np.sqrt(r2)
            # radial outflow of a 2-D source: everything the stream lands
            # spreads the layer; a diving stream still pushes push_floor of it
            rr = np.maximum(r, cfg.r0)
            speed = strength / (2.0 * math.pi * rr)
            core = r < cfg.r0
            speed = np.where(core, speed * (r / cfg.r0), speed)
            # the fields are float32 whatever the spout's type (a numpy
            # float64 spout makes the distance field float64)
            vx = (speed * dx / rr).astype(np.float32, copy=False)
            vy = (speed * dy / rr).astype(np.float32, copy=False)
            if tilt is not None and (drift_x or drift_y):
                vx += drift_x
                vy += drift_y
            # the surface current: what the moving stream drags along, with
            # its return flow, and whatever is still swirling from before
            if cur is not None:
                vx += cur[0]
                vy += cur[1]
            # cap (only when some cell exceeds it: a cap of 1.0 everywhere
            # is the identity) and advect semi-Lagrangian
            mag2 = vx * vx + vy * vy
            if float(mag2.max()) > cfg.max_speed * cfg.max_speed:
                mag = np.sqrt(mag2)
                scale = np.where(mag > cfg.max_speed, cfg.max_speed / np.maximum(mag, 1e-9), 1.0)
                vx *= scale
                vy *= scale
            self.foam = cv2.remap(self.foam, self._bx - vx * dt / self.cell,
                                  self._by - vy * dt / self.cell, cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        elif cur is not None:
            # the stream has stopped but the surface is still moving
            vx, vy = cur[0] + drift_x, cur[1] + drift_y
            mag2 = vx * vx + vy * vy
            if float(mag2.max()) > cfg.max_speed * cfg.max_speed:
                scale = np.minimum(1.0, cfg.max_speed / np.maximum(np.sqrt(mag2), 1e-9))
                vx, vy = vx * scale, vy * scale
            self.foam = cv2.remap(self.foam, self._bx - vx * dt / self.cell,
                                  self._by - vy * dt / self.cell, cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        elif drift_x or drift_y:
            # levelling only: a uniform shift. The one-element arrays repeat
            # the per-cell float32 arithmetic exactly (cap included).
            v = np.array([drift_x, drift_y], np.float32)
            mag = np.sqrt(v[:1] * v[:1] + v[1:] * v[1:])
            if float(mag[0]) > cfg.max_speed:
                v *= cfg.max_speed / np.maximum(mag, 1e-9)
            mx = self._bx - v[0] * dt / self.cell if v[0] else self._bx
            my = self._by - v[1] * dt / self.cell if v[1] else self._by
            self.foam = cv2.remap(self.foam, mx, my, cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        # (no motion at all: the remap would sample every cell at its own
        # centre, which cubic interpolation returns unchanged — skipped)
        if pouring:
            px, py = spout
            # the impinging jet pulls surface foam under at the impact point:
            # gently from a low spout, hard from a high one (that is the cut).
            # The factor is exactly 1.0 in float32 once the dip is below
            # 2^-25, so only the window around the impact is computed.
            ent = cfg.k_entrain * q * (cfg.entrain_low + (1.0 - cfg.entrain_low) * (1.0 - phi)) * dt
            if ent > _ENT_NEGLIGIBLE:
                reach = math.sqrt(2.0 * cfg.entrain_sigma ** 2 * math.log(ent / _ENT_NEGLIGIBLE))
                win = self._window(px, py, reach)
                self.foam[win] *= (1.0 - np.clip(ent * np.exp(-r2[win] / (2.0 * cfg.entrain_sigma ** 2)), 0, 1)).astype(np.float32, copy=False)
            if phi > 0:
                # new foam surfaces as a soft disc around the impact and is
                # carried outward. Past _TANH_ONE sigmas the disc is exactly
                # 0.0 in float32; the sum still runs over the whole (zero-
                # padded) grid so it rounds exactly as a full-grid sum does.
                win = self._window(px, py, cfg.inj_radius + _TANH_ONE.get(r.dtype, 40.0) * cfg.inj_sigma)
                g = np.zeros_like(r)
                g[win] = 0.5 * (1.0 - np.tanh((r[win] - cfg.inj_radius) / cfg.inj_sigma))
                area = cfg.k_inj * q * phi * dt                # R^2 this frame
                self.poured += area
                per_cell = area / max(float(g.sum()) * self.cell * self.cell, 1e-6)
                self.foam[win] += (g[win] * per_cell).astype(np.float32, copy=False)
        if cfg.diffusion > 0 and (pouring or tilt is not None or cur is not None):
            sigma = cfg.diffusion * math.sqrt(dt * 30.0) * 0.5
            if sigma > 0.05:
                self.foam = cv2.GaussianBlur(self.foam, (0, 0), sigma)
        np.clip(self.foam, 0.0, 1.0, out=self.foam)
        self.foam[self._outside] = 0.0
        self.t += dt

    def _window(self, px: float, py: float, radius: float) -> Tuple[slice, slice]:
        """The grid box holding every cell within ``radius`` (cup units) of
        (px, py), with a cell of slack each side."""
        n, e, c = self.cfg.n, self.cfg.extent, float(self.cell)
        x0 = min(max(int(math.floor((px - radius + e) / c)) - 1, 0), n)
        x1 = min(max(int(math.ceil((px + radius + e) / c)) + 2, 0), n)
        y0 = min(max(int(math.floor((py - radius + e) / c)) - 1, 0), n)
        y1 = min(max(int(math.ceil((py + radius + e) / c)) + 2, 0), n)
        return slice(y0, y1), slice(x0, x1)

    # ------------------------------------------------------------- output
    def coverage(self) -> float:
        return float((self.foam[self.inside] > 0.5).mean())

    def mask(self, size: Optional[int] = None, thr: float = 0.5) -> np.ndarray:
        m = (self.foam > thr).astype(np.uint8) * 255
        if size and size != self.cfg.n:
            m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
        return m

    def _background(self, size: int, st: dict, cx: int, cy: int, r: int, span: int,
                    sub: tuple, src: tuple) -> tuple:
        """(table·(1−disc), disc alpha, vignette, crema + mottle): the layers
        of a render that do not depend on the foam. Cached across frames
        and surfaces; the key holds everything they are built from, and a
        hit is confirmed against the mottle itself (surfaces poured with the
        same grid and seed share one)."""
        mk = self._mottle_key
        if mk is None or mk[0] is not self.mottle:
            mk = self._mottle_key = (self.mottle, hash(self.mottle.tobytes()))
        key = (mk[1], self.mottle.shape, self.cfg.extent, size, cx, cy, r,
               repr(st["table"]), repr(st["rim"]), repr(st["crema"]),
               repr(st["mottle"]), repr(st["vignette"]))
        with _RENDER_BG_LOCK:
            hit = _RENDER_BG.get(key)
            if hit is not None and (hit[0] is self.mottle or np.array_equal(hit[0], self.mottle)):
                _RENDER_BG.move_to_end(key)
                return hit[1]
        img = np.zeros((size, size, 3), np.float32)
        img[:] = st["table"]
        cv2.circle(img, (cx, cy), int(r * 1.18), st["rim"], -1, cv2.LINE_AA)
        # the crema disc with its mottle
        canvas = np.zeros((size, size, 3), np.float32)
        canvas[:] = st["crema"]
        mot = cv2.resize(self.mottle, (span, span), interpolation=cv2.INTER_LINEAR)
        canvas[sub] += (mot[src] * st["mottle"])[:, :, None]
        disc = np.zeros((size, size), np.uint8)
        cv2.circle(disc, (cx, cy), r, 255, -1, cv2.LINE_AA)
        d = disc.astype(np.float32)[:, :, None] / 255.0
        table = img * (1.0 - d)
        # a soft vignette on the crema toward the rim (float64, as applied)
        yy, xx = np.mgrid[0:size, 0:size]
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(r, 1)
        vig = (1.0 - st["vignette"] * np.clip(rr, 0, 1) ** 2)[:, :, None]
        layers = (table, d, vig, canvas)
        for a in layers:
            a.setflags(write=False)
        with _RENDER_BG_LOCK:
            _RENDER_BG[key] = (self.mottle, layers)
            total = 0
            for k in reversed(list(_RENDER_BG)):    # newest first; drop the oldest past the budget
                total += sum(a.nbytes for a in _RENDER_BG[k][1])
                if total > _RENDER_BG_BYTES and k != key:
                    del _RENDER_BG[k]
        return layers

    def render(self, size: int = 512, style: Optional[dict] = None,
               cup: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
        """A top-down photo-like BGR image: table, cup rim, crema and foam."""
        st = dict(RENDER_STYLE)
        if style:
            st.update(style)
        if cup is None:
            cx = cy = size // 2
            r = int(size * 0.42)
        else:
            cx, cy, r = cup
        span = int(round(2 * r * self.cfg.extent))
        x0, y0 = cx - span // 2, cy - span // 2
        # paste with clipping
        xs0, ys0 = max(0, x0), max(0, y0)
        xs1, ys1 = min(size, x0 + span), min(size, y0 + span)
        sub = (slice(ys0, ys1), slice(xs0, xs1))
        src = (slice(ys0 - y0, ys1 - y0), slice(xs0 - x0, xs1 - x0))
        table, d, vig, canvas = self._background(size, st, cx, cy, r, span, sub, src)
        foam = cv2.resize(self.foam, (span, span), interpolation=cv2.INTER_LINEAR)
        f = np.zeros((size, size), np.float32)
        f[sub] = foam[src]
        # foam is a phase: a steep transfer keeps edges crisp and lets a
        # compressed crema seam (a dip in the field) read as the dark line it is
        lo, hi = st.get("transfer", (0.40, 0.78))
        f = np.clip((f - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        f = f * f * (3.0 - 2.0 * f)
        # foam edges darken slightly (the crema line that hugs each element)
        edge = cv2.GaussianBlur(f, (0, 0), 1.2) - cv2.GaussianBlur(f, (0, 0), 3.5)
        dark = np.clip(-edge, 0, 1) * st["edge_dark"]
        white = np.array(st["white"], np.float32)
        out = canvas * (1.0 - f[:, :, None]) + white * f[:, :, None]
        out *= (1.0 - dark[:, :, None])
        img = table + out * d
        img *= vig
        if st["noise"]:
            img += self._rng.normal(0, st["noise"], img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)


# ═══════════════════════════ driving the model ═════════════════════════════
def step_flow(step) -> Tuple[float, float]:
    """(q, phi) a route step asks for."""
    return FLOW_Q.get(step.flow, 0.5), HEIGHT_PHI.get(step.height, 1.0)


def _tilt_profile(progress: float) -> float:
    """A scripted cup tilt: 22° toward the pitcher at the start, levelled
    by the last quarter of the pour."""
    return 22.0 * max(0.0, 1.0 - progress / 0.75)


def simulate_route(steps: Sequence, tempo: float = 1.0, fps: float = 30.0,
                   config: SimConfig = DEFAULT, seed: int = 0,
                   on_frame: Optional[Callable[[float, int, float, "PourSurface"], None]] = None,
                   flow_scale: float = 1.0, timing_scale: float = 1.0,
                   bleed: float = 0.0,
                   on_step_end: Optional[Callable[[int, "PourSurface"], None]] = None,
                   ) -> PourSurface:
    """Pour a ``Step`` route the way the ghost leads it. ``flow_scale``
    scales every step's flow (how hard the barista pours), ``timing_scale``
    stretches the stops and lifts (how long they wait between elements),
    ``bleed`` is the fraction of flow left running through a stop.
    ``on_frame(t, k, p, sim)`` runs after every frame and
    ``on_step_end(k, sim)`` after the last frame of step ``k``."""
    sim = PourSurface(config, seed)
    total = sum(s.seconds for s in steps) / max(tempo, 1e-6)
    dt = 1.0 / fps
    elapsed = 0.0
    last_q = 0.0
    for k, s in enumerate(steps):
        dur = s.seconds / max(tempo, 1e-6)
        if s.primitive in ("stop", "lift"):
            dur *= timing_scale
        n_frames = max(int(round(dur * fps)), 1)
        q, phi = step_flow(s)
        # a slower tempo is a slower hand, not more milk: the flow scales
        # with tempo so each element floats the same foam at any tempo
        q *= flow_scale * min(max(tempo, 1e-6), 2.0)
        for j in range(n_frames):
            p = (j + 0.5) / n_frames
            pos = s.point_at(p)
            if s.primitive in ("stop", "lift"):
                spout = pos if bleed > 0 else None
                qq, pp = last_q * bleed, 1.0
            else:
                spout, qq, pp = pos, q, phi
                last_q = q
            # a step's first frame moves the spout to the element's start:
            # a reposition, not a stroke, so it drags nothing (the surface
            # current would otherwise remember the jump as a hard swipe)
            vel = (0.0, 0.0) if j == 0 else None
            sim.step(dt, spout, qq, pp, spout_vel=vel,
                     tilt=_tilt_profile(elapsed / max(total, 1e-6)))
            elapsed += dt
            if on_frame is not None:
                on_frame(elapsed, k, p, sim)
        if on_step_end is not None:
            on_step_end(k, sim)
    return sim


def simulate_trace(steps: Sequence, samples: Iterable, tempo: float = 1.0,
                   config: SimConfig = DEFAULT, seed: int = 0) -> PourSurface:
    """Pour what a barista traced on the phone: ``samples`` are the
    trainer's ``[t, x, y, down, step, progress]`` rows. Foam lands only
    while the spout touches the glass; a stop the barista pours through
    bleeds the previous flow into the next element."""
    sim = PourSurface(config, seed)
    last_t = None
    last_q = 0.0
    total = sum(s.seconds for s in steps) / max(tempo, 1e-6)
    for row in samples:
        try:
            t, x, y, down = float(row[0]), float(row[1]), float(row[2]), bool(row[3])
            k = int(row[4]) if len(row) > 4 else 0
        except (TypeError, ValueError, IndexError):
            continue
        if last_t is None:
            last_t = t
            continue
        dt = t - last_t
        last_t = t
        if dt <= 0:
            continue
        step = steps[min(max(k, 0), len(steps) - 1)]
        q, phi = step_flow(step)
        q *= min(max(tempo, 1e-6), 2.0)                  # slower tempo, gentler flow
        if step.primitive in ("stop", "lift"):
            q, phi = last_q * 0.7, 1.0                    # pouring through a cut
        else:
            last_q = q
        spout = (x, y) if down else None
        sim.step(min(dt, 0.1), spout, q if down else 0.0, phi,
                 tilt=_tilt_profile(t / max(total, 1e-6)))
    return sim


# Animation frames carry no sensor noise: fresh per-pixel noise on every
# frame defeats GIF compression (5x the bytes) and adds nothing to a guide.
ANIMATION_STYLE = {"noise": 0.0}
_BREAK_PRIMS = ("stop", "lift")


def _label_frame(frame: np.ndarray, steps: Sequence, k: int, p: float, size: int) -> None:
    """The step caption and progress bar of a guide animation frame."""
    s = steps[k]
    txt = f"{k + 1}/{len(steps)}  {s.name}"
    cv2.rectangle(frame, (0, 0), (size, 26), (30, 24, 20), -1)
    cv2.putText(frame, txt[:40], (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (236, 227, 214), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, size - 6), (int(size * p), size), (60, 220, 255), -1)


def route_media(steps: Sequence, tempo: float = 1.0, fps: Optional[float] = 8.0,
                size: int = 280, still_size: Optional[int] = 160,
                config: SimConfig = DEFAULT, seed: int = 0, label: bool = True,
                style: Optional[dict] = None, still_style: Optional[dict] = None,
                **kw) -> Tuple[List[Tuple[float, int, np.ndarray]], List[Tuple[int, np.ndarray]]]:
    """Pour a route ONCE and collect both views of it:

    * ``frames``: (seconds, step index, BGR frame) at ``fps`` (None = no
      animation), labelled with the step — the guide animation;
    * ``stills``: (step index, BGR image) at ``still_size`` (None = none),
      the canvas as each pouring step ends — the contact sheet.

    Identical to ``route_frames`` + ``step_stills`` (same frames, same
    pixels at the same config) for half the simulation. Animation frames
    render without sensor noise (``ANIMATION_STYLE``), so they never draw
    from the surface's noise stream and the stills stay exactly as a
    stills-only pour renders them."""
    frames: List[Tuple[float, int, np.ndarray]] = []
    stills: List[Tuple[int, np.ndarray]] = []
    style = ANIMATION_STYLE if style is None else style
    next_at = [0.0]

    def on_frame(t, k, p, sim):
        if t + 1e-9 < next_at[0]:
            return
        next_at[0] += 1.0 / fps
        frame = sim.render(size, style)
        if label:
            _label_frame(frame, steps, k, p, size)
        frames.append((t, k, frame))

    def on_step_end(k, sim):
        if steps[k].primitive not in _BREAK_PRIMS:
            stills.append((k, sim.render(still_size, still_style)))

    simulate_route(steps, tempo, fps=30.0, config=config, seed=seed,
                   on_frame=on_frame if fps else None,
                   on_step_end=on_step_end if still_size else None, **kw)
    return frames, stills


def route_frames(steps: Sequence, tempo: float = 1.0, fps: float = 10.0,
                 size: int = 320, config: SimConfig = DEFAULT, seed: int = 0,
                 label: bool = True, style: Optional[dict] = None,
                 **kw) -> List[Tuple[float, int, np.ndarray]]:
    """(seconds, step index, BGR frame) at ``fps`` for a whole route, each
    frame labelled with the step it is in — the guide animation. (Use
    ``route_media`` when the per-step stills are wanted too.)"""
    return route_media(steps, tempo, fps=fps, size=size, still_size=None, config=config,
                       seed=seed, label=label, style=style, **kw)[0]


def step_stills(steps: Sequence, tempo: float = 1.0, size: int = 240,
                config: SimConfig = DEFAULT, seed: int = 0) -> List[Tuple[int, np.ndarray]]:
    """One still per pouring step: the canvas as that step ends."""
    return route_media(steps, tempo, fps=None, still_size=size, config=config, seed=seed)[1]


def frames_to_gif(frames: Sequence[np.ndarray], fps: float = 10.0,
                  path: Optional[str] = None) -> bytes:
    """Encode BGR frames as an animated GIF (bytes, and optionally a file).

    Every frame is quantised against ONE palette taken from the last frame
    (the fullest canvas: crema, foam, caption and progress colours all
    appear in it). Building a palette per frame was 10x slower and three
    times the bytes, and the frames of a pour share their colours anyway."""
    from PIL import Image
    if not frames:
        return b""
    rgb = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    pal = rgb[-1].quantize(colors=128)
    ims = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in rgb]
    buf = io.BytesIO()
    ims[0].save(buf, format="GIF", save_all=True, append_images=ims[1:],
                duration=int(1000 / fps), loop=0, optimize=False)
    data = buf.getvalue()
    if path:
        with open(path, "wb") as fh:
            fh.write(data)
    return data


def frames_to_mp4(frames: Sequence[np.ndarray], fps: float = 10.0,
                  crf: int = 23) -> Optional[bytes]:
    """Encode BGR frames as a browser-playable H.264 MP4 (yuv420p,
    faststart) and return its bytes; None when ffmpeg (imageio-ffmpeg) is
    not available or the encode fails, so callers fall back to
    ``frames_to_gif``. A pour animation is ~15-25 KB this way against 0.5-3
    MB as a GIF, and encodes several times faster (crf 23 keeps the
    step caption crisp; 28 saves another third)."""
    if not frames:
        return None
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    h, w = frames[0].shape[:2]
    # yuv420p needs even dimensions: pad by a pixel rather than rescale
    H, W = h + (h % 2), w + (w % 2)
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        gen = imageio_ffmpeg.write_frames(
            path, (W, H), pix_fmt_in="bgr24", pix_fmt_out="yuv420p", fps=fps,
            codec="libx264", quality=None, macro_block_size=1,
            output_params=["-crf", str(int(crf)), "-preset", "veryfast",
                           "-movflags", "+faststart"])
        gen.send(None)
        for f in frames:
            if f.shape[0] != H or f.shape[1] != W:
                f = cv2.copyMakeBorder(f, 0, H - f.shape[0], 0, W - f.shape[1],
                                       cv2.BORDER_REPLICATE)
            gen.send(np.ascontiguousarray(f))
        gen.close()
        with open(path, "rb") as fh:
            data = fh.read()
        return data or None
    except Exception:
        return None
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def contact_sheet(stills: Sequence[Tuple[int, np.ndarray]], steps: Sequence,
                  cols: int = 4) -> np.ndarray:
    """The per-step stills tiled with their step labels."""
    if not stills:
        return np.zeros((10, 10, 3), np.uint8)
    size = stills[0][1].shape[0]
    rows = (len(stills) + cols - 1) // cols
    sheet = np.full((rows * (size + 22), cols * size, 3), (30, 24, 20), np.uint8)
    for i, (k, img) in enumerate(stills):
        r, c = divmod(i, cols)
        y0, x0 = r * (size + 22), c * size
        sheet[y0:y0 + size, x0:x0 + size] = img
        cv2.putText(sheet, f"{i + 1}. {steps[k].name.title()}"[:28], (x0 + 6, y0 + size + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (236, 227, 214), 1, cv2.LINE_AA)
    return sheet
