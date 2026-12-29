"""
seam_sim.py — the surface-flow pour model with ELEMENT IDENTITY: which pour
element every patch of foam came from, and the crema seams between them.

``latte_coach.pour_sim`` carries one scalar foam field, so two tiers that
touch merge into one white blob and a rosetta's swings fuse into a
teardrop: nothing in the field remembers that the foam arrived in separate
elements. A real cup does remember. When the flow stops and restarts, the
new drop surfaces as a separate raft of foam and pushes the previous one
aside; the thin film of crema squeezed between them shows as the dark line
that separates tulip tiers and rosetta leaves.

This module adds that memory as ONE extra advected field: the foam's
injection time, carried as foam-weighted time ``m = foam x t`` by the very
same semi-Lagrangian map as the foam (one more ``remap`` per frame; a
nearest-neighbour id field would not move at all, because a frame's
displacement is a fraction of a cell). The mean injection time ``m / foam``
of a cell says which element its foam came from (elements are poured one
after another), and the render draws a crema seam wherever two foam cells
of different elements touch, as dark as the cut between them was clean (a
flow left running through a stop leaves no seam: the tiers merge, as they
do in the cup). The same field gives

* per-element masks — each element's visible foam (``element_masks``);
* the VISIBLE element count, next to the count the route poured
  (``visible_elements``) — tiers pushed off the cup, swallowed by the
  next drop or merged by a bled cut no longer count;
* element layout along the design axis (``element_layout``) — the slot
  targets the inverse network learns.

The physics is a self-contained copy of ``pour_sim``'s (injection, radial
outflow, entrainment, levelling drift, diffusion; same constants; the
surface current is the shared ``latte_coach.fluid``), so
concurrent optimisation of ``pour_sim`` cannot move these labels, and the
cup tilt profile is a parameter here (``start_tilt``, ``level_at``: 22
degrees levelled by 75% of the pour reproduces ``pour_sim``). Nothing in
the app's UI, the JavaScript port or the trainer depends on this module; it
serves the simulated training set (``synthetic.generate_route_sample``) and
the reverse-engineer's re-simulation gate.

Element ids: every LOW pouring step (flood drop, pushed drop, dot) starts a
new element; a wiggle starts a new element at every swing reversal (each
half-oscillation lays one leaf), so a rosetta's leaves are separate
elements whose seams draw the leaf lines. HIGH steps (integration, drawn
lines, pull-throughs) surface almost no foam and never claim cells.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from latte_coach.fluid import SurfaceFlow

Point = Tuple[float, float]

# Mirrors of latte_coach.pour_sim's constants (kept local on purpose).
FLOW_Q = {"THIN": 0.35, "OPEN": 1.0, "PUSH": 0.85, "PULSE": 0.7, "STOP": 0.0}
HEIGHT_PHI = {"HIGH": 0.04, "LOW": 1.0, "LIFT": 0.0}
FAR = (0.0, -1.0)
# A low stream lands moving away from the barista and carries the film with
# it; that shove is what folds a wiggle's swings into nested, curved leaves
# (without it they stay a comb of bars). Off by default: the training sets and
# the networks were made without it. Pour a drawing with leaves at
# SeamConfig(n=192, jet=LEAF_JET) and show it with render(fine=True).
LEAF_JET = 1.4
LOW_ELEMENTS = ("flood_drop", "push_drop", "dot", "wiggle")
BREAKS = ("stop", "lift")


@dataclass
class SeamConfig:
    n: int = 192
    extent: float = 1.08
    k_inj: float = 0.125
    inj_radius: float = 0.035
    inj_sigma: float = 0.015
    k_push: float = 1.0
    push_floor: float = 0.30
    r0: float = 0.08
    k_entrain: float = 7.0
    entrain_low: float = 0.08
    entrain_sigma: float = 0.04
    drag_sigma_min: float = 0.05
    drag_sigma_q: float = 0.02
    k_drag: float = 1.0
    tilt_gain: float = 0.0045
    diffusion: float = 0.05
    max_speed: float = 3.5
    k_couple: float = 30.0          # the surface current (latte_coach.fluid), as pour_sim
    damping: float = 4.0
    couple_high: float = 0.7     # share of the coupling a lifted stream keeps (it plunges, not skims)
    force_speed: float = 2.5     # R/s: the fastest hand the current follows (a wiggle's swings are faster)
    jacobi_iters: int = 30
    flow_n: int = 80
    fluid: bool = True              # False = the old instantaneous drag, no surface current
    jet: float = 0.0                # R/s: how hard the landing milk shoves the film toward the far rim (see LEAF_JET)
    track_elements: bool = True     # the element-id field (off = plain pour_sim physics)
    min_phi: float = 0.5            # only a LOW spout floats enough foam to claim cells


def tilt_profile(progress: float, start_tilt: float = 22.0, level_at: float = 0.75) -> float:
    """Cup tilt in degrees: ``start_tilt`` toward the pitcher at the start,
    level once ``level_at`` of the pour has gone (pour_sim: 22, 0.75)."""
    return float(start_tilt) * max(0.0, 1.0 - progress / max(level_at, 1e-3))


class SeamSurface:
    """The foam field plus the id of the element that owns each cell."""

    def __init__(self, config: SeamConfig = SeamConfig(), seed: int = 0):
        self.cfg = config
        n = config.n
        self.foam = np.zeros((n, n), np.float32)
        self.m = np.zeros((n, n), np.float32)          # foam x injection time
        self.t = 0.0
        self.poured = 0.0
        self.element = 0                               # id new foam is stamped with
        self.cut: Dict[int, float] = {}                # element -> how cleanly it was cut from the last
        self.group: Dict[int, int] = {}                # element -> route step index
        self.birth: Dict[int, float] = {}              # element -> time it started
        self.kind: Dict[int, str] = {}                 # element -> "drop" | "swing"
        self._rng = np.random.default_rng(seed)
        ax = np.linspace(-config.extent, config.extent, n, dtype=np.float32)
        self.gx, self.gy = np.meshgrid(ax, ax)
        self.cell = float(ax[1] - ax[0])
        self.inside = (self.gx ** 2 + self.gy ** 2) <= 1.0
        self._bx = np.arange(n, dtype=np.float32)[None, :].repeat(n, 0)
        self._by = np.arange(n, dtype=np.float32)[:, None].repeat(n, 1)
        self._prev_spout: Optional[Point] = None
        self.tilt = 0.0
        self.flow = SurfaceFlow(min(config.flow_n, n), config.extent)
        mottle = self._rng.normal(0, 1, (max(n // 8, 2), max(n // 8, 2))).astype(np.float32)
        mottle = cv2.resize(mottle, (n, n), interpolation=cv2.INTER_CUBIC)
        self.mottle = cv2.GaussianBlur(mottle, (0, 0), n / 40.0)

    # ------------------------------------------------------------ elements
    def new_element(self, cut: float = 1.0, group: int = -1, kind: str = "drop") -> int:
        """Start stamping new foam as a new element; ``cut`` is how cleanly
        the flow was stopped before it (1 = a clean stop, 0 = poured
        straight through)."""
        self.element += 1
        self.cut[self.element] = float(min(max(cut, 0.0), 1.0))
        self.group[self.element] = int(group)
        self.birth[self.element] = self.t
        self.kind[self.element] = kind
        return self.element

    # ------------------------------------------------------------- physics
    def step(self, dt: float, spout: Optional[Point] = None, q: float = 0.0,
             phi: float = 0.0, spout_vel: Optional[Point] = None,
             tilt: Optional[float] = None) -> None:
        cfg = self.cfg
        dt = float(min(max(dt, 0.0), 0.1))
        if dt <= 0.0:
            return
        if spout is not None and spout_vel is None:
            spout_vel = ((0.0, 0.0) if self._prev_spout is None
                         else ((spout[0] - self._prev_spout[0]) / dt,
                               (spout[1] - self._prev_spout[1]) / dt))
        self._prev_spout = spout
        vx = np.zeros_like(self.foam)
        vy = np.zeros_like(self.foam)
        pouring = spout is not None and q > 0.0
        r2 = None
        strength = 0.0
        if pouring:
            strength = cfg.k_push * cfg.k_inj * q * (cfg.push_floor + (1.0 - cfg.push_floor) * phi)
        drift = (0.0, 0.0)
        if tilt is not None:
            dtilt = self.tilt - tilt
            self.tilt = tilt
            if dtilt > 0:
                drift = (FAR[0] * cfg.tilt_gain * dtilt / dt, FAR[1] * cfg.tilt_gain * dtilt / dt)
        push = spout_vel
        if cfg.jet and pouring and phi >= cfg.min_phi:
            push = (spout_vel[0] + FAR[0] * cfg.jet * q, spout_vel[1] + FAR[1] * cfg.jet * q)
        cur = (self.flow.step(dt, cfg, spout if pouring else None, push, q, phi, strength, drift)
               if cfg.fluid else None)
        if pouring:
            px, py = spout
            dx, dy = self.gx - px, self.gy - py
            r2 = dx * dx + dy * dy
            r = np.sqrt(r2)
            rr = np.maximum(r, cfg.r0)
            speed = strength / (2.0 * math.pi * rr)
            speed = np.where(r < cfg.r0, speed * (r / cfg.r0), speed)
            vx += speed * dx / rr
            vy += speed * dy / rr
            if not cfg.fluid and spout_vel is not None and (spout_vel[0] or spout_vel[1]):
                g = np.exp(-r2 / (2.0 * (cfg.drag_sigma_min + cfg.drag_sigma_q * q * phi) ** 2))
                vx += cfg.k_drag * spout_vel[0] * g
                vy += cfg.k_drag * spout_vel[1] * g
        vx += drift[0]
        vy += drift[1]
        if cur is not None:
            cu, cv_ = self.flow.sample(cfg.n)
            vx += cu
            vy += cv_
        mag = np.sqrt(vx * vx + vy * vy)
        scale = np.where(mag > cfg.max_speed, cfg.max_speed / np.maximum(mag, 1e-9), 1.0)
        vx *= scale
        vy *= scale
        if pouring or (tilt is not None) or cur is not None:
            map_x = self._bx - vx * dt / self.cell
            map_y = self._by - vy * dt / self.cell
            self.foam = cv2.remap(self.foam, map_x, map_y, cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            if cfg.track_elements:
                self.m = cv2.remap(self.m, map_x, map_y, cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        if pouring:
            ent = cfg.k_entrain * q * (cfg.entrain_low + (1.0 - cfg.entrain_low) * (1.0 - phi)) * dt
            # entrainment and injection only touch a window around the impact
            # (beyond ~5 sigma both are exactly nothing in float32)
            win = self._window(spout, max(5.0 * cfg.entrain_sigma, cfg.inj_radius + 6.0 * cfg.inj_sigma))
            r2w = r2[win]
            keep = (1.0 - np.clip(ent * np.exp(-r2w / (2.0 * cfg.entrain_sigma ** 2)), 0, 1)).astype(np.float32)
            self.foam[win] *= keep
            if cfg.track_elements:
                self.m[win] *= keep
            if phi > 0:
                r = np.sqrt(r2)
                g = 0.5 * (1.0 - np.tanh((r - cfg.inj_radius) / cfg.inj_sigma))
                area = cfg.k_inj * q * phi * dt
                self.poured += area
                per_cell = area / max(float(g.sum()) * self.cell * self.cell, 1e-6)
                add = (g[win] * per_cell).astype(np.float32)
                if cfg.track_elements:
                    if phi >= cfg.min_phi:
                        self.m[win] += add * np.float32(self.t)
                    else:
                        # a HIGH stream's trace of foam is not an element:
                        # it takes the age of the foam it lands in
                        old = self.foam[win]
                        tbar = np.where(old > 0.05, self.m[win] / np.maximum(old, 1e-4), 0.0)
                        self.m[win] += add * tbar.astype(np.float32)
                self.foam[win] += add
        if cfg.diffusion > 0 and (pouring or tilt is not None or cur is not None):
            sigma = cfg.diffusion * math.sqrt(dt * 30.0) * 0.5
            if sigma > 0.05:
                self.foam = cv2.GaussianBlur(self.foam, (0, 0), sigma)
                if cfg.track_elements:
                    self.m = cv2.GaussianBlur(self.m, (0, 0), sigma)
        if cfg.track_elements:
            # clipping the foam keeps each cell's mean injection time
            over = self.foam > 1.0
            if over.any():
                self.m[over] /= self.foam[over]
            np.maximum(self.m, 0.0, out=self.m)
            self.m[~self.inside] = 0.0
        np.clip(self.foam, 0.0, 1.0, out=self.foam)
        self.foam[~self.inside] = 0.0
        self.t += dt

    def _window(self, spout: Point, radius: float) -> Tuple[slice, slice]:
        """Grid slices covering a disc of ``radius`` (cup units) at ``spout``."""
        cfg = self.cfg
        n = cfg.n

        def idx(v):
            return (v + cfg.extent) / self.cell

        x0 = max(int(math.floor(idx(spout[0] - radius))), 0)
        x1 = min(int(math.ceil(idx(spout[0] + radius))) + 1, n)
        y0 = max(int(math.floor(idx(spout[1] - radius))), 0)
        y1 = min(int(math.ceil(idx(spout[1] + radius))) + 1, n)
        return slice(y0, max(y1, y0)), slice(x0, max(x1, x0))

    @property
    def eid(self) -> np.ndarray:
        """Element id per cell (0 = none): the element that was being
        poured at the cell's mean foam injection time."""
        if not self.cfg.track_elements or self.element == 0:
            return np.zeros(self.foam.shape, np.int32)
        births = np.array([self.birth[k] for k in range(1, self.element + 1)], np.float64)
        tbar = self.m / np.maximum(self.foam, 1e-4)
        e = np.searchsorted(births, tbar.astype(np.float64) + 1e-6, side="right")
        e[self.foam < 0.05] = 0
        if self.element < 255:
            # a 3x3 majority (median) filter drops one-cell islands that the
            # blending at an element boundary leaves behind
            e = cv2.medianBlur(e.astype(np.uint8), 3)
        return e.astype(np.int32)

    # -------------------------------------------------------------- output
    def mask(self, size: Optional[int] = None, thr: float = 0.5) -> np.ndarray:
        m = (self.seamed_foam() > thr).astype(np.uint8) * 255
        if size and size != self.cfg.n:
            m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
        return m

    def seam_field(self, thr: float = 0.5) -> np.ndarray:
        """Seam strength per cell (0-1): foam cells that touch foam of a
        different element, weighted by how cleanly the newer of the two was
        cut from the flow before it."""
        if not self.cfg.track_elements or self.element < 2:
            return np.zeros_like(self.foam)
        e = self.eid.astype(np.int32)
        on = (self.foam > thr) & (e > 0)
        cut = np.zeros(self.element + 1, np.float32)
        for k, v in self.cut.items():
            cut[k] = v
        seam = np.zeros(self.foam.shape, np.float32)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = e
            b = np.roll(np.roll(e, -dy, 0), -dx, 1)
            ob = np.roll(np.roll(on, -dy, 0), -dx, 1)
            diff = on & ob & (a != b)
            if not diff.any():
                continue
            s = cut[np.maximum(a, b)] * diff
            seam = np.maximum(seam, s)
            # mark the neighbour side too, so the line is two cells wide at most
            seam = np.maximum(seam, np.roll(np.roll(s, dy, 0), dx, 1))
        return seam

    def seamed_foam(self, depth: float = 0.9) -> np.ndarray:
        """The foam field with the crema seams pressed into it."""
        s = self.seam_field()
        if not s.any():
            return self.foam
        return np.clip(self.foam * (1.0 - depth * s), 0.0, 1.0)

    def fine_foam(self, span: int, thr: float = 0.5, depth: float = 0.9) -> np.ndarray:
        """The foam at ``span`` pixels across the grid, its crema lines about
        one pixel wide. ``seamed_foam`` draws them two cells wide, which eats
        a rosetta's leaves (three or four cells each)."""
        big = 2 * span
        up = lambda a: cv2.resize(a, (big, big), interpolation=cv2.INTER_LINEAR)     # noqa: E731
        foam = np.clip(up(self.foam), 0.0, 1.0)
        if self.cfg.track_elements and self.element > 1:
            births = np.array([self.birth[k] for k in range(1, self.element + 1)], np.float64)
            cut = np.array([0.0] + [self.cut[k] for k in range(1, self.element + 1)], np.float32)
            e = np.searchsorted(births, (up(self.m) / np.maximum(foam, 1e-4)).astype(np.float64) + 1e-6, side="right")
            seam = np.zeros_like(foam)
            for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
                line = (e[a] != e[b]) & (foam[a] > thr) & (foam[b] > thr)
                seam[a] = np.maximum(seam[a], cut[np.maximum(e[a], e[b])] * line)
            seam = np.clip(1.4 * cv2.GaussianBlur(seam, (0, 0), 0.6), 0.0, 1.0)
            foam = foam * (1.0 - depth * seam)
        return cv2.resize(foam, (span, span), interpolation=cv2.INTER_AREA)

    def element_masks(self, thr: float = 0.5) -> Dict[int, np.ndarray]:
        """{element id: bool mask of the cells its foam still covers}."""
        f = self.seamed_foam()
        on = f > thr
        e = self.eid.astype(np.int32)
        return {k: (on & (e == k)) for k in range(1, self.element + 1)}

    def render(self, size: int = 512, style: Optional[dict] = None,
               cup: Optional[Tuple[int, int, int]] = None,
               seams: bool = True, fine: bool = False) -> np.ndarray:
        """A top-down photo-like BGR image (pour_sim's render, with seams;
        ``fine`` draws them at the picture's scale, see ``fine_foam``)."""
        st = {"crema": (28, 72, 142), "white": (238, 243, 246), "table": (60, 70, 85),
              "rim": (225, 228, 232), "mottle": 9.0, "edge_dark": 0.18,
              "vignette": 0.10, "noise": 1.5}
        if style:
            st.update(style)
        if cup is None:
            cx = cy = size // 2
            r = int(size * 0.42)
        else:
            cx, cy, r = cup
        img = np.zeros((size, size, 3), np.float32)
        img[:] = st["table"]
        cv2.circle(img, (cx, cy), int(r * 1.18), st["rim"], -1, cv2.LINE_AA)
        crema = np.zeros((size, size, 3), np.float32)
        crema[:] = st["crema"]
        span = int(round(2 * r * self.cfg.extent))
        mot = cv2.resize(self.mottle, (span, span), interpolation=cv2.INTER_LINEAR)
        if fine:
            foam = self.fine_foam(span)
        else:
            surface = self.seamed_foam() if seams else self.foam
            foam = cv2.resize(surface, (span, span), interpolation=cv2.INTER_LINEAR)
        x0, y0 = cx - span // 2, cy - span // 2
        xs0, ys0 = max(0, x0), max(0, y0)
        xs1, ys1 = min(size, x0 + span), min(size, y0 + span)
        sub = (slice(ys0, ys1), slice(xs0, xs1))
        src = (slice(ys0 - y0, ys1 - y0), slice(xs0 - x0, xs1 - x0))
        canvas = crema.copy()
        canvas[sub] += (mot[src] * st["mottle"])[:, :, None]
        f = np.zeros((size, size), np.float32)
        f[sub] = foam[src]
        lo, hi = st.get("transfer", (0.40, 0.78))
        f = np.clip((f - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        f = f * f * (3.0 - 2.0 * f)
        edge = cv2.GaussianBlur(f, (0, 0), 1.2) - cv2.GaussianBlur(f, (0, 0), 3.5)
        dark = np.clip(-edge, 0, 1) * st["edge_dark"]
        white = np.array(st["white"], np.float32)
        out = canvas * (1.0 - f[:, :, None]) + white * f[:, :, None]
        out *= (1.0 - dark[:, :, None])
        disc = np.zeros((size, size), np.uint8)
        cv2.circle(disc, (cx, cy), r, 255, -1, cv2.LINE_AA)
        d = disc.astype(np.float32)[:, :, None] / 255.0
        img = img * (1.0 - d) + out * d
        yy, xx = np.mgrid[0:size, 0:size]
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(r, 1)
        img *= (1.0 - st["vignette"] * np.clip(rr, 0, 1) ** 2)[:, :, None]
        if st["noise"]:
            img += self._rng.normal(0, st["noise"], img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)


# ══════════════════════════════ driving it ═════════════════════════════════
def _swing_index(step, p: float) -> int:
    """Which half-oscillation of a wiggle step the spout is in at ``p``."""
    n_seg = max(len(step.path) - 1, 1)
    return min(int(p * n_seg), n_seg - 1)


def simulate(steps: Sequence, tempo: float = 1.0, fps: float = 30.0,
             config: SeamConfig = SeamConfig(), seed: int = 0,
             flow_scale: float = 1.0, timing_scale: float = 1.0,
             bleed: float = 0.0, start_tilt: float = 22.0, level_at: float = 0.75,
             on_frame: Optional[Callable[[float, int, float, SeamSurface], None]] = None
             ) -> SeamSurface:
    """Pour a ``spout.Step`` route (``pour_sim.simulate_route``'s schedule),
    stamping element ids: a new element at every LOW pouring step and at
    every swing reversal of a wiggle. ``bleed`` (flow left running through
    the stops) weakens the seam the next element draws: cut = 1 - 2 x bleed,
    so a bleed of 0.5 or more merges the tiers completely."""
    sim = SeamSurface(config, seed)
    total = sum(s.seconds for s in steps) / max(tempo, 1e-6)
    dt = 1.0 / fps
    elapsed = 0.0
    last_q = 0.0
    prev_prim = None
    cut_after_break = max(0.0, 1.0 - 2.0 * bleed)
    for k, s in enumerate(steps):
        dur = s.seconds / max(tempo, 1e-6)
        if s.primitive in BREAKS:
            dur *= timing_scale
        n_frames = max(int(round(dur * fps)), 1)
        q = FLOW_Q.get(s.flow, 0.5) * flow_scale * min(max(tempo, 1e-6), 2.0)
        phi = HEIGHT_PHI.get(s.height, 1.0)
        after_break = k > 0 and steps[k - 1].primitive in BREAKS
        low = s.primitive in LOW_ELEMENTS and phi >= config.min_phi
        if low:
            # a new element; a drop poured straight on from the last one
            # (no stop between) is cut only as cleanly as the flow was
            cut = cut_after_break if (after_break or prev_prim is None
                                      or prev_prim not in LOW_ELEMENTS) else 0.35
            sim.new_element(cut, group=k, kind="swing" if s.wiggle else "drop")
        swing = 0
        for j in range(n_frames):
            p = (j + 0.5) / n_frames
            pos = s.point_at(p)
            if s.wiggle and low:
                w = _swing_index(s, p)
                if w != swing:
                    swing = w
                    sim.new_element(1.0, group=k, kind="swing")   # each swing lays its own leaf
            if s.primitive in BREAKS:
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
                     tilt=tilt_profile(elapsed / max(total, 1e-6), start_tilt, level_at))
            elapsed += dt
            if on_frame is not None:
                on_frame(elapsed, k, p, sim)
        if s.primitive not in BREAKS:
            prev_prim = s.primitive
    return sim


# ═══════════════════════════ reading the cup ═══════════════════════════════
def visible_elements(sim: SeamSurface, min_frac: float = 0.003,
                     min_cut: float = 0.5, min_frac_swing: float = 0.0015) -> Dict[int, dict]:
    """The elements a viewer can tell apart, grouped by route step.

    An element is visible when its foam covers at least ``min_frac`` of the
    cup (``min_frac_swing`` for one swing of a wiggle: a leaf); a visible element whose seam to the element before it is weaker
    than ``min_cut`` (a bled stop) merges into that element. Returns
    {route step index: {"elements": [ids], "area": fraction of the cup,
    "swings": visible swings (wiggle steps)}} in pour order."""
    masks = sim.element_masks()
    cup_cells = float(sim.inside.sum())
    out: Dict[int, dict] = {}
    last_group = None
    for k in sorted(masks):
        area = masks[k].sum() / cup_cells
        if area < (min_frac_swing if sim.kind.get(k) == "swing" else min_frac):
            continue
        g = sim.group.get(k, -1)
        merged = sim.cut.get(k, 1.0) < min_cut and last_group is not None
        key = last_group if merged else g
        rec = out.setdefault(key, {"elements": [], "area": 0.0, "swings": 0})
        rec["elements"].append(k)
        rec["area"] += float(area)
        rec["swings"] += 1
        last_group = key
    return out


def element_layout(sim: SeamSurface, axis: Tuple[float, float] = (0.0, -1.0),
                   min_frac: float = 0.003) -> List[dict]:
    """Per visible element, in pour order: centroid (cup units), its
    position and extent along the design ``axis`` (unit vector; the default
    points at the far rim, where a tulip's first tier is pushed) and across
    it, and its area as a fraction of the cup."""
    masks = sim.element_masks()
    cup_cells = float(sim.inside.sum())
    ax, ay = axis
    out = []
    for k in sorted(masks):
        m = masks[k]
        area = m.sum() / cup_cells
        if area < min_frac:
            continue
        xs, ys = sim.gx[m], sim.gy[m]
        along = xs * ax + ys * ay
        across = xs * (-ay) + ys * ax
        out.append({"id": k, "group": sim.group.get(k, -1),
                    "cx": float(xs.mean()), "cy": float(ys.mean()),
                    "along": float(along.mean()), "along_lo": float(along.min()),
                    "along_hi": float(along.max()), "across": float(across.mean()),
                    "width": float(across.max() - across.min()), "area": float(area),
                    "cut": sim.cut.get(k, 1.0)})
    return out


def rotate(sim: SeamSurface, degrees: float) -> SeamSurface:
    """Turn the poured cup by ``degrees`` about its centre (a photo can be
    taken from any side): the foam and its injection-time field move
    together, so element ids and seams survive the turn. In place."""
    n = sim.cfg.n
    M = cv2.getRotationMatrix2D(((n - 1) / 2.0, (n - 1) / 2.0), float(degrees), 1.0)
    sim.foam = cv2.warpAffine(sim.foam, M, (n, n), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    sim.m = cv2.warpAffine(sim.m, M, (n, n), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    sim.foam[~sim.inside] = 0.0
    sim.m[~sim.inside] = 0.0
    return sim
