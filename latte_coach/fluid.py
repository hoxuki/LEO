"""
fluid.py — the surface current: an inertial, incompressible flow on the
crema that the milk stream stirs, shared by ``pour_sim`` and
``model.seam_sim``, which draw the training pictures. The practice simulator,
``ui/touch_trainer/foam.js``, works out its current in its own way.

The kinematic terms of the pour model (the radial outflow at the impact and
the levelling drift) say where the surface goes *this* frame. What they
cannot do is remember: a real crema keeps moving after the stream has gone
by, and because the layer is (to a good approximation) incompressible, a
stream dragged through it sets up a return flow on both sides of its track.
That counter-rotating vortex pair is what curls a heart's lobes into its
notch, and the alternating eddies a wiggling stream sheds are what fold a
rosetta's leaves. This module carries that memory as a velocity field
(u, v) in R/s, advanced each frame stable-fluids style (Stam 1999):

  1. **Forcing.** Where the stream touches the surface, the current is
     pulled toward the spout's own velocity at rate ``k_couple`` over a
     channel as wide as the stream is fat (the old instantaneous drag is
     the limit ``k_couple -> inf``).
  2. **Self-advection.** The current is carried by itself plus the radial
     outflow and the drift (semi-Lagrangian), so a new drop pushes the
     eddies of the last one outward.
     A lifted stream (phi -> 0) plunges into the cup and sends most of its
     momentum down, not along the surface, so the coupling is scaled by
     ``couple_high + (1 - couple_high) * phi``. The hand speed the current
     follows is capped at ``force_speed`` (a wiggle's swings are faster than
     the film can be dragged; uncapped they pump chaotic side folds).
  3. **Damping.** The thin surface layer rides on the bulk; its motion dies
     with e-folding time ``1 / damping``.
  4. **Projection.** A masked Jacobi pressure solve removes the divergence,
     with the cup wall as a solid boundary (no flow through the rim).

The field lives on a coarse grid (``flow_n``, 80 cells) and is upsampled
bilinearly to the foam grid. When nothing forces it and it has decayed below
``_QUIET`` R/s, ``step`` returns None and costs nothing.

ponytail: Jacobi with a warm start (``jacobi_iters`` sweeps per frame)
leaves some long-wavelength divergence; a multigrid or a DCT solve is the
upgrade if a design ever needs an exactly incompressible far field.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np

_QUIET = 1e-3          # R/s: a current slower than this is no current at all


class SurfaceFlow:
    """The surface current on an ``n``-cell grid over [-extent, extent]^2."""

    def __init__(self, n: int, extent: float):
        self.n = n = int(n)
        ax = np.linspace(-extent, extent, n, dtype=np.float32)
        self.gx, self.gy = np.meshgrid(ax, ax)
        self.cell = float(ax[1] - ax[0])
        self.fluid = (self.gx ** 2 + self.gy ** 2) <= 1.0
        f = self.fluid.astype(np.float32)
        fp = np.pad(f, 1)
        # fluid neighbours of every cell (Neumann pressure at the wall)
        self._nb = {"e": fp[1:-1, 2:], "w": fp[1:-1, :-2], "s": fp[2:, 1:-1], "n": fp[:-2, 1:-1]}
        cnt = sum(self._nb.values())
        self._inv_cnt = np.where(self.fluid & (cnt > 0), 1.0 / np.maximum(cnt, 1.0), 0.0).astype(np.float32)
        self._solid = ~self.fluid
        self._bx = np.arange(n, dtype=np.float32)[None, :].repeat(n, 0)
        self._by = np.arange(n, dtype=np.float32)[:, None].repeat(n, 1)
        self.reset()

    def reset(self) -> None:
        n = self.n
        self.u = np.zeros((n, n), np.float32)
        self.v = np.zeros((n, n), np.float32)
        self.p = np.zeros((n, n), np.float32)
        self.active = False

    # ----------------------------------------------------------------- step
    def step(self, dt: float, cfg, spout: Optional[Tuple[float, float]] = None,
             spout_vel: Optional[Tuple[float, float]] = None, q: float = 0.0,
             phi: float = 0.0, outflow: float = 0.0,
             drift: Tuple[float, float] = (0.0, 0.0)) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Advance ``dt`` s and return the current (u, v) on this grid, or
        None while it is still. ``outflow`` is the radial source strength
        (R^2/s) at ``spout``; ``drift`` the levelling drift (R/s)."""
        # plain floats: a numpy-float64 spout would promote the float32 fields
        if spout is not None:
            spout = (float(spout[0]), float(spout[1]))
        if spout_vel is not None:
            spout_vel = (float(spout_vel[0]), float(spout_vel[1]))
        drift = (float(drift[0]), float(drift[1]))
        forced = (spout is not None and q > 0.0 and spout_vel is not None
                  and (spout_vel[0] or spout_vel[1]))
        if not forced and not self.active:
            return None
        u, v = self.u, self.v
        if self.active:
            # 2. carried by itself, the outflow and the drift
            cu, cv = u + drift[0], v + drift[1]
            if spout is not None and outflow > 0.0:
                dx, dy = self.gx - spout[0], self.gy - spout[1]
                r = np.sqrt(dx * dx + dy * dy)
                rr = np.maximum(r, cfg.r0)
                sp = outflow / (2.0 * math.pi * rr) * np.minimum(r / cfg.r0, 1.0)
                cu = cu + sp * dx / rr
                cv = cv + sp * dy / rr
            k = dt / self.cell
            mx, my = self._bx - cu * k, self._by - cv * k
            u = cv2.remap(u, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            v = cv2.remap(v, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            # 3. the bulk drags the layer to rest
            decay = math.exp(-cfg.damping * dt)
            u *= decay
            v *= decay
        if forced:
            # 1. the stream pulls the surface along with it
            sig = cfg.drag_sigma_min + cfg.drag_sigma_q * q * phi
            dx, dy = self.gx - spout[0], self.gy - spout[1]
            kc = cfg.couple_high + (1.0 - cfg.couple_high) * phi
            a = kc * (1.0 - math.exp(-cfg.k_couple * dt)) * np.exp(-(dx * dx + dy * dy) / (2.0 * sig * sig))
            # a jump between route elements reads as a huge hand speed for
            # one frame; no hand moves faster than the surface can follow
            svx, svy = cfg.k_drag * spout_vel[0], cfg.k_drag * spout_vel[1]
            sp = math.hypot(svx, svy)
            if sp > cfg.force_speed:
                svx, svy = svx * cfg.force_speed / sp, svy * cfg.force_speed / sp
            u += a * (svx - u)
            v += a * (svy - v)
        # 4. incompressible, and nothing crosses the rim
        u[self._solid] = 0.0
        v[self._solid] = 0.0
        self._project(u, v, cfg.jacobi_iters)
        self.u, self.v = u, v
        self.active = forced or float(np.abs(u).max() + np.abs(v).max()) > _QUIET
        if not self.active:
            self.reset()
            return None
        return u, v

    def _project(self, u: np.ndarray, v: np.ndarray, iters: int) -> None:
        c = self.cell
        up, vp = np.pad(u, 1), np.pad(v, 1)
        div = ((up[1:-1, 2:] - up[1:-1, :-2]) + (vp[2:, 1:-1] - vp[:-2, 1:-1])) * (0.5 * c)
        nb, inv, p = self._nb, self._inv_cnt, self.p
        for _ in range(int(iters)):
            pp = np.pad(p, 1)
            p = (pp[1:-1, 2:] * nb["e"] + pp[1:-1, :-2] * nb["w"]
                 + pp[2:, 1:-1] * nb["s"] + pp[:-2, 1:-1] * nb["n"] - div) * inv
        self.p = p
        # a wall neighbour mirrors the cell's own pressure (no flow through it)
        pp = np.pad(p, 1)
        pe = np.where(nb["e"] > 0, pp[1:-1, 2:], p)
        pw = np.where(nb["w"] > 0, pp[1:-1, :-2], p)
        ps = np.where(nb["s"] > 0, pp[2:, 1:-1], p)
        pn = np.where(nb["n"] > 0, pp[:-2, 1:-1], p)
        u -= (pe - pw) * (0.5 / c)
        v -= (ps - pn) * (0.5 / c)
        u[self._solid] = 0.0
        v[self._solid] = 0.0

    # ------------------------------------------------------------- helpers
    def sample(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """The current resampled to an ``n``-cell grid over the same extent."""
        if n == self.n:
            return self.u, self.v
        return (cv2.resize(self.u, (n, n), interpolation=cv2.INTER_LINEAR),
                cv2.resize(self.v, (n, n), interpolation=cv2.INTER_LINEAR))


if __name__ == "__main__":
    # self-check: a stream dragged across the cup leaves a decaying,
    # (nearly) divergence-free current with a vortex pair, and no flow at the rim
    from types import SimpleNamespace
    cfg = SimpleNamespace(r0=0.08, max_speed=3.5, damping=4.0, k_couple=30.0, k_drag=1.0, jacobi_iters=30,
                          drag_sigma_min=0.05, drag_sigma_q=0.02, couple_high=0.7, force_speed=2.5)
    f = SurfaceFlow(80, 1.08)
    for k in range(20):
        x = -0.5 + k * 0.05
        f.step(1 / 30, cfg, (x, 0.0), (1.5, 0.0), 1.0, 1.0, 0.1)
    assert f.active and f.u.max() > 0.3, f.u.max()
    # return flow: somewhere beside the track the current runs backward
    assert f.u[np.abs(f.gy) > 0.2].min() < -0.01, f.u[np.abs(f.gy) > 0.2].min()
    vort = (np.gradient(f.v, axis=1) - np.gradient(f.u, axis=0))
    assert vort.max() > 0 and vort.min() < 0
    assert np.abs(f.u[~f.fluid]).max() == 0.0
    peak = f.u.max()
    for _ in range(30):
        f.step(1 / 30, cfg)
    assert f.u.max() < 0.5 * peak, (f.u.max(), peak)
    for _ in range(400):
        f.step(1 / 30, cfg)
    assert not f.active and f.step(1 / 30, cfg) is None
    print("fluid ok")
