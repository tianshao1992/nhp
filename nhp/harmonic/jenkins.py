"""分布式接触 / Harmonic balance with one two-tangent law per area share."""

from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np

from ..forces.analytic.fourier import basis
from ..forces.events import closed_windows
from ..forces.jenkins import Law, project, stick_violation


def phasors(q):
    """[DC, a1, b1, ...] → [DC, a1-i b1, ...], angular harmonics first."""
    return np.concatenate([q[..., :1], q[..., 1::2] - 1j * q[..., 2::2]], axis=-1).transpose(
        2, 0, 1
    )


def pairs(q):
    h, n = q.shape
    out = np.empty((n, 2 * h - 1))
    out[:, 0] = q[0].real
    out[:, 1::2], out[:, 2::2] = q[1:].real.T, -q[1:].imag.T
    return out.reshape(-1, 3, 2 * h - 1)


def _anderson(f, q, mix):
    """Anderson mixing of recent residuals with rank-revealing least squares."""
    points, residuals = [], []
    for step in range(1, 76):
        r = f(q)
        if np.max(np.abs(r)) < 1e-9:
            return q, step
        x = q + mix * r
        if points:
            dr = np.array(residuals) - r.ravel()
            c = np.linalg.lstsq(dr.T, -r.ravel(), rcond=1e-9)[0]
            q = x + (c @ (np.array(points) - x.ravel())).reshape(q.shape)
        else:
            q = x
        residuals = residuals[-6:] + [r.ravel()]
        points = points[-6:] + [x.ravel()]
    raise RuntimeError(f"No convergence, last residual {np.max(abs(r)):.3g} um")


@dataclass
class Orbit:
    displacement: np.ndarray
    reaction: np.ndarray
    opened: np.ndarray
    slipped: np.ndarray
    defect: np.ndarray
    iterations: int
    preload_offset: np.ndarray | None = None

    @property
    def work(self):
        """Each joint's shear loss per period, in force times displacement units."""
        product = self.reaction[:, :, 1:] * self.displacement[:, :, 1:].conj()
        return np.pi * np.arange(len(product)) @ product.imag.sum(axis=2)

    def contact_arcs(self, law):
        """Number of closed arcs per patch, 0 for separated and −1 for always closed."""
        normal = law.kn * self.displacement[:, :, 0].T
        normal[:, 0] += (
            law.preload if self.preload_offset is None else law.preload + self.preload_offset
        )
        count = np.empty(len(normal), dtype=int)
        for j, row in enumerate(normal):
            arcs, full = closed_windows(np.stack([row.real, -row.imag], axis=1))
            count[j] = -1 if full else len(arcs)
        return count

    def false_stick(self, law):
        """Reject impossible stick histories, globally or within one closed arc."""
        if law.mu == 0:
            # Frictionless contact has no stick state, even though slipped is False.
            return np.zeros_like(self.opened)
        q = pairs(self.displacement.reshape(len(self.displacement), -1))
        trial = q * _stiffness(law)
        if self.preload_offset is not None:
            trial[:, 0, 0] += law.preload + self.preload_offset
            law = replace(law, preload=0.0)
        stuck = (self.opened == 0) & ~self.slipped
        bound = np.zeros(len(stuck))
        bound[stuck] = stick_violation(trial[stuck], law)
        # 闭合弧两端均为零切力。No constant offset can bridge different endpoints.
        for i in np.flatnonzero((self.opened > 0) & (self.opened < 1) & ~self.slipped):
            normal = trial[i, 0].copy()
            normal[0] += law.preload
            coeff = np.insert(normal, 1, 0.0).reshape(-1, 2)
            elastic = law.kt * q[i, 1:, 1:]
            margin = 32 * len(coeff) * np.finfo(float).eps * np.sum(abs(elastic))
            for arc in closed_windows(coeff)[0]:
                left, right = basis(arc, len(coeff))[:, 2:]
                gap = np.linalg.norm(elastic @ (right - left))
                bound[i] = max(bound[i], 0.5 * gap - margin)
        return bound


def _stiffness(law):
    return np.array([law.kn, law.kt, law.kt])[:, None]


def _system(g, free, area):
    if np.iscomplexobj(area):
        raise ValueError("Expected real areas")
    g, free, area = np.asarray(g), np.asarray(free), np.asarray(area, dtype=float)
    n = 3 * area.size
    if area.ndim != 1 or not np.all(area > 0) or not np.isclose(area.sum(), 1, rtol=1e-9):
        raise ValueError("Need positive area fractions summing to one")
    if free.ndim != 2 or len(free) < 2 or free.shape[1] != n or g.shape != (len(free), n, n):
        raise ValueError("Expected (H+1,3p,3p) and (H+1,3p), H >= 1")
    if any(not np.isfinite(z).all() or z[0].imag.any() for z in (g, free)):
        raise ValueError("Expected finite data and real DC terms")
    return g, free, area


def _seed(g, free, area, stiffness, initial):
    n = free.shape[1]
    # 全粘预测，零激励阶不用分解 / Only solve driven harmonics for the seed.
    if initial is None:
        k = np.kron(area, stiffness.ravel())
        seed = np.zeros_like(free, dtype=complex)
        for h in np.flatnonzero(np.any(free, axis=1)):
            seed[h] = np.linalg.solve(np.eye(n) + g[h] * k, free[h])
    else:
        initial = np.asarray(initial)
        if (
            initial.shape != (len(free), len(area), 3)
            or not np.isfinite(initial).all()
            or initial[0].imag.any()
        ):
            raise ValueError("Expected finite initial displacement phasors with real DC")
        seed = initial.reshape(free.shape)
    return pairs(seed)


def solve_jenkins(g, free, area, law, *, mix=1.0, initial=None):
    """Solve qₕ + Gₕ Fₕ(q) = freeₕ, with normal, radial and axial rows per patch.

    输入为复幅 a−ib，首行直流。Area fractions multiply both stiffness and
    preload. Closure defects are returned BEFORE scaling by patch area.
    mix damps the update only. Always test the unscaled fixed point residual.
    initial accepts an Orbit displacement with shape (H+1, patches, 3).
    """
    g, free, area = _system(g, free, area)
    if not 0 < mix <= 1:
        raise ValueError("Require 0 < mix <= 1")
    stiffness = _stiffness(law)

    def contact(q):
        force, opened, slip, defect = project(q * stiffness, law)
        return phasors(force * area[:, None, None]), opened, slip, defect

    def residual(q):
        fh = contact(q)[0].reshape(free.shape)
        return pairs(free - (g @ fh[..., None])[..., 0]) - q

    seed = _seed(g, free, area, stiffness, initial)
    q, steps = _anderson(residual, seed, mix)
    return Orbit(phasors(q), *contact(q), steps)


@dataclass(frozen=True)
class PhaseCheck:
    law: Law
    orbit: Orbit
    violation: float
    agreements: int
    passed: bool


def refine_jenkins(g, free, area, law, *, max_samples, rtol=1e-3, confirmations=2, mix=1.0):
    """Double tangential steps on the same HB grid. Inspect history[-1].passed.

    Require agreement of sliding and opening sets, relative changes in
    displacement and per-patch losses, and no full-stick contradiction on
    either grid. Require two consecutive agreements by default. 仅检验切向
    积分自洽，不能证明谐波阶数足够或解支唯一。
    """
    if law.method == "continuous":
        raise ValueError("For continuous histories refine both ODE tolerance and panels")
    if not isinstance(max_samples, Integral) or max_samples < law.samples or not 0 < rtol < 1:
        raise ValueError("Need max_samples >= initial samples and 0 < rtol < 1")
    if (
        not isinstance(confirmations, Integral)
        or isinstance(confirmations, bool)
        or confirmations < 1
    ):
        raise ValueError("Need a positive integer number of confirmations")
    history = []
    agreements = 0
    while law.samples <= max_samples:
        a = solve_jenkins(g, free, area, law, mix=mix)
        violation = float(a.false_stick(law).max())
        agrees = False
        if history and not violation and not history[-1].violation:
            prev = history[-1].orbit
            # 零耗能时允许相量点积的舍入 / Roundoff scale for pure stick.
            product = abs(a.reaction[:, :, 1:]) * abs(a.displacement[:, :, 1:])
            scale = np.pi * np.arange(len(product)) @ product.sum(axis=(1, 2))
            noise = 64 * np.finfo(float).eps * scale
            agrees = bool(
                np.array_equal(a.slipped, prev.slipped)
                and np.array_equal(a.opened > 0, prev.opened > 0)
                and np.max(abs(a.displacement - prev.displacement))
                <= rtol * np.max(abs(a.displacement))
                and np.max(abs(a.reaction - prev.reaction)) <= rtol * np.max(abs(a.reaction))
                and np.sum(abs(a.work - prev.work)) <= rtol * np.sum(abs(a.work)) + noise
            )
        agreements = agreements + 1 if agrees else 0
        history.append(PhaseCheck(law, a, violation, agreements, agreements >= confirmations))
        if history[-1].passed:
            break
        law = replace(law, samples=2 * law.samples)
    return history
