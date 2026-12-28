"""法向接触开闭的分段仿射路径 / Pressure and one-sided sensitivities along a gap profile."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from research.mistuning import botto, botto_fe
from research.mistuning import botto_friction as bf
from research.mistuning import botto_static as bs


@dataclass
class Trace:
    knots: np.ndarray
    intercept: np.ndarray
    slope: np.ndarray
    opened: np.ndarray

    def index(self, h, side="right"):
        h = np.asarray(h, dtype=float)
        if not np.isfinite(h).all() or np.any((h < self.knots[0]) | (h > self.knots[-1])):
            raise ValueError("Outside the traced interval")
        return np.searchsorted(self.knots[1:-1], h, side=side)

    def signed(self, h):
        """Signed compression z = u-s [mm]. Force = kn max(z,0)."""
        i = self.index(h)
        return self.intercept[i] + np.asarray(h)[..., None] * self.slope[i]

    def tangent(self, h, side="right"):
        """One-sided derivative of compression u [mm/μm]. Open springs transmit no force."""
        i = self.index(h, side)
        return np.where(self.opened[i], 0.0, self.slope[i])


def trace(w, b0, b1, end=50.0, *, tol=1e-11, budget=1000):
    """s ⟂ u = b0 + h b1 + W s. Cover 0 ≤ h ≤ end with verified affine intervals."""
    if not 0 < tol < end or not np.isfinite(end):
        raise ValueError("Check depth range and event tolerance")
    w, b0, b1 = (np.asarray(a, dtype=float) for a in (w, b0, b1))
    if (
        b0.ndim != 1
        or b0.shape != b1.shape
        or w.shape != (b0.size, b0.size)
        or not all(np.isfinite(a).all() for a in (w, b0, b1))
    ):
        raise ValueError("Check the contact operator and affine terms")
    rhs = np.column_stack((b0, b1))
    queue = [(0.0, end)]
    pieces = []
    while queue:
        if budget <= 0:
            raise RuntimeError("Too many contact intervals")
        budget -= 1
        a, b = queue.pop()
        h = (a + b) / 2
        s, u = bs.complement(b0 + h * b1, w)
        opened = u < s
        # 解常量及导数两个右端 / Constant term and slope on this active set.
        slack = np.zeros_like(rhs)
        if np.any(opened):
            block = w[np.ix_(opened, opened)]
            slack[opened] = cho_solve(cho_factor(block), -rhs[opened])
        z = rhs + w @ slack
        z[opened] = -slack[opened]
        # 切换只可能发生在仿射余量的零点 / Intersect all affine half-lines.
        c, d = np.where(opened[:, None], -z, z).T
        lo = np.max(-c[d > 0] / d[d > 0], initial=a)
        hi = np.min(-c[d < 0] / d[d < 0], initial=b)
        if lo > h + tol or hi < h - tol or np.any(c[d == 0] < 0):
            raise ValueError("Invalid contact interval")
        if lo >= hi:
            # A simultaneous opening and closure may leave only the midpoint admissible.
            if not a < h < b:
                raise ValueError("Unresolved simultaneous events")
            queue.extend([(a, h), (h, b)])
            continue
        if lo - a > tol:
            queue.append((a, lo))
        else:
            lo = a
        if b - hi > tol:
            queue.append((hi, b))
        else:
            hi = b
        pieces.append((lo, hi, opened, z))
    left, right, opened, z = map(np.array, zip(*sorted(pieces, key=lambda x: x[0])))
    if not np.array_equal(left[1:], right[:-1]):
        raise ValueError("Gap in the contact path")
    offset, gradient = z[:, :, 0], z[:, :, 1]
    start = offset + gradient * left[:, None]
    stop = offset + gradient * right[:, None]
    if np.any(np.where(opened, np.maximum(start, stop), -np.minimum(start, stop)) > 1e-11):
        raise ValueError("Violation of the unilateral inequalities")
    np.testing.assert_allclose(stop[:-1], start[1:], atol=1e-11, rtol=0)
    return Trace(np.r_[left, end], offset, gradient, opened)


def relief(face, pull, profile, **kwargs):
    return trace(face.reduced, face.free * pull, -face.reduced @ profile, **kwargs)


def verify(k, ids, pull, kn, profile, curve):
    """Rebuild and solve the 1267 equations at every segment midpoint."""
    worst = np.zeros(3)
    mid = (curve.knots[:-1] + curve.knots[1:]) / 2
    for i, h in enumerate(mid):
        gap = h * profile
        q = bs.direct(k, ids, kn, pull, gap)
        z = q[ids] - gap
        state = z < 0
        np.testing.assert_array_equal(state, curve.opened[i])
        err = max(abs(z - curve.signed(h))) * kn
        eq = bs.residual(k, ids, kn, pull, gap, q)
        # 固定当前压紧集合后解灵敏度方程 / Differentiate the full active system.
        a = k.copy()
        a[ids, ids] += kn * (~state)
        f = np.zeros(len(k))
        f[ids] = kn * (~state) * profile
        dq = cho_solve(cho_factor(a), f)
        dy = max(abs(dq[ids] - profile - curve.slope[i])) * kn
        worst = np.maximum(worst, [err, eq, dy])
    if not np.all(worst < [1e-7, 1e-10, 1e-7]):
        raise ValueError("Check path validation, equilibrium or sensitivity")
    return worst


def benchmark(faces, profile, n, repeats):
    """Same signed compression vectors. Include path construction once per load and repeat."""
    h = np.linspace(0.0, 50.0, n)

    def sample(face, pull, x):
        b0, b1 = face.free * pull, -face.reduced @ profile
        result = np.empty((len(x), len(profile)))
        for j, hj in enumerate(x):
            s, u = bs.complement(b0 + b1 * hj, face.reduced)
            result[j] = u - s
        return result

    def affine(face, pull, x):
        return relief(face, pull, profile).signed(x)

    methods = (sample, affine)
    for method in methods:
        method(faces[0], bf.LOADS[0], h[:: max(1, n // 10)])
    times = np.zeros((repeats, 2))
    error = 0.0
    for j in range(repeats):
        for face, pull, kn in zip(faces, bf.LOADS, bf.KN):
            ans = {}
            for i in (0, 1) if j % 2 == 0 else (1, 0):
                start = perf_counter()
                ans[i] = methods[i](face, pull, h)
                times[j, i] += perf_counter() - start
            np.testing.assert_array_equal(ans[0] < 0, ans[1] < 0)
            error = max(error, np.max(abs(ans[0] - ans[1])) * kn)
    if error > 1e-7:
        raise ValueError("Check signed contact forces")
    print("Depth samples per load, max error N", n, error)
    print("Point solves and path [s]\n", times)


def summary(curve, face, pull, profile, kn):
    widths = np.diff(curve.knots)
    missing = []
    for n in (51, 501, 5001, 50001):
        idx = np.unique(curve.index(np.linspace(0.0, 50.0, n)))
        unseen = np.setdiff1d(np.arange(len(widths)), idx)
        missing.append((len(unseen), sum(widths[unseen])))
    print("Load N, segments, minimum width μm", pull, len(widths), min(widths))
    print("Unseen segment count, total width μm\n", np.array(missing))
    h = curve.knots[1]
    j = np.flatnonzero(curve.opened[1])[0]

    def f(x):
        b = face.free * pull - face.reduced @ (x * profile)
        _, u = bs.complement(b, face.reduced)
        return kn * u[j]

    step = 0.001
    y0, y1, y2 = f(h - step), f(h), f(h + step)
    slopes = kn * np.array([curve.tangent(h, side)[j] for side in ("left", "right")])
    fd = np.array([y1 - y0, y2 - y1, (y2 - y0) / 2]) / step
    print("Depth μm, node, dN/dh left/right, FD left/right/center", h, j + 1, slopes, fd)
    np.testing.assert_allclose(slopes, fd[:2], atol=1e-7, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=botto.ARCHIVE)
    parser.add_argument(
        "--check", type=int, default=0, metavar="N", help="full checks and N timing repeats"
    )
    args = parser.parse_args()
    if args.check < 0:
        parser.error("--check must be non-negative")
    data = botto_fe.read(args.archive)
    joint = bf.Contact(data)
    k, ids, _ = bs.rig(joint)
    profile = bs.crown(joint, data)
    base = bs.Condensed(k, ids, bf.KN[0])
    faces = [base.at(kn) for kn in bf.KN]
    for face, pull, kn in zip(faces, bf.LOADS, bf.KN):
        curve = relief(face, pull, profile)
        summary(curve, face, pull, profile, kn)
        if args.check:
            error = verify(k, ids, pull, kn, profile, curve)
            print("Max error N, residual, slope error N/μm", error)
    if args.check:
        for n in (51, 5001):
            benchmark(faces, profile, n, args.check)


if __name__ == "__main__":
    main()
