"""双燕尾静力接触 / Frictionless seating, finite normal compliance, prescribed total pull."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from research.mistuning import botto, botto_fe, standing
from research.mistuning import botto_friction as bf

DEPTHS = np.array([0.0, 5.0, 10.0, 15.0, 17.0, 18.0, 20.0, 25.0, 30.0, 40.0, 50.0])
ERROR = np.array([0.15, 0.17, 0.21, 0.26, 0.27, 0.31])  # Table 1, relative uncertainty in kn


def rig(joint, j=0):
    """Append one DOF. The two bases translate by ±d/2 along X, all other base DOFs fixed."""
    k, _ = joint.assemble(j, joint.blocks)
    n = len(k)
    arm = np.zeros(len(joint.T))
    full = np.zeros((n + 1, n + 1))
    full[:n, :n] = k
    for sign, slot in zip((-1, 1), (joint.left, joint.right)):
        base = slot["Master"]["Base"]["dofs"].astype(int).reshape(-1, 3) - 1
        arm[slot["NdofsPreviousBodies"] + base[:, 0]] = sign / 2
        rows = slot["dofsGLOB"] - 1
        r = slot["K"] @ arm[rows]
        full[:n, n] += joint.T[rows].T @ r
        full[n, n] += arm[rows] @ r
    full[n, :n] = full[:n, n]
    return full, np.arange(n - 396, n, 3), arm


def direct(k, ids, kn, pull, gap):
    """Reference. Rebuild and refactor the entire active stiffness after each change."""
    active = np.ones(len(ids), bool)
    f = np.zeros(len(k))
    f[-1] = pull
    for _ in range(32):
        a = k.copy()
        a[ids, ids] += kn * active
        f[ids] = kn * active * gap
        q = cho_solve(cho_factor(a), f)
        new = q[ids] >= gap
        if np.array_equal(new, active):
            return q
        active = new
    raise RuntimeError("Full contact set did not converge")


def complement(b, w, limit=32):
    """s ≥ 0, u = b + W s ≥ 0, s·u = 0. Only principal blocks in use must be positive."""
    s = np.zeros_like(b, dtype=float)
    opened = b < 0
    for _ in range(limit):
        s.fill(0)
        if np.any(opened):
            block = w[np.ix_(opened, opened)]
            s[opened] = cho_solve(cho_factor(block), -b[opened])
        u = b + w @ s
        new = u < s
        if np.array_equal(opened, new):
            return s, u
        opened = new
    raise RuntimeError("Condensed contact set did not converge")


@dataclass
class Interface:
    free: np.ndarray
    reduced: np.ndarray
    feedback: float
    q0: np.ndarray
    y: np.ndarray

    def solve(self, pull, gap):
        gap = np.asarray(gap, dtype=float)
        if (
            not np.isfinite(pull)
            or pull <= 0
            or gap.shape != self.free.shape
            or not np.isfinite(gap).all()
        ):
            raise ValueError("Check positive axial load and gap profile in mm")
        trial = pull * self.free - self.reduced @ gap
        slack, u = complement(trial, self.reduced)
        return pull * self.q0 + self.y @ (gap - slack + self.feedback * u)

    def threshold(self, pull, profile, limit=0.0):
        """First depth on the all-closed branch where a compression reaches its bound."""
        margin = pull * self.free - limit
        slope = self.reduced @ profile
        if np.any(margin <= 0):
            return 0.0
        mask = slope > 0
        if not np.any(mask):
            return np.inf
        return min(margin[mask] / slope[mask])


class Condensed:
    """One reference factorization for a range of uniform nodal stiffnesses on a fixed K."""

    def __init__(self, k, ids, kn):
        if not np.isfinite(kn) or kn <= 0:
            raise ValueError("Positive reference stiffness required")
        a = k.copy()
        a[ids, ids] += kn
        rhs = np.zeros((len(k), len(ids) + 1))
        rhs[ids, np.arange(len(ids))] = kn
        rhs[-1, -1] = 1.0
        response = cho_solve(cho_factor(a), rhs)
        self.y = response[:, :-1]
        self.q0 = response[:, -1]
        self.v = self.q0[ids]
        h = self.y[ids]
        self.h = (h + h.T) / 2
        self.ref = kn

    def at(self, kn):
        if not np.isfinite(kn) or kn <= 0:
            raise ValueError("Positive stiffness required")
        eye = np.eye(len(self.v))
        alpha = 1 - kn / self.ref
        if alpha == 0:
            return Interface(self.v, eye - self.h, 0.0, self.q0, self.y)
        # k_n change by a 132×132 solve. K, supports and normal directions must be unchanged.
        chol = cho_factor(eye - alpha * self.h)
        free = cho_solve(chol, self.v)
        w = cho_solve(chol, eye - self.h)
        return Interface(free, (w + w.T) / 2, alpha, self.q0, self.y)


def crown(joint, data):
    """Synthetic transverse relief. Depth is in μm, returned gap per unit depth in mm."""
    blade_x = data["CONNECTIVITY"][:, 0].astype(int) - 1
    y = botto_fe._coordinates(joint.blade, blade_x)[:, 1]
    return (y / 13.0) ** 2 / 1000


def reactions(joint, arm, q):
    """Recover base X reactions from the original slot stiffnesses."""
    z = joint.T @ q[:-1] + arm * q[-1]
    out = []
    for slot in (joint.left, joint.right):
        f = slot["K"] @ z[slot["dofsGLOB"] - 1]
        base = slot["Master"]["Base"]["dofs"].astype(int).reshape(-1, 3) - 1
        out.append(f[base[:, 0]].sum())
    return np.array(out)


def residual(k, ids, kn, pull, gap, q):
    p = kn * np.maximum(q[ids] - gap, 0)
    r = k @ q
    r[ids] += p
    r[-1] -= pull
    return np.linalg.norm(r) / pull


def sweep(k, ids, gaps, method):
    """Full, one factor per load or one for the entire sweep. Include setup and recovery."""
    if method not in ("full", "per-load", "shared"):
        raise ValueError("Unknown factorization policy")
    rows = []
    if method == "shared":
        base = Condensed(k, ids, bf.KN[0])
    for kn, pull in zip(bf.KN, bf.LOADS):
        if method == "full":
            rows.append([direct(k, ids, kn, pull, g) for g in gaps])
        else:
            if method == "per-load":
                base = Condensed(k, ids, kn)
            face = base.at(kn)
            rows.append([face.solve(pull, g) for g in gaps])
    return np.array(rows)


def benchmark(k, ids, profile, repeats):
    gaps = DEPTHS[:, None] * profile
    methods = ("full", "per-load", "shared")
    for method in methods:
        sweep(k, ids, gaps[-1:], method)
    times = np.empty((repeats, 3))
    diff = np.zeros(3)
    for j in range(repeats):
        result = {}
        for i in (0, 1, 2) if j % 2 == 0 else (2, 1, 0):
            start = perf_counter()
            result[i] = sweep(k, ids, gaps, methods[i])
            times[j, i] = perf_counter() - start
        for i in (1, 2):
            delta = result[i] - result[0]
            np.testing.assert_array_equal(result[i][:, :, ids] > gaps, result[0][:, :, ids] > gaps)
            full = np.linalg.norm(delta, axis=-1) / np.linalg.norm(result[0], axis=-1)
            diff = np.maximum(
                diff,
                [
                    abs(delta[:, :, ids] * bf.KN[:, None, None]).max(),
                    abs(delta[:, :, -1]).max(),
                    full.max(),
                ],
            )
    if not np.all(diff < [1e-7, 1e-10, 1e-6]):
        raise ValueError("Direct and condensed seating solutions disagree")
    print("Max difference N (signed spring), base mm, relative coordinates", diff)
    print("Full, per load and shared [s]\n", times)


def verify(data, joint, fixture, profile, base):
    k, ids, arm = fixture
    worst = np.zeros(5)
    # Clipping a bilateral result does not restore equilibrium.
    face = base.at(bf.KN[0])
    trial = bf.KN[0] * (bf.LOADS[0] * face.free - 50 * (face.reduced @ profile))
    print(
        "12 kN, 50 μm, min bilateral N, tensile count, relative residual after clipping",
        trial.min(),
        sum(trial < 0),
        np.linalg.norm(np.minimum(trial, 0)) / bf.LOADS[0],
    )
    print("Smallest eigenvalue of reference W", np.linalg.eigvalsh(face.reduced)[0])
    print("Axial N, first opening μm at −σ, nominal, +σ; min/max force N; open counts")
    for pull, kn, err in zip(bf.LOADS, bf.KN, ERROR):
        ref = base.at(kn)
        bounds = [base.at(kn * (1 + s * err)).threshold(pull, profile) for s in (-1, 0, 1)]
        j = int(np.flatnonzero(data["F_ax"] == pull).item())
        matched = Condensed(rig(joint, j)[0], ids, kn).at(kn)
        change = abs(matched.threshold(pull, profile) - bounds[1])
        counts = []
        for depth in DEPTHS:
            g = profile * depth
            q = ref.solve(pull, g)
            p = kn * np.maximum(q[ids] - g, 0)
            counts.append(np.count_nonzero(p == 0))
            if depth == 0:
                force = [min(p), max(p)]
            eq = residual(k, ids, kn, pull, g, q)
            reaction = max(abs(reactions(joint, arm, q) - np.array([-pull, pull])))
            # Different stiffness matrix. Only compare physical outputs across CMS bases.
            other = matched.solve(pull, g)
            delta = abs(kn * np.maximum(other[ids] - g, 0) - p)
            switched = np.flatnonzero((other[ids] > g) != (p > 0))
            if len(switched):
                print(
                    "K(P) changed points: N, μm, one-based IDs, N before/after",
                    pull,
                    depth,
                    switched + 1,
                    p[switched],
                    kn * np.maximum(other[ids[switched]] - g[switched], 0),
                )
            worst = np.maximum(worst, [eq, reaction, max(delta), change, len(switched)])
        print(pull, np.round(bounds, 4), np.round(force, 3), np.array(counts))
    print("Max residual, reaction N; K(P) differences N, threshold μm and contact count", worst)
    if not np.all(worst[:2] < [1e-10, 1e-5]):
        raise ValueError("Review the static equilibrium")


def dynamic(base, profile, modes, rows):
    """Transfer only positive nodal pressures. Keep bending modes at the actual axial load."""
    trials = []
    limits = []
    for row in rows:
        mode = bf.interpolate(modes[row.mode - 1], row.load)
        face = base.at(mode.kn)
        b, e = mode.forces(row.maximum)
        closed = [abs(b) + e / bf.MU, e / bf.MU, abs(b), 0.0]
        h = [face.threshold(row.load, profile, v / mode.kn) for v in closed]
        if not h[1] < h[2] or h[2] <= 17.0:
            raise ValueError("Threshold order or dynamic separation requires a new mode check")
        limits.append(h)
        y = mode.response(row.amplitude)
        case = [y[0] - y[1]]
        for depth in (0.0, 8.0, 16.0, 17.0):
            # Before the first opening, the bilateral expression is exact.
            pressure = mode.kn * (row.load * face.free - depth * (face.reduced @ profile))

            def local(_, b, e, mu, p=pressure):
                return standing.iwan(p, b, e, mu)

            hi, lo = mode.response(row.amplitude, law=local)
            case.append(hi - lo)
        trials.append(case)
    depths = np.array(limits)
    measured = np.array([r.changes[0] for r in rows])
    second = np.array([r.mode == 2 for r in rows])
    predicted = np.array(trials)
    print("Threshold min and max μm", depths.min(axis=0), depths.max(axis=0))
    print(
        "Static minus dynamic opening μm, extrema",
        np.min(depths[:, 3] - depths[:, 2]),
        np.max(depths[:, 3] - depths[:, 2]),
    )
    print("Uniform, 0, 8, 16, 17 μm, 1B changes and 2B RMS errors")
    print(
        predicted[~second],
        np.sqrt(np.mean((predicted[second] - measured[second, None]) ** 2, axis=0)),
        sep="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=botto.ARCHIVE)
    parser.add_argument(
        "--check", type=int, default=0, metavar="N", help="repeat full comparisons N times"
    )
    parser.add_argument(
        "--decays", action="store_true", help="read and compare the 17 in-range records"
    )
    args = parser.parse_args()
    if args.check < 0:
        parser.error("--check must be non-negative")
    data = botto_fe.read(args.archive)
    joint = bf.Contact(data)
    fixture = rig(joint)
    k, ids, _ = fixture
    base = Condensed(k, ids, bf.KN[0])
    profile = crown(joint, data)
    verify(data, joint, fixture, profile, base)
    if args.check:
        benchmark(k, ids, profile, args.check)
    if args.decays:
        modes = bf.table(data)
        del joint, data
        rows = [
            bf.summarize(r)
            for r in botto.trials(args.archive)
            if bf.LOADS[0] <= r.load <= bf.LOADS[-1]
        ]
        dynamic(base, profile, modes, rows)


if __name__ == "__main__":
    main()
