"""双燕尾接触的驻波近似 / Frozen bending modes and force projection for Botto's rig."""

import argparse
from dataclasses import astuple, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from research.mistuning import botto, botto_fe, standing

# DOI 10.1016/j.ymssp.2023.110379, table 1. Face kN/μm -> node N/mm.
LOADS = np.arange(12_000, 22_001, 2000)
KN = np.array([1.59, 1.68, 1.82, 2.01, 2.15, 2.34]) * 1e6 / 33
KT = np.array([2.15, 2.38, 2.57, 2.76, 2.99, 3.04]) * 1e6 / 33
MU = 0.4  # scenario from Fig. 13b, no measured coefficient
GRID = np.geomspace(0.005, 0.8, 65)


@dataclass
class Mode:
    """Unit Z motion at the antinode. hn is signed, ht is the tangential norm."""

    load: float
    hz: float
    k: float
    kn: float
    kt: float
    hn: np.ndarray
    ht: np.ndarray

    @property
    def preload(self):
        return self.load / (np.sqrt(2) * 33)  # Eq. 17, β=45°, zero assembly shear

    def thresholds(self, mu=MU):
        """Amplitude [μm] for slip with zero offset, unavoidable slip if closed, lift-off."""
        n = self.kn * abs(self.hn)
        t = self.kt * self.ht / mu
        return self.preload * 1000 / np.array([max(n + t), max(t), max(n)])

    def forces(self, amplitude):
        """Antinode μm -> local elastic trial forces in N."""
        a = np.asarray(amplitude, dtype=float)
        if not np.isfinite(a).all() or np.any(a <= 0):
            raise ValueError("Positive antinode amplitude required")
        u = a[..., None] / 1000
        return self.kn * u * self.hn, self.kt * u * self.ht

    def response(self, amplitude, mu=MU, law=standing.iwan, **kwargs):
        """Return frequency change [Hz] and contact contribution to η at each amplitude."""
        b, e = self.forces(amplitude)
        nc, tc, loss = law(self.preload, b, e, mu, **kwargs)
        a = np.asarray(amplitude) / 1000
        dk = ((nc - b) @ self.hn + (tc - e) @ self.ht) / a
        if np.any(self.k + dk <= 0):
            raise ValueError("Nonpositive effective stiffness")
        ratio = dk / self.k
        df = self.hz * ratio / (1 + np.sqrt(1 + ratio))
        eta = (loss @ self.ht) / ((self.k + dk) * a)
        return np.stack([df, eta], axis=-1)


class Contact(botto_fe.Joint):
    """Append 396 local jumps to the tied model. T maps jumps and body coordinates."""

    def __init__(self, data):
        super().__init__(data, release=False)
        pairs = data["CONNECTIVITY"].astype(int) - 1
        jump = np.zeros((len(self.T), 396))
        for j, face in enumerate(np.split(pairs, 4)):
            pts = botto_fe._coordinates(self.blade, face[:, 0])
            tangents = botto_fe.tangents(pts)
            n = np.cross(*tangents.T)
            n *= np.sign(n[0] * pts[0, 0])
            basis = np.column_stack((n, tangents))
            # slot - blade > 0 along n is compression.
            jump[face[:, 3:].ravel(), 99 * j : 99 * (j + 1)] = np.kron(np.eye(33), basis)
        self.T = np.column_stack([self.T, jump])
        self.blocks = self.support()

    def system(self, j, kn, kt):
        k, m = self.assemble(j, self.blocks)
        ids = np.arange(len(k) - 396, len(k))
        k[ids, ids] += np.tile([kn, kt, kt], 132)
        return k, m

    def shapes(self, j, load, kn, kt):
        k, m = self.system(j, kn, kt)
        lam, v = botto_fe.modes(k, m)
        ix = self.bending(v)
        if min(lam) <= 0 or botto_fe.residual(k, m, lam[ix], v[:, ix]) > 1e-9:
            raise ValueError("Review the finite-stiffness bending modes")
        result = []
        for i in ix:
            z = self.midline(v[:, i])[:, 2]
            peak = np.argmax(abs(z[: (len(z) + 1) // 2]))  # consistent sign at the left antinode
            if abs(z[peak]) < 0.999 * max(abs(z)):
                raise ValueError("Check modal symmetry and antinode position")
            u = v[:, i] / z[peak]
            h = u[-396:].reshape(132, 3)
            ht = np.linalg.norm(h[:, 1:], axis=1)
            result.append(
                Mode(load, np.sqrt(lam[i]) / (2 * np.pi), u @ k @ u, kn, kt, h[:, 0].copy(), ht)
            )
        return result


def table(data):
    contact = Contact(data)
    modes = []
    for p, kn, kt in zip(LOADS, KN, KT):
        j = int(np.flatnonzero(data["F_ax"] == p).item())
        modes.append(contact.shapes(j, p, kn, kt))
    return list(zip(*modes))


def interpolate(modes, load):
    """Interpolate only physical outputs after mode matching, never CMS coordinates."""
    p = np.array([m.load for m in modes])
    if len(p) < 2 or np.any(np.diff(p) <= 0) or not p[0] <= load <= p[-1]:
        raise ValueError("Outside identified stiffness range or unordered loads")
    j = max(1, np.searchsorted(p, load))
    a, b = modes[j - 1 : j + 1]
    r = (load - a.load) / (b.load - a.load)
    return Mode(*(x + r * (y - x) for x, y in zip(astuple(a), astuple(b))))


@dataclass
class Decay:
    mode: int
    number: int
    load: float
    maximum: float
    amplitude: np.ndarray
    changes: np.ndarray  # published, 12- and 16-cycle differences in (Hz,η)


def summarize(row):
    """Same eight time centers for the published and raw estimates. Large minus small."""
    start, mismatch = botto.register(row.raw, row.template, row.mode)
    if mismatch > 0.05:
        raise ValueError("Poor velocity registration")
    t, raw = botto.estimate(row.raw, start, len(row.template), row.mode, (12, 16))
    paper = np.column_stack([np.interp(t, row.time, c) for c in row.reference.T])
    x = np.interp(t, row.time, row.amplitude)
    a = np.array([np.median(x[:4]), np.median(x[-4:])])
    if not a[0] > a[1] > 0:
        raise ValueError("Check the decay envelope")
    obs = np.stack([paper, *raw[1:]])
    changes = np.median(obs[:, :4], axis=1) - np.median(obs[:, -4:], axis=1)
    return Decay(row.mode, row.number, row.load, max(row.amplitude), a, changes)


def predict(modes, rows, mu=MU, law=standing.iwan, **kwargs):
    """Pair of amplitudes -> changes over all trial and coefficient combinations."""
    values = []
    for row in rows:
        model = interpolate(modes[row.mode - 1], row.load)
        y = model.response(row.amplitude, np.asarray(mu)[..., None, None], law, **kwargs)
        values.append(y[..., 0, :] - y[..., 1, :])
    return np.stack(values)


def withheld(rows, candidates):
    """Leave one load out, fit only 2B Δf. Never tune to a loss or a 1B observation."""
    loads, second, freq = map(
        np.array, zip(*[(r.load, r.mode == 2, r.changes[0, 0]) for r in rows])
    )
    loss = (candidates[:, :, 0] - freq[:, None]) ** 2
    choice = np.empty(len(rows), dtype=int)
    constant = np.zeros((len(rows), 2))
    for p in np.unique(loads):
        train = second & (loads != p)
        if not train.any():
            raise ValueError("No independent training load")
        choice[loads == p] = np.argmin(loss[train].mean(axis=0))
        constant[loads == p, 0] = freq[train].mean()
    return choice, constant


def compare(modes, rows):
    paper, raw12, raw16 = np.stack([r.changes for r in rows], axis=1)
    base = predict(modes, rows, law=standing.jenkins)
    micro = predict(modes, rows)
    candidates = predict(modes, rows, GRID)
    choice, constant = withheld(rows, candidates)
    fitted = candidates[np.arange(len(rows)), choice]
    limits = np.array([interpolate(modes[r.mode - 1], r.load).thresholds() for r in rows])
    records = np.array([[r.mode, r.number, r.load, r.maximum, *r.amplitude] for r in rows])
    print("Mode, trial, axial N, peak/high/low μm, observed, Iwan, held-out Δf/Δη, μ")
    print(np.column_stack((records, paper, micro, fitted, GRID[choice])).round(8))
    for mode in (1, 2):
        j = records[:, 0] == mode
        print("Mode, records, distinct loads", mode, sum(j), len(set(records[j, 2])))
        print(
            "Peak μm, minimum thresholds, max peak/threshold",
            records[j, 3].max(),
            limits[j].min(axis=0),
            np.max(records[j, 3:4] / limits[j], axis=0),
        )
        for label, x in zip(
            ("reference", "raw12", "raw16", "mean", "slider", "Iwan", "fit"),
            (paper, raw12, raw16, constant, base, micro, fitted),
        ):
            rms = np.sqrt(np.mean((x[j] - paper[j]) ** 2, axis=0))
            print(
                label,
                "median, negative counts, RMS errors",
                np.median(x[j], axis=0),
                (x[j] < 0).sum(axis=0),
                rms,
            )
    return candidates


def benchmark(mode, peak, repeats):
    """A matched batch. Only the smallest motion is from the test. No tangent requested."""
    from nhp.forces.analytic.friction import prepare
    from nhp.forces.friction import Friction
    from nhp.forces.jenkins import Law, project

    p = mode.preload
    amps = np.r_[peak, 1.2 * mode.thresholds()[1:]]
    b, e = (a.ravel() for a in mode.forces(amps))
    q = np.zeros((len(b), 3, 3))
    q[:, 0, 1], q[:, 1, 1] = b, e
    # Inputs already scaled in N. Both stiffnesses are one in these coordinates.
    force = Friction([0, 1], 1.0, 1.0, p, MU, integration="event")
    motion = np.zeros((len(b), 2, 2, 2))
    motion[:, 1, 0] = q[:, [1, 0], 1]
    law = Law(1.0, 1.0, p, MU, samples=512)

    def event():
        answer = np.empty((3, len(b)))
        for i, u in enumerate(motion):
            fc, fs = prepare(force, u, 64, matrix_free=True).force[1]
            answer[:, i] = fc[1], fc[0], -fs[0]
        return answer

    def sampled(points=law):
        f, _, _, _ = project(q, points)
        return np.stack((f[:, 0, 1], f[:, 1, 1], -f[:, 1, 2]))

    def exact():
        return np.stack(standing.jenkins(p, b, e, MU))

    ref = event()
    print("Antinode μm, contact count", amps, len(b))
    for count in (64, 512, 2048):
        y = sampled(Law(1.0, 1.0, p, MU, samples=count))
        print(
            "Panels, max force error [N], relative norm",
            count,
            abs(y - ref).max(),
            np.linalg.norm(y - ref) / np.linalg.norm(ref),
        )
    print("Max difference in closed form [N]", abs(exact() - ref).max())
    methods = (event, sampled, exact)
    times = np.empty((repeats, len(methods)))
    for j in range(repeats):
        for k in (0, 1, 2) if j % 2 == 0 else (2, 1, 0):
            n = 100 if k == 2 else 1
            start = perf_counter()
            for _ in range(n):
                y = methods[k]()
            times[j, k] = (perf_counter() - start) / n
            if k == 1:
                if np.linalg.norm(y - ref) > 5e-6 * np.linalg.norm(ref):
                    raise ValueError("Refine the sampled projection")
            else:
                np.testing.assert_allclose(y, ref, rtol=0, atol=2e-10)
    print("One batch [s], general events, sampled 512 and standing waves\n", times)
    return times


def validate(modes, rows, candidates):
    """Leave an interior FE station out. Refine μ sampling and slider quadrature separately."""
    for branch, amp in zip(modes, ([14.0, 6.0], [2.4, 0.28])):
        errors = []
        for i in range(1, len(branch) - 1):
            a = branch[i]
            b = interpolate(branch[:i] + branch[i + 1 :], a.load)
            err = abs(np.diff(b.response(amp), axis=0) - np.diff(a.response(amp), axis=0))
            errors.append([abs(a.hz - b.hz), *err[0]])
        print("Withheld FE max |f, Δf, Δη|", np.max(errors, axis=0))
    fine = predict(modes, rows, GRID, order=32)
    print("Max 16 vs 32 Iwan nodes", np.max(abs(candidates - fine), axis=(0, 1)))
    np.testing.assert_allclose(candidates, fine, atol=1e-9, rtol=1e-10)
    extra = predict(modes, rows, np.sqrt(GRID[1:] * GRID[:-1]))
    all_cases = np.empty((len(rows), 2 * len(GRID) - 1, 2))
    all_cases[:, ::2] = candidates
    all_cases[:, 1::2] = extra
    idx, _ = withheld(rows, all_cases)
    j = np.array([i for i, r in enumerate(rows) if r.mode == 2])
    errors = all_cases[j, idx[j]] - np.array([rows[i].changes[0] for i in j])
    print("2B holdout RMS, refined grid", np.sqrt(np.mean(errors**2, axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=botto.ARCHIVE)
    parser.add_argument(
        "--check", type=int, default=0, metavar="N", help="validate and time N batches"
    )
    args = parser.parse_args()
    if args.check < 0:
        parser.error("--check must be non-negative")
    modes = table(botto_fe.read(args.archive))
    rows = []
    skipped = 0
    for r in botto.trials(args.archive):
        if LOADS[0] <= r.load <= LOADS[-1]:
            rows.append(summarize(r))
        else:
            skipped += 1
    print("Records outside the stiffness table", skipped)
    candidates = compare(modes, rows)
    if args.check:
        validate(modes, rows, candidates)
        peak = max(r.maximum for r in rows if r.mode == 2)
        benchmark(modes[1][0], peak, args.check)


if __name__ == "__main__":
    main()
