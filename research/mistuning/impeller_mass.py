"""叶冠局部附加惯量 / Axial inertia at the TD-13 shroud probe, fixed static base."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from nhp.fem import ShiftedKrylov
from nhp.fem.snapshots import SnapshotSpace
from papers.disk import factor
from research.mistuning import impeller as td
from research.mistuning import impeller_response as response

LOSS = 0.02


def _outputs(k, m, solve, load, port, hz, tol, compress):
    """One shift-invariant space per load. Compress only after checking anchor equations."""
    z = 1 + 1j * LOSS
    shifts = (2 * np.pi * hz) ** 2 / z

    def apply(r):
        if np.iscomplexobj(k):
            return solve(r)
        u = solve(np.c_[r.real, r.imag])
        return u[:, 0] + 1j * u[:, 1]

    krylov = ShiftedKrylov(k, m, load, 0.0, apply, max_basis=24)
    sampled = []
    output = []
    space = SnapshotSpace(load, min(24, len(hz))) if compress else None
    j = int(np.argmax(hz)) if compress else 0
    while True:
        state = krylov.solve(shifts[j], rtol=tol / 10 if compress else tol)
        if not state.converged:
            raise ArithmeticError(f"Unresolved shifted response at {hz[j]} Hz: {state.residual}")
        sampled.append(j)
        output.append(np.vdot(port, state.x) / z)
        if not compress:
            j += 1
            if j == len(hz):
                return np.array(output), len(sampled)
            continue
        space.append(k @ state.x, m @ state.x)
        c, r = space.fit(shifts)
        j = int(r.argmax())
        if r[j] <= tol:
            return np.asarray(output) @ c, len(sampled)
        if j in sampled or len(sampled) == space.capacity:
            raise ArithmeticError(f"Port sweep exceeded its budget: {r[j]}")


def _wave(part, j, count):
    t = part.trace(j, count)
    k, m = ((t.conj().T @ a @ t).tocsr() for a in (part.k, part.m))
    port = t.getrow(part.tip).toarray().ravel().conj()
    return k, m, port, t.conj().T @ part.force


def transfers(part, count, hz, solver, *, tol=1e-6, compress=True):
    """Same real axial force and sensor, real reciprocal sector, zero-order drive."""
    hz = np.asarray(hz, float)
    if (
        type(count) is not int
        or count < 2
        or hz.ndim != 1
        or not hz.size
        or not np.isfinite(hz).all()
        or hz.min() < 0
        or not 0 < tol < 1
    ):
        raise ValueError("Expected a positive sector count, nonnegative Hz and a valid tolerance")
    for a in (part.k, part.m):
        if np.iscomplexobj(a) or np.linalg.norm((a - a.T).data) > 1e-10 * np.linalg.norm(a.data):
            raise ValueError("Scalar wave pairing requires real reciprocal matrices")
    if np.iscomplexobj(part.t0) or np.iscomplexobj(part.t1):
        raise ValueError("Expected real sector boundary maps")
    h = np.zeros((len(hz), count), complex)
    samples = 0
    for j in range(count // 2 + 1):
        k, m, port, f = _wave(part, j, count)
        with factor(k, solver) as solve:
            if j == 0:
                baseline, n = _outputs(k, m, solve, f, port, hz, tol, compress)
                samples += n
            value, n = _outputs(k, m, solve, port, port, hz, tol, compress)
            samples += n
            # H_{-j}=H_j by transpose reciprocity, NOT complex conjugation.
            h[:, j] = h[:, -j] = value
        print("wave", j, "samples", samples, flush=True)
    return baseline, h, samples


def response_at_ports(hz, baseline, waves, mass):
    """One real kg value per sector. Solve (I − ω² H diag(m)) y = g."""
    hz, baseline, waves, mass = map(np.asarray, (hz, baseline, waves, mass))
    if (
        mass.ndim != 1
        or not mass.size
        or np.iscomplexobj(mass)
        or np.any(mass < 0)
        or hz.ndim != 1
        or not hz.size
        or np.iscomplexobj(hz)
        or np.any(hz < 0)
        or baseline.shape != hz.shape
        or waves.shape != (len(hz), len(mass))
        or not all(np.isfinite(x).all() for x in (hz, baseline, waves, mass))
    ):
        raise ValueError("Check mass, grid and transfer dimensions")
    n = len(mass)
    row = np.arange(n)
    g = np.fft.fft(waves, axis=1)[:, (row[:, None] - row) % n] / n
    d = np.eye(n) - (2 * np.pi * hz[:, None, None]) ** 2 * g * mass
    b = np.broadcast_to(baseline[:, None], (len(hz), n))
    y = np.linalg.solve(d, b[..., None])[..., 0]
    r = (d @ y[..., None])[..., 0] - b
    if not np.all(np.linalg.norm(r, axis=1) <= 1e-9 * np.linalg.norm(b, axis=1)):
        raise ArithmeticError("Unresolved inertia feedback system")
    return y


def verify(part, hz, mass, y, solver, *, tol=1e-6):
    """Direct complex solves for every wave, then assemble each physical annulus."""
    mass, y = np.asarray(mass, float), np.asarray(y, complex)
    layouts, n = mass.shape
    if y.shape != mass.shape:
        raise ValueError("Expected one response and mass per probe")
    w2 = (2 * np.pi * hz) ** 2
    z = 1 + 1j * LOSS
    # Unit loads give an independent port system. Using y as the force here
    # would measure only a fixed-point defect, which can hide output error.
    states = np.empty((part.t0.shape[1], n), complex)
    waves = np.empty((1, n), complex)
    for j in range(n):
        k, m, port, f = _wave(part, j, n)
        with factor(z * k - w2 * m, solver) as solve:
            if j == 0:
                drive = solve(f.astype(complex))
                base = np.array([np.vdot(port, drive)])
            states[:, j] = solve(port.astype(complex))
            waves[0, j] = np.vdot(port, states[:, j])
    errors = []
    force = np.broadcast_to(part.force[:, None], (len(part.force), n))
    scale = np.linalg.norm(part.assemble(force))
    for i in range(layouts):
        ref = response_at_ports([hz], base, waves, mass[i])[0]
        loads = np.fft.ifft(w2 * mass[i] * ref)
        u = part.expand(drive[:, None] + np.fft.fft(states * loads, axis=1))
        readout = u[part.tip]
        # Re-evaluate the inertia from recovered displacements, never from the input y.
        r = z * (part.k @ u) - w2 * (part.m @ u) - force
        r[part.tip] -= w2 * mass[i] * readout
        errors.append(
            (
                np.linalg.norm(part.assemble(r)) / scale,
                np.linalg.norm(y[i] - readout) / np.linalg.norm(readout),
            )
        )
    print(
        "physical checks [Hz, max residual, output difference]",
        hz,
        *np.max(errors, axis=0),
        flush=True,
    )
    if not np.all(np.asarray(errors) <= tol):
        raise ArithmeticError(f"Physical check failed: {errors}")
    return np.asarray(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=["scipy", "pardiso"], default="scipy")
    parser.add_argument(
        "--mass-g", type=float, default=1.0, help="Total added axial inertia in grams"
    )
    parser.add_argument("--points", type=int, default=401)
    parser.add_argument("--every", action="store_true", help="Reconstruct every shifted solution")
    parser.add_argument("--verify", type=float, nargs="+", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 < args.mass_g < np.inf or args.points < 2 or (args.output and args.output.exists()):
        parser.error("Use positive inertia, at least two points and a new output file")
    if not all(2800 <= h <= 3050 for h in args.verify):
        parser.error("Choose verification frequencies in the sweep band 2800 to 3050 Hz")
    mesh = response.adjusted(td.read())
    part = response.model(mesh, mass_order=7)
    part = response.prestressed(mesh, part, args.solver, case="nonlinear", modal=False, steps=10)
    n = td.SECTORS
    mass = np.zeros((9, n))
    mass[1] = 1 / n
    mass[2, 0] = 1
    for j in range(1, 7):
        mass[j + 2, [0, j]] = 0.5
    mass *= args.mass_g * 1e-3
    hz = np.unique(np.r_[np.linspace(2800, 3050, args.points), args.verify])
    start = perf_counter()
    base, waves, count = transfers(part, n, hz, args.solver, compress=not args.every)
    print("transfer [samples,seconds]", count, perf_counter() - start, flush=True)
    start = perf_counter()
    y = np.stack([response_at_ports(hz, base, waves, v) for v in mass])
    print("inertia feedback [s]", perf_counter() - start)
    for i, row in enumerate(y):
        a, j = np.unravel_index(abs(row).argmax(), row.shape)
        print("layout, peak Hz, mm, sector", i, hz[a], 1e3 * abs(row[a, j]), j + 1, flush=True)
    for f in args.verify:
        verify(part, f, mass, y[:, np.searchsorted(hz, f)], args.solver)
    if args.output:
        with args.output.open("xb") as stream:
            np.savez(stream, hz=hz, mass=mass, tips=y, baseline=base, waves=waves)


if __name__ == "__main__":
    main()
