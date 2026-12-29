"""TD-13 假想斜置摩擦支座 / One co-rotating support on a bonded shroud.

The vendor tie stays intact. Static preload is externally balanced at the
reference shape. Only incremental contact force enters the perturbation.
"""

import argparse
from dataclasses import dataclass
from math import tau
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import brentq, minimize_scalar

from nhp import HBConfig
from nhp.analysis import switch_change
from nhp.forces import Friction
from nhp.forces.auto.friction import friction_intervals
from nhp.forces.events import closed_windows, find_crossings
from nhp.harmonic import refine_reaction, solve_receptance
from papers.disk import factor
from research.mistuning import impeller as td
from research.mistuning import impeller_response as response
from research.mistuning.impeller_mass import LOSS

PRESSURE_SCALE = 1e-4  # 2 kPa. The 20 MPa vendor amplitude would give centimetres.
BASE = "TD13-adjusted-mass7-plain-6000rad-28K-10steps-axial-radial-v1"


def directions(mesh):
    """Axial and outward radial rows at the shroud readout, in the local sector frame."""
    node = int(mesh.probes.item())
    radial = mesh.xyz[node] * np.array([1.0, 0.0, 1.0])
    rows = np.zeros((2, len(mesh.xyz), 3))
    rows[0, node, 1] = 1.0
    rows[1, node] = radial / np.linalg.norm(radial)
    return rows.reshape(2, -1)


def wave_fields(part, rows, n, omega, solver, *, driven, paired=True):
    """Unit port loads on every wave. Keep both signs for physical reconstruction."""
    if not 0 <= omega < np.inf or rows.shape != (2, len(part.force)) or n < 2:
        raise ValueError("Expected two projections, finite angular frequency and a sector count")
    waves = np.empty((n, 2, 2), complex)
    unit = np.empty((part.t0.shape[1], n, 2), complex)
    base = np.zeros(len(unit), complex)
    g = np.zeros(2, complex)
    z = 1 + 1j * LOSS if omega else 1.0
    worst = 0.0
    dynamic = z * part.k - omega**2 * part.m

    def system(j):
        t = part.trace(j, n)
        op = (t.conj().T @ (dynamic @ t)).tocsr()
        b = t.conj().T @ rows.T
        if j == 0 and driven:
            b = np.column_stack((b, t.conj().T @ (part.force * PRESSURE_SCALE)))
        return t, op, b

    def retain(j, t, op, b, x):
        error = np.linalg.norm(op @ x - b, axis=0) / np.linalg.norm(b, axis=0)
        if not np.all(error <= 1e-6):
            raise ArithmeticError(f"Unresolved unit loads at wave {j}: {error}")
        unit[:, j] = x[:, :2]
        waves[j] = rows @ (t @ unit[:, j])
        if j == 0 and driven:
            base[:] = x[:, 2]
            g[:] = rows @ (t @ base)
        print("wave", j, "residual", error.max(), flush=True)
        return error.max()

    for j in range(n // 2 + 1 if paired else n):
        t, op, b = system(j)
        with factor(op, solver) as solve:
            worst = max(worst, retain(j, t, op, b, solve(b)))
            if paired and 0 < 2 * j < n:
                # Z_{-j}=Z_j^T, not Z_j^H. Check against the actual negative wave.
                tm, negative, bm = system(n - j)
                worst = max(worst, retain(n - j, tm, negative, bm, solve(bm, trans="T")))
    # For reciprocal damped operators the minus partner is a TRANSPOSE.
    if not np.allclose(waves, waves[(-np.arange(n)) % n].transpose(0, 2, 1), rtol=1e-6, atol=1e-14):
        raise ArithmeticError("Opposite waves violate reciprocity")
    return dict(waves=waves, g=g, unit=unit, base=base, residual=worst)


def block(waves, g, omega, mass, angle):
    """Eliminate axial inertia. Return linear fields due to pressure and reaction [m/N]."""
    n = len(mass)
    if np.shape(waves) != (n, 2, 2) or not np.isfinite(mass).all() or np.any(np.asarray(mass) < 0):
        raise ValueError("Expected one finite nonnegative axial mass per sector")
    ids = np.arange(n)
    data = np.fft.fft(waves, axis=0) / n
    kernel = data[(ids[:, None] - ids) % n].transpose(0, 2, 1, 3).reshape(2 * n, 2 * n)
    if omega == 0:
        if not np.allclose(kernel.imag, 0, atol=1e-14):
            raise ArithmeticError("The static response must be real")
        kernel = kernel.real
    # d = P y. Virtual work returns the contact reaction through P^T.
    c, s = np.cos(angle), np.sin(angle)
    p = np.zeros((2, 2 * n))
    p[:, :2] = [[c, -s], [s, c]]
    d = np.zeros(2 * n)
    d[::2] = omega**2 * np.asarray(mass)
    solved = np.linalg.solve(
        np.eye(2 * n) - kernel * d, np.column_stack((np.tile(g, n), kernel @ p.T))
    )
    return p, solved[:, 0], solved[:, 1:]


def configuration(order, method):
    # Event projection is continuous. The Fourier grid must still resolve H.
    return HBConfig(order, max(256, 2 * (order + 1)), method)


def check_history(law, original, recovered):
    """Small differences in force or motion can still erase a short contact."""
    phase, duration = switch_change(law, original, recovered)
    if not (phase <= 1e-6 and duration <= 1e-3):
        raise ArithmeticError(f"Contact history changed: {phase:g} rad, {duration:g} relative")


@dataclass
class Ports:
    """Local harmonic displacement in µm, force in N. Physical fields use SI units."""

    hz: float
    mass: np.ndarray
    p: np.ndarray
    free: np.ndarray
    flex: np.ndarray

    @classmethod
    def from_fields(cls, data, hz, mass, *, angle=30.0):
        mass = np.asarray(mass, float)
        if not 0 < hz < np.inf or mass.ndim != 1 or not np.isfinite(angle):
            raise ValueError("Check frequency, masses and angle")
        a = []
        for h, (waves, g) in enumerate(data):
            p, f, z = block(waves, g, tau * hz * h, mass, np.deg2rad(angle))
            a.append((f, z))
        if len(a) < 2:
            raise ValueError("At least DC and the first harmonic are required")
        return cls(hz, mass.copy(), p, np.stack([t[0] for t in a]), np.stack([t[1] for t in a]))

    def solve(self, law, order, *, method="analytic", seed=None):
        if not 1 <= order < len(self.free):
            raise ValueError("Requested order is outside the prepared band")
        g = self.free[: order + 1]
        h = self.flex[: order + 1]
        q, r = solve_receptance(
            1e6 * (self.p @ h),
            1e6 * (g @ self.p.T),
            law,
            configuration(order, method),
            initial=seed,
            reuse_state=True,
            polish=True,
            max_err=1e-9,
        )
        return self._recover(q, r)

    def polish(self, law, solution, *, method="analytic"):
        """Correct the force for field recovery without stepping to another distant root."""
        q0, r0, _ = solution
        n = len(q0)
        q, r = refine_reaction(
            1e6 * (self.p @ self.flex[:n]),
            1e6 * (self.free[:n] @ self.p.T),
            law,
            configuration(n - 1, method),
            r0,
            force_tol=1e-8,
            motion_tol=1e-9,
        )
        if np.max(abs(q - q0)) > 1e-7 or np.max(abs(r - r0)) > 1e-6:
            raise ArithmeticError("Local correction moved beyond the nearby solution")
        check_history(law, q0, q)
        return self._recover(q, r)

    def _recover(self, q, r):
        y = self.free[: len(q)] - np.einsum("hij,hj->hi", self.flex[: len(q)], r)
        if not np.max(abs(1e6 * y @ self.p.T - q)) < 1e-8:
            raise ArithmeticError("Contact displacement does not match the recovered field")
        return q, r, y


def diagnostics(law, q, r):
    """Positive normal trial windows. Work uses the signed sine convention q=a−ib."""
    trial = law.ky * np.stack((q[:, 1].real, -q[:, 1].imag), axis=1)
    trial[0, 0] += law.n0
    windows, _ = closed_windows(trial)
    opening = 1 - sum(b - a for a, b in windows) / tau
    work = np.pi * np.sum(np.arange(len(q)) * (q[:, 0].conj() * r[:, 0]).imag)
    if work < -1e-7:
        raise ArithmeticError("Friction supplied net energy")
    return opening, work


def sampled_check(law, q, r, samples):
    """独立时域回放 / Compare a sampled slider and the retained event harmonics.

    The displacement is prescribed. The omitted force fraction does not
    measure the error of the unknown, untruncated displacement.
    """
    if (
        not isinstance(samples, int)
        or samples < 2 * len(q) + 1
        or q.shape != r.shape
        or q.shape[1:] != (2,)
        or not len(q)
        or not np.isfinite([q, r]).all()
        or q[0].imag.any()
        or r[0].imag.any()
    ):
        raise ValueError("Need two-port harmonics and a time grid beyond Nyquist")
    # q = a - i b, real DC, positive Fourier coefficients q/2.
    spec = q.copy()
    spec[0] *= 2
    motion = np.fft.irfft(spec, n=samples, axis=0) * (samples / 2)
    series = law.get_f(torch.tensor(motion.T), None, None).numpy().T
    projected = np.fft.rfft(series, axis=0) * (2 / samples)
    projected[0] /= 2
    if samples % 2 == 0:
        projected[-1] /= np.sqrt(2)  # real Nyquist row has no negative-frequency partner

    def rms(c):
        return np.sqrt(0.5 * (np.vdot(c, c).real + np.vdot(c[0], c[0]).real))

    error = rms(projected[: len(q)] - r)
    omitted = np.linalg.norm(projected[len(q) :]) / np.sqrt(2)
    return error, omitted / max(rms(projected), np.finfo(float).tiny)


def permanent_stick(ports, kx=1.0, ky=5.0, mu=0.3):
    """First admissible preload for the midpoint memory under a single drive.

    Stick admits a constant shear bias b. The bias changes the mean normal
    force through the static cross-compliance. See docs/impeller_joint.md.
    """
    if (
        not (0 < kx < np.inf and 0 < ky < np.inf and 0 < mu < np.inf)
        or np.any(ports.free[0])
        or np.any(ports.free[2:])
    ):
        raise ValueError("Need positive stiffness/friction and only fundamental forcing")
    static, harmonic = 1e6 * (ports.p @ ports.flex[:2])
    free = 1e6 * (ports.p @ ports.free[1])
    q1 = np.linalg.solve(np.eye(2) + harmonic * [kx, ky], free)
    e, n = kx * q1[0], ky * q1[1]
    plus, minus = abs(e - mu * n), abs(e + mu * n)
    bias = (minus - plus) / 2
    q0 = np.linalg.solve(np.eye(2) + static.real * [0.0, ky], -static.real[:, 0] * bias)
    preload = (plus + minus) / (2 * mu) - ky * q0[1]
    return preload, bias, q0, q1


def normal_minimum(law, q):
    """Minimum trial force at stationary phases, including an exact grazing."""
    coeff = law.ky * q[:, 1].copy()
    coeff[0] += law.n0
    order = np.arange(len(q))
    derivative = 1j * order * coeff
    phase, _, _ = find_crossings(np.column_stack((derivative.real, -derivative.imag)))
    return np.min((np.exp(1j * np.outer(phase, order)) @ coeff).real)


def support_limits(ports, order):
    """Locate one opening boundary and two local optima inside the TD-13 test bracket."""
    limit, bias, q0, q1 = permanent_stick(ports)

    def law_at(p):
        return Friction((0, 1), 1.0, 5.0, float(p), 0.3, integration="event")

    def sample(p):
        law = law_at(p)
        q, r, y = ports.solve(law, order)
        op, work = diagnostics(law, q, r)
        return normal_minimum(law, q), op, work, 1e6 * abs(y[1, 0])

    if limit <= 0 or sample(0)[0] >= 0 or sample(limit)[0] <= 0:
        raise ArithmeticError("No opening transition bracketed below permanent stick")
    opening = brentq(lambda p: sample(p)[0], 0.0, limit, xtol=1e-8)
    step = min(1e-3, 0.1 * opening, 0.1 * (limit - opening))
    if step < 1e-7:
        raise ArithmeticError("Separation and permanent stick are not resolved separately")
    # Brent can also converge to a jump. Check the trial force and both starting sides.
    law = law_at(opening)
    ref = ports.solve(law, order)[0]
    gap = normal_minimum(law, ref)
    if abs(gap) > 1e-7:
        raise ArithmeticError("Unresolved trial force at closure")
    for side in (-step, step):
        seed = ports.solve(law_at(opening + side), order)[0]
        check = ports.solve(law, order, seed=seed)[0]
        if np.max(abs(check - ref)) > 1e-7 or abs(normal_minimum(law, check)) > 1e-7:
            raise ArithmeticError("Closure depends on the starting branch")
    result = {
        "closing": opening,
        "stick": limit,
        "shear_bias": bias,
        "trial_force": gap,
        "step": step,
    }
    # Search the two sides separately. A maximum may sit at the nonsmooth boundary.
    for key, index, sign in (("dissipation", 2, -1), ("displacement", 3, 1)):

        def objective(p):
            return sign * sample(p)[index]

        candidates = [0.0, opening, limit]
        for left, right in ((0.0, opening), (opening, limit)):
            trial = minimize_scalar(
                objective, bounds=(left, right), method="bounded", options={"xatol": 1e-6}
            )
            if not trial.success:
                raise ArithmeticError(f"Failed {key} search")
            candidates.append(trial.x)
        p = min(candidates, key=objective)
        if any(
            objective(p) > objective(other) + 1e-8
            for other in (max(0.0, p - step), min(limit, p + step))
        ):
            raise ArithmeticError(f"Unresolved local {key} optimum")
        result[key] = (p, *sample(p))

    # Verify both sides of each event without using the vanishing interval as a root.
    if not sample(opening - step)[1] > 0 or sample(opening + step)[1] > 1e-10:
        raise ArithmeticError("Opening sides did not resolve")
    for direction in (-1, 1):
        p = limit + direction * step
        law = law_at(p)
        q, r, _ = ports.solve(law, order)
        pairs = torch.tensor(np.stack((q.real, -q.imag), axis=1))
        normal = law.ky * pairs[:, :, 1]
        normal[0, 0] += p
        timeline = friction_intervals(pairs[:, :, 0], normal, law.kx, law.mu)
        slip = sum(s.stop - s.start for s in timeline if "slip" in s.mode) / tau
        if (slip > 1e-8) != (direction < 0):
            raise ArithmeticError("Stick transition did not resolve")
        if (
            direction > 0
            and max(
                abs(q[0] - q0).max(),
                abs(q[1] - q1).max(),
                abs(r[0, 0] - bias),
                np.max(abs(q[2:]), initial=0.0),
                np.max(abs(r[2:]), initial=0.0),
            )
            > 1e-7
        ):
            raise ArithmeticError("Closed form and computed stick motion differ")
        result["slip_below" if direction < 0 else "slip_above"] = slip
    return result


def verify(part, rows, ports, law, solution, fields, *, original_motion=None):
    """Recover one full field at a time. Reproject the actual joint motion independently."""
    q, r, y = solution
    n = len(ports.mass)
    e2 = b2 = work_in = loss = 0.0
    imposed = part.force[:, None] * PRESSURE_SCALE
    reference = np.linalg.norm(part.assemble(np.broadcast_to(imposed, (len(part.force), n))))
    if not 0 < reference < np.inf:
        raise ValueError("A nonzero assembled pressure is required for verification")
    recovered = []
    for h, data in zip(range(len(q)), fields, strict=True):
        omega = tau * ports.hz * h
        f = -(ports.p.T @ r[h]).reshape(n, 2)
        f[:, 0] += omega**2 * ports.mass * y[h, ::2]
        coef = np.einsum("ijk,jk->ij", data["unit"], np.fft.ifft(f, axis=0))
        u = part.expand(np.fft.fft(coef, axis=1) + data["base"][:, None])
        probes = (rows @ u).T.ravel()
        recovered.append(1e6 * (ports.p @ probes))
        if not np.max(abs(probes - y[h])) <= 1e-13 + 1e-7 * abs(y[h]).max():
            raise ArithmeticError(f"Port reconstruction mismatch at harmonic {h}")
        load = -(rows.T @ (ports.p.T @ r[h]).reshape(n, 2).T)
        if h == 1:
            load += imposed
            work_in = 1e6 * np.pi * np.sum(u.conj() * imposed).imag
        load += rows[0, :, None] * (omega**2 * ports.mass * probes[::2])
        ku = part.k @ u
        internal = (1 + 1j * LOSS if h else 1.0) * ku - omega**2 * (part.m @ u)
        e2 += np.linalg.norm(part.assemble(internal - load)) ** 2
        b2 += np.linalg.norm(part.assemble(load)) ** 2
        loss += 1e6 * np.pi * h * LOSS * np.vdot(u, ku).real
    d = np.array(recovered)
    if not np.max(abs(d - q)) <= 1e-7:
        raise ArithmeticError("Recovered contact displacement differs from the supplied motion")
    if not np.max(abs(d[0].imag)) <= 1e-12:
        raise ArithmeticError("Recovered static displacement is not real")
    d[0] = d[0].real
    check_history(law, q, d)
    if original_motion is not None:
        original = np.asarray(original_motion, dtype=complex)
        if original.shape != q.shape or not np.isfinite(original).all() or original[0].imag.any():
            raise ValueError("Expected finite original contact motion with real DC")
        if not np.max(abs(d - original)) <= 1e-7:
            raise ArithmeticError("Recovered field left the original contact neighborhood")
        # Accepted differences are not transitive, especially at short slips.
        check_history(law, original, d)
    pairs = np.stack((d.real, -d.imag), axis=1)
    check = law.project_fourier(torch.tensor(pairs)).numpy()
    diff = np.max(abs(check[:, 0] - 1j * check[:, 1] - r))
    _, work = diagnostics(law, d, check[:, 0] - 1j * check[:, 1])
    err = np.sqrt(e2 / b2)
    pressure_error = np.sqrt(e2) / reference
    balance = abs(work_in - loss - work) / max(abs(work_in), 1e-12)
    if not (err <= 1e-6 and pressure_error <= 1e-6 and balance <= 1e-5 and diff <= 1e-5):
        raise ArithmeticError(
            f"Combined and pressure residuals, work, force discrepancy: {err}, {pressure_error}, {balance}, {diff}"
        )
    return err, balance, diff, work_in, loss, work, pressure_error


def save_field(path, hz, h, data, *, solver, paired):
    with (path / f"h{h}.npz").open("xb") as stream:
        np.savez(
            stream,
            **data,
            hz=hz,
            harmonic=h,
            model=BASE,
            archive=td.SHA256,
            loss=LOSS,
            drive=PRESSURE_SCALE,
            solver=solver,
            paired=paired,
        )


def field(path, hz, h, *, full=False):
    with np.load(path / f"h{h}.npz", allow_pickle=False) as f:
        if (
            f.get("harmonic") != h
            or f.get("model") != BASE
            or f["hz"] != hz
            or f["archive"] != td.SHA256
            or f["loss"] != LOSS
            or f["drive"] != PRESSURE_SCALE
        ):
            raise ValueError("Mismatched harmonic, geometry, drive or frequency in cached field")
        return dict(unit=f["unit"], base=f["base"]) if full else (f["waves"], f["g"])


def structure(solver):
    """Build the same prestressed sector for field preparation and independent checks."""
    mesh = response.adjusted(td.read())
    raw = response.model(mesh, mass_order=7)
    part = response.prestressed(mesh, raw, solver, case="nonlinear", modal=False, steps=10)
    return part, directions(mesh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--prepare", action="store_true", help="Write per-harmonic fields in a fresh directory"
    )
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--hz", type=float, default=2963.0)
    parser.add_argument("--order", type=int, default=7)
    parser.add_argument(
        "--preload", type=float, nargs="+", default=[0.0, 0.5, 1.5, 4.0, 10.0, 40.0]
    )
    parser.add_argument("--mass-g", type=float, default=1.0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--samples",
        type=int,
        nargs="+",
        default=[],
        help="Replay the converged motion with a sampled slider",
    )
    parser.add_argument(
        "--limits",
        action="store_true",
        help="Also locate separation and stick thresholds for the analytic contact",
    )
    parser.add_argument(
        "--separate", action="store_true", help="Factor the two wave signs independently"
    )
    parser.add_argument("--method", choices=("analytic", "ad"), default="analytic")
    args = parser.parse_args()
    if args.separate and not args.prepare:
        parser.error("--separate changes the factorization and requires --prepare")
    path, hz, order = args.directory, args.hz, args.order
    if not (
        order >= 1
        and 0 < hz < np.inf
        and 0 <= args.mass_g < np.inf
        and all(0 <= p < np.inf for p in args.preload)
    ):
        parser.error("Invalid frequency, order, mass or preload")
    if any(n < 2 * (order + 1) + 1 for n in args.samples):
        parser.error("Choose a replay grid beyond Nyquist")
    if args.prepare:
        path.mkdir(parents=True, exist_ok=False)
    if args.prepare or args.verify:
        part, rows = structure(args.solver)
    if args.prepare:
        for h in range(order + 1):
            start = perf_counter()
            data = wave_fields(
                part,
                rows,
                td.SECTORS,
                tau * h * hz,
                args.solver,
                driven=h == 1,
                paired=not args.separate,
            )
            save_field(path, hz, h, data, solver=args.solver, paired=not args.separate)
            print("harmonic", h, "seconds", perf_counter() - start, flush=True)
    mass = np.zeros(td.SECTORS)
    mass[0] = args.mass_g * 1e-3
    inputs = (field(path, hz, h) for h in range(order + 1))
    ports = Ports.from_fields(inputs, hz, mass)
    print("No support, axial µm", 1e6 * abs(ports.free[1, 0]))
    if args.limits:
        print(
            "Preloads [N], forces [N], open and slip fractions, work [µJ], axial [µm]",
            support_limits(ports, order),
            flush=True,
        )
    for p in args.preload:
        law = Friction((0, 1), 1.0, 5.0, p, 0.3, integration="event")
        start = perf_counter()
        q, r, y = ports.solve(law, order, method=args.method)
        elapsed = perf_counter() - start
        print(
            "H, preload, axial µm, open, µJ, seconds",
            order,
            p,
            1e6 * abs(y[1, 0]),
            *diagnostics(law, q, r),
            elapsed,
            flush=True,
        )
        for samples in args.samples:
            print(
                "Samples, RMS force difference [N], omitted fraction",
                samples,
                *sampled_check(law, q, r, samples),
            )
        if args.verify:
            fields = (field(path, hz, h, full=True) for h in range(order + 1))
            print(
                "FE, energy, Δforce, input, structural, friction, pressure residual",
                *verify(part, rows, ports, law, (q, r, y), fields),
                flush=True,
            )


if __name__ == "__main__":
    main()
