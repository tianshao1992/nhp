"""B05, lower grazing only. Invert the interval, then check the original event model.

One oscillator, M=1, C=0.4, K=40, gap 10, stop 1e8 and 100 sin(omega t).
The local state is independent of failed continuation trials. Do not splice
it into a sweep or generalize it to multi-contact or multiple-window cases.
"""

import argparse
import csv
from dataclasses import dataclass
from math import atan2, cos, pi
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import roots_legendre

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Gap
from nhp.forces.auto.gap import contact_intervals
from research.stiff_contact.grazing_time import GRAZE, LIMIT, STOP, orbit


@dataclass(frozen=True, eq=False)
class Section:
    """Motion and reaction in [a0, 0, a1, b1, ...] at the requested frequency."""

    omega: float
    half_width: float
    center: float
    q: np.ndarray
    force: np.ndarray

    def check(self, problem):
        """Replay a separate event integral. Check the window as well as equilibrium."""
        x = torch.tensor(self.q, dtype=torch.float64).reshape(1, -1)
        r, _ = problem.equilibrium(x, problem.scalar(self.omega), False)
        f = problem.aft.get_vector().detach().numpy().ravel()
        intervals = contact_intervals(x.reshape(-1, 2), gap=10.0).numpy()
        if self.half_width > 0:
            edges = self.center + np.array([-self.half_width, self.half_width])
            if intervals.shape != (1, 2) or not np.max(abs(intervals[0] - edges)) < 1e-8:
                raise ArithmeticError("Contact span disagrees with the event model")
        elif np.sum(np.diff(intervals, axis=1)) > 1e-7:
            raise ArithmeticError("Contact below the lower grazing frequency")
        error = r.abs().max().item()
        projection = np.max(abs(f - self.force))
        if not (error < 1e-8 and projection < 1e-8):
            raise ArithmeticError("Reaction or equation failed the independent check")
        return error, float(projection)


def problem(order, derivatives="ad"):
    return HarmonicBalance(
        Model(M=1, C=0.4, K=40),
        HarmonicLoad((0,), sine=100),
        Gap((0,), g=10, k=STOP, integration="event"),
        HBConfig(harmonics=order, samples=1024, derivatives=derivatives),
    )


def _active(n, phi, nodes, weights):
    """Map y=(a1..aH,b2..bH) to motion minus gap, and its projected reaction."""
    h = len(n)
    # Eliminate a0 and b1 at +/-phi. The sinc ratio has a finite limit at zero.
    basis = np.zeros((2 * h + 1, 2 * h - 1))
    basis[0, :h] = -np.cos(n * phi)
    basis[1 : h + 1, :h] = np.eye(h)
    basis[h + 1, h:] = -n[1:] * np.sinc(phi * n[1:] / pi) / np.sinc(phi / pi)
    basis[h + 2 :, h:] = np.eye(h - 1)
    # Never form x - 10 by subtracting two nearly equal floating-point numbers here.
    even = (
        2 * np.sin(0.5 * phi * np.outer(1 + nodes, n)) * np.sin(0.5 * phi * np.outer(1 - nodes, n))
    )
    angles = phi * np.outer(nodes, n)
    sines = np.sin(angles)
    odd = sines[:, 1:] + sines[:, :1] * basis[h + 1, h:]
    projection = np.column_stack((np.full(len(nodes), 0.5), np.cos(angles), sines))
    force = (STOP * phi / pi) * (projection.T * weights) @ np.hstack((even, odd))
    return basis, force


def _single_window(state, h, phi):
    """Bound curvature on +/-pi/3 and displacement outside the sector."""
    first = np.hypot(state[1], state[h + 1])
    phase = abs(atan2(state[h + 1], state[1]))
    tail = np.hypot(state[2 : h + 1], state[h + 2 :])
    curvature = first * cos(pi / 3 + phase) - np.arange(2, h + 1) ** 2 @ tail
    gap = 10 - state[0] - first * cos(pi / 3 - phase) - sum(tail)
    if not (0 < phi < pi / 3 and phase < pi / 6 and curvature > 0 and gap > 0):
        raise ArithmeticError("The assumed single contact window is not certified")


def section(order, omega, *, quadrature=48):
    """Solve a local section with one short interval, or the exact free branch below it."""
    if not (
        type(order) is int
        and 1 <= order <= 64
        and type(quadrature) is int
        and 16 <= quadrature <= 256
        and 0.5 <= omega <= GRAZE + LIMIT
    ):
        raise ValueError("Require H1..64, 16..256 nodes and a frequency in the lower window")
    if omega <= GRAZE:
        z = -100j / (40 - omega**2 + 0.4j * omega)
        q = np.zeros(2 * order + 2)
        q[2:4] = z.real, -z.imag
        return Section(omega, 0.0, atan2(q[3], q[2]), q, np.zeros_like(q))
    if omega - GRAZE < 1.0e-10:
        raise ValueError("Positive contact too close to grazing for this frequency inversion")
    h = order
    n = np.arange(1, h + 1)
    nodes, weights = roots_legendre(quadrature)
    d = np.diag(40.0 - np.r_[0.0, n, n] ** 2 * omega**2)
    d[1 : h + 1, h + 1 :] = np.diag(0.4 * omega * n)
    d[h + 1 :, 1 : h + 1] = np.diag(-0.4 * omega * n)
    mask = np.ones(2 * h + 1, dtype=bool)
    mask[[1, h + 1]] = False
    rhs = np.zeros(2 * h + 1)
    rhs[0] = -400.0

    def evaluate(phi):
        basis, force = _active(n, phi, nodes, weights)
        a = d @ basis + force
        y = np.linalg.solve(a[mask], rhs[mask])
        fc, fs = a[~mask] @ y
        return np.hypot(fc, fs) - 100.0, atan2(fc, fs), basis @ y, force @ y

    phi = brentq(lambda t: evaluate(t)[0], 0.0, 5.0e-4, xtol=1.0e-16)
    err, beta, state, force = evaluate(phi)
    if not (0 < phi <= 5.0e-4 and abs(err) < 1.0e-9 and phi < beta < 2 * pi - phi):
        raise ArithmeticError("No resolved section on the prescribed side")
    state[0] += 10.0
    _single_window(state, h, phi)

    def rotate(v):
        z = (v[: h + 1] + 1j * np.r_[0.0, v[h + 1 :]]) * np.exp(1j * np.arange(h + 1) * beta)
        return np.column_stack((z.real, z.imag)).ravel()

    return Section(omega, phi, beta, rotate(state), rotate(force))


def compare(omega, orders=(15, 21, 31)):
    """Pair by frequency. Phi and beta are outputs of each model."""

    physical = orbit(omega) if omega > GRAZE else None
    for h in orders:
        point = section(h, omega)
        refined = section(h, omega, quadrature=96)
        residual, error = point.check(problem(h))
        other, analytic = point.check(problem(h, "analytic"))
        dq = np.max(abs(refined.q - point.q))
        if not (dq < 1.0e-10 and np.max(abs(refined.force - point.force)) < 1.0e-9):
            raise ArithmeticError("Angular quadrature not resolved")
        yield dict(
            order=h,
            omega=omega,
            phi=point.half_width,
            mean_force=point.force[0],
            event_residual=max(residual, other),
            projection_error=max(error, analytic),
            quadrature_dq=dq,
            orbit_phi=physical.half_width if physical else 0.0,
            orbit_mean=physical.mean_force if physical else 0.0,
            orbit_closure=physical.closure if physical else None,
            orbit_radius=physical.radius if physical else None,
            relative_mean_error=abs(point.force[0] / physical.mean_force - 1.0)
            if physical
            else None,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Write a new CSV for B05")
    args = parser.parse_args()
    writer = None
    with args.csv.open("x", encoding="utf8", newline="") as stream:
        for omega in (
            GRAZE + 1.0e-4,
            GRAZE + 1.0e-5,
            GRAZE + 1.0e-6,
            GRAZE + 1.0e-7,
            GRAZE + 1.0e-8,
            GRAZE + 1.0e-9,
            GRAZE,
            5.49,
            4.0,
            2.0,
            0.5,
        ):
            for row in compare(omega):
                if writer is None:
                    writer = csv.DictWriter(stream, list(row))
                    writer.writeheader()
                writer.writerow(row)
                print(row, flush=True)


if __name__ == "__main__":
    main()
