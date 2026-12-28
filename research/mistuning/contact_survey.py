"""八叶盘分离临界预压 / Closed-side continuation, independent brackets and bidirectional sweeps."""

import argparse
import json
from dataclasses import asdict, dataclass
from math import tau

import numpy as np
from scipy.linalg import block_diag

from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare
from nhp.forces.events import find_crossings
from papers.disk import ALPHA, BETA
from papers.mistuning import DIRECTION, Ring

from .contact import EO4, SCATTER, Structure

SHIFTS = tuple(range(-1, 8))  # −1 means uniform.
FAILURES = (ArithmeticError, np.linalg.LinAlgError)


def pattern(shift):
    """p_j = mean * b_j. Move the same set of joint loads, not the material."""
    if not isinstance(shift, (int, np.integer)) or shift not in SHIFTS:
        raise ValueError("expected -1 for uniform or a shift in 0..7")
    return np.ones(8) if shift == -1 else 1 + 0.10 * np.roll(DIRECTION, shift)


def closed_estimate(flex, b):
    """Independent *estimate* only: closed contacts, neglect axial-to-normal coupling."""
    g = flex.kernel[1, :, 1]
    y = np.linalg.solve(np.eye(8) + 0.22 * g[:, :, 1], g[:, :, 2] @ EO4)
    return np.max(0.22 * abs(y) / b), y


def _minimum(coeff):
    """Return the Fourier basis at a global minimum, including the periodic cut."""
    h = np.arange(len(coeff))
    slope = h[:, None] * np.column_stack((coeff[:, 1], -coeff[:, 0]))
    roots = find_crossings(slope, slip_rate=True)[0] if np.any(slope) else []
    angles = np.r_[0.0, roots][:, None] * h
    basis = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    return basis[np.argmin(np.einsum("ihk,hk->i", basis, coeff))]


def tangent(flex, result, mean, b):
    """Return dg/d(mean), dg/df for each joint's minimum unclipped normal load.

    Differentiate the complete contact equations. For real physical ports the
    damped structural Z is complex symmetric. Use U.T, never U.conj().T.
    """
    q = result.state.q
    nh = q.shape[1]
    g = Ring(flex.kernel).g
    terms = []
    dp = []
    for u, p, v in zip(q, mean * b, b, strict=True):
        law = Friction((0, 1), kx=0.10, ky=0.22, n0=p, mu=0.3, integration="event")
        term = prepare(law, u, 128)
        terms.append(term)
        dp.append(v * term.jacobian[:, 4 * nh + term.parameters.index("n0")])
    k = block_diag(*(s.jacobian[:, : 4 * nh] for s in terms))
    force = np.stack([s.force for s in terms])
    df = np.zeros_like(q)
    for h, block in enumerate(flex.blocks[1:], 1):
        w = tau * h * flex.hz
        r = np.column_stack((-force[:, h, 0] + 1j * force[:, h, 1], EO4 if h == 1 else np.zeros(8)))
        y = block @ r.ravel()
        dz_y = (
            tau * h * ((1j * ALPHA - 2 * w) * (flex.model.m @ y) + 1j * BETA * (flex.model.k @ y))
        )
        # First two measurement ports are work-conjugate to their load columns.
        change = -1e6 * (block.T @ dz_y).reshape(8, 3)[:, :2]
        df[:, h, 0] = change.real
        df[:, h, 1] = -change.imag
    rhs = np.column_stack((-g @ np.concatenate(dp), df.ravel()))
    dq = np.linalg.solve(np.eye(len(g)) + g @ k, rhs).reshape(*q.shape, 2)
    values = np.stack([_minimum(row[:, :, 1]) for row in q])
    derivative = 0.22 * np.einsum("ihk,ihkd->id", values, dq[:, :, :, 1, :])
    derivative[:, 0] += b
    return derivative.T


@dataclass
class Boundary:
    mean: float
    lower: float
    upper: float
    joints: tuple[int, ...]
    slope: float | None
    estimate: float
    relative_fe: float
    pressure_step: float
    reverse_difference: float
    cold_difference: float | None
    cold_status: str
    solves: int


def _branch_gap(a, b):
    """Compare all harmonic coefficients, not just amplitudes."""
    return float(np.max(abs(a.state.q - b.state.q)))


def threshold(flex, b, *, rtol=1e-5, method="tangent", lower_fraction=0.95):
    """Estimate the first local opening from high preload. Never assume a unique solution."""
    if method not in ("tangent", "bisect") or not 1e-8 <= rtol <= 1e-3:
        raise ValueError("expected tangent/bisect and relative bracket half width in [1e-8,1e-3]")
    if not 0 < lower_fraction < 1 - rtol:
        raise ValueError("invalid initial pressure interval")
    b = np.asarray(b)
    if b.shape != (8,) or not np.all(np.isfinite(b) & (b > 0)):
        raise ValueError("expected eight positive preload multipliers")
    estimate, normal = closed_estimate(flex, b)
    ring = Ring(flex.kernel)
    seed = ring.q0.reshape(ring.shape).copy()
    seed[:, :, :, 1] = 0
    seed[:, 1, 0, 1] = normal.real
    seed[:, 1, 1, 1] = -normal.imag
    errors = []
    attempts = 0

    def solve(p, guess):
        nonlocal attempts
        attempts += 1
        value = flex.solve(p * b, seed=guess)
        errors.append(value.relative_residual)
        return value

    hi = 1.06 * estimate
    upper = solve(hi, seed)
    if upper.minimum.min() <= 0:
        raise ArithmeticError("no closed anchor")
    if method == "tangent":
        gp, _ = tangent(flex, upper, hi, b)
        if not np.all(gp > 0):
            raise ArithmeticError("non-monotonic margin at the closed anchor")
        point = float(np.max(hi - upper.minimum / gp))
        if not lower_fraction * estimate < point < hi:
            raise ArithmeticError("prediction outside the initial pressure interval")
        hi, lo = point * (1 + rtol), point * (1 - rtol)
        upper = solve(hi, upper.state.q)
        lower = solve(lo, upper.state.q)
    else:
        lo = lower_fraction * estimate
        lower = solve(lo, upper.state.q)
        if lower.minimum.min() >= 0:
            raise ArithmeticError("coarse lower endpoint did not open")
        while hi - lo > 2 * rtol * estimate:
            point = (hi + lo) / 2
            current = solve(point, upper.state.q)
            if current.minimum.min() > 0:
                hi, upper = point, current
            else:
                lo, lower = point, current
        point = (hi + lo) / 2
    if not (upper.minimum.min() > 0 and lower.minimum.min() < 0 and lower.separation.max() > 0):
        raise ArithmeticError("missed the actual separation event")
    movement = _branch_gap(lower, upper) / max(1.0, np.max(abs(upper.state.q)))
    if movement > 200 * rtol:
        raise ArithmeticError(f"large change across bracket {movement:.3g}, possible jump")
    reverse = solve(hi, lower.state.q)
    gap = _branch_gap(upper, reverse)
    if gap > 1e-6:
        raise ArithmeticError(f"reverse pressure mismatch {gap:.3g} um")
    try:
        cold = solve(lo, None)
        other = _branch_gap(lower, cold)
        status = "same" if other < 1e-6 else "different"
    except FAILURES as exc:
        status = f"failed: {exc}"
        other = None
    gp, gf = tangent(flex, upper, hi, b)
    active = np.flatnonzero(lower.minimum < 0)
    if not np.all(gp[active] > 0):
        raise ArithmeticError("nonpositive active margin slope")
    slope = -gf[active[0]] / gp[active[0]] if len(active) == 1 else None
    return Boundary(
        point,
        lo,
        hi,
        tuple(int(i) + 1 for i in active),
        slope,
        estimate,
        max(errors),
        movement,
        gap,
        other,
        status,
        attempts,
    )


def _summary(value):
    a = value.state.amplitude
    return dict(
        amplitude=float(a.max()),
        blades=(np.flatnonzero(a.max() - a <= 1e-7) + 1).tolist(),
        open_fraction=float(value.separation.max()),
        joints=(np.flatnonzero(value.separation > 0) + 1).tolist(),
        loss=float(value.work.sum()),
        fe=float(value.relative_residual),
        work_error=float(value.work_error),
    )


def _attempt(flex, preload, seed):
    try:
        state = flex.solve(preload, seed=seed)
    except FAILURES as exc:
        return None, dict(failure=str(exc))
    return state, _summary(state)


def _omitted(flex, preload, q):
    """Residual at padded orders in µm. This is not an error bound on the solution."""
    first = q.shape[1]
    if first == len(flex.kernel):
        return None
    padded = np.zeros((8, len(flex.kernel), 2, 2))
    padded[:, :first] = q
    forces = []
    for u, p in zip(padded, preload, strict=True):
        law = Friction((0, 1), kx=0.10, ky=0.22, n0=p, mu=0.3, integration="event")
        force = prepare(law, u, 128).force[first:]
        forces.append(force[:, 0] - 1j * force[:, 1])
    residual = np.einsum("hiajb,jhb->hia", flex.kernel[first:, :, :2, :, :2], forces)
    return float(np.max(abs(residual)))


def harmonic_path(flex, preload, start, orders):
    """Follow one root up and back in H, reporting all failed steps and return errors.

    The first solve also checks the supplied start against this frequency and
    load. Never replace a failed warm solve by a cold solve on an unknown branch.
    """
    orders = tuple(orders)
    if not orders or not all(isinstance(h, (int, np.integer)) for h in orders):
        raise ValueError("expected an increasing sequence of harmonic orders")
    if not (orders[0] == start.state.q.shape[1] - 1 and np.all(np.diff(orders) > 0)):
        raise ValueError("expected increasing orders beginning at the supplied solution")
    flex = flex.truncate(orders[-1])
    previous = start
    ascending = {}
    for h in (*orders, *orders[-2::-1]):
        old = previous.state.q
        seed = np.zeros((8, h + 1, 2, 2))
        shared = min(h + 1, old.shape[1])
        seed[:, :shared] = old[:, :shared]
        new, row = _attempt(flex.truncate(h), preload, seed)
        row.update(order=h, returning=h in ascending)
        if new is None:
            yield row
            return
        q = new.state.q
        row["shared_change"] = float(np.max(abs(q[:, :shared] - old[:, :shared])))
        row["opening_change"] = float(np.max(abs(new.separation - previous.separation)))
        row["tail"] = float(np.max(abs(q[:, -1])))
        if h in ascending:
            row["return_gap"] = _branch_gap(new, ascending[h])
        else:
            row["omitted_residual"] = _omitted(flex, preload, q)
            ascending[h] = new
        yield row
        previous = new


def _fixed_pressure(flexes, preload):
    """Cold start, up sweep, down sweep. No interpolation or continuation over failed points."""
    rows = [{} for _ in flexes]
    forward = []
    last = len(flexes) - 1
    for index, flex in enumerate(flexes):
        row = rows[index]
        cold, row["cold"] = _attempt(flex, preload, None)
        if index == 0 or forward[-1] is None:
            up, row["up"] = cold, dict(row["cold"], restart=index != 0)
        else:
            up, row["up"] = _attempt(flex, preload, forward[-1].state.q)
        if up is not None and cold is not None:
            row["cold_gap"] = _branch_gap(up, cold)
        forward.append(up)
    previous = None
    for index in range(last, -1, -1):
        row = rows[index]
        down, row["down"] = _attempt(
            flexes[index], preload, None if previous is None else previous.state.q
        )
        if previous is None and index != last:
            row["down"]["restart"] = True
        up = forward[index]
        if up is not None and down is not None:
            row["reverse_gap"] = _branch_gap(up, down)
        previous = down
    return rows


def survey(hz, *, mean=0.1, orders=(3, 5), shifts=SHIFTS, baseline=False):
    """Yield one local boundary and a separate fixed-pressure FRF check per point."""
    freq = np.asarray(hz, dtype=float)
    if (
        freq.ndim != 1
        or not len(freq)
        or not np.isfinite(freq).all()
        or freq[0] <= 0
        or not np.all(np.diff(freq) > 0)
        or not 0 < mean < np.inf
    ):
        raise ValueError("expected increasing frequencies and positive mean preload")
    orders = tuple(orders)
    if not orders or any(not isinstance(h, (int, np.integer)) or h < 1 for h in orders):
        raise ValueError("expected positive harmonic orders")
    patterns = [(shift, pattern(shift)) for shift in shifts]
    if not patterns:
        raise ValueError("expected at least one preload pattern")
    model = Structure(SCATTER)
    blocks = [model.condense(f, max(orders)) for f in freq]
    for h in orders:
        flexes = [a.truncate(h) for a in blocks]
        for shift, b in patterns:
            responses = _fixed_pressure(flexes, mean * b)
            for a, row in zip(flexes, responses, strict=True):
                row.update(hz=float(a.hz), mean=mean, order=h, shift=shift)
                for method in ("tangent", "bisect") if baseline else ("tangent",):
                    try:
                        row[method] = asdict(threshold(a, b, method=method))
                    except FAILURES as exc:
                        row[method] = {"failure": str(exc)}
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hz", nargs="+", type=float, default=[2690, 2700, 2710])
    parser.add_argument("--orders", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--shifts", nargs="+", type=int, default=SHIFTS)
    parser.add_argument("--mean", type=float, default=0.1)
    parser.add_argument("--baseline", action="store_true")
    for row in survey(**vars(parser.parse_args())):
        print(json.dumps(row, allow_nan=False), flush=True)
