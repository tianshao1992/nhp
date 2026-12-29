"""整环峰值复核 / Differentiate physical equilibrium at fixed prestress and fixed forcing."""

import numpy as np
from scipy.optimize import brentq

from research.mistuning import adaptive_sweep, arrangement, full
from research.mistuning.rotating import EO, LOSS


def tangent(part, basis, free, inverse, feedback, hz, *, tol, extended=False, seeds=None):
    """Solve Z x = f and Z x' = 8π² f_Hz M x. No blade change outside feedback."""
    zero = np.zeros(len(free))

    x0, dx0 = seeds(hz) if seeds is not None else (None, None)

    def solve(rhs=None):
        state = full.balance(
            part,
            basis,
            free,
            inverse,
            zero,
            EO,
            hz,
            LOSS,
            feedback=feedback,
            modes=free.shape[-1],
            limit=24,
            tol=tol,
            keep_state=rhs is None,
            initial=x0 if rhs is None else dx0,
            rhs=rhs,
            extended=extended,
        )
        if not state.converged:
            raise ArithmeticError(f"Physical tangent at {hz} Hz unresolved: {state.residuals}")
        return state

    x = solve()
    if hz == 0:
        return x.tips, np.zeros_like(x.tips), x.residuals[-1]
    mx = part.assemble(part.m @ part.expand(x.state))
    dx = solve(8 * np.pi**2 * hz * mx)
    return x.tips, dx.tips, max(x.residuals[-1], dx.residuals[-1])


def refine(hz, tips, evaluate, *, relative=0.995, all_peaks=False):
    """Re-solve the two largest visible peaks and others within the relative margin.

    Differentiate each blade separately. Inspect each end cell for an
    inward-rising competitor even if another blade dominates the endpoint.
    all_peaks disables amplitude screening, not the finite grid limitation.
    """
    hz = np.asarray(hz, float)
    a = np.abs(tips)
    if (
        hz.ndim != 1
        or len(hz) < 3
        or not np.all(np.diff(hz) > 0)
        or not np.isfinite(hz).all()
        or not 0 < relative <= 1
        or a.ndim != 2
        or len(a) != len(hz)
        or not a.size
        or not np.isfinite(a).all()
        or not a.max() > 0
    ):
        raise ValueError("Need an ascending grid and finite nonzero multi-blade response")
    interior = np.argwhere((a[1:-1] >= a[:-2]) & (a[1:-1] > a[2:]))
    candidates = [(a[i + 1, j], i + 1, j) for i, j in interior]
    samples = {}

    def sample(f):
        if f not in samples:
            y, dy, error = evaluate(f)
            if not (
                np.shape(y) == np.shape(dy) == (a.shape[1],)
                and np.isfinite(y).all()
                and np.isfinite(dy).all()
                and 0 <= error < np.inf
            ):
                raise ArithmeticError("Invalid physical evaluation")
            samples[f] = abs(y), (y.conj() * dy).real, error
        return samples[f]

    visible = sorted(candidates, reverse=True)
    chosen = [
        (i, j)
        for k, (amp, i, j) in enumerate(visible)
        if all_peaks or k < 2 or amp >= relative * a.max()
    ]
    tasks = [(j, hz[i - 1], hz[i + 1]) for i, j in chosen]
    # At an edge, different blades can have opposite slopes. The leader
    # there cannot stand in for the others. Never screen on edge amplitude.
    for i, direction in ((0, 1), (len(hz) - 1, -1)):
        k = i + direction
        # A left tie belongs to the interior candidate, a right tie to the edge.
        leaders = np.flatnonzero(a[i] > a[k] if i == 0 else a[i] >= a[k])
        if not len(leaders):
            continue
        values, derivative, _ = sample(hz[i])
        rising = direction * derivative[leaders] > 0
        if np.any(~rising):
            edge = leaders[~rising]
            j = edge[values[edge].argmax()]
            if values[j] and (all_peaks or values[j] >= relative * a.max() or not chosen):
                tasks.append((j, hz[i], hz[i]))
        for j in leaders[rising]:
            if direction * sample(hz[k])[1][j] >= 0:
                raise ArithmeticError("Lost maximum bracket in a boundary cell")
            tasks.append((j, min(hz[i], hz[k]), max(hz[i], hz[k])))

    peaks = []
    for j, lo, hi in tasks:
        edge = bool(lo == hi)
        if edge:
            f = lo
        else:
            if not sample(lo)[1][j] > 0 > sample(hi)[1][j]:
                raise ArithmeticError(f"Lost maximum bracket, blade {j + 1}, {lo} to {hi} Hz")
            # A 1e-10 Hz bracket can be smaller than the noise of a physical solve.
            # Tighten only if the normalized stationarity check still requires it.
            for xtol in (1e-7, 1e-10):
                f = brentq(lambda x: sample(x)[1][j], lo, hi, xtol=xtol)
                amp, slope, _ = sample(f)
                if abs(slope[j]) <= 1e-6 * amp[j] ** 2:
                    break
            step = min(0.02 * (hi - lo), 0.5 * (f - lo), 0.5 * (hi - f))
            # A single wide test can straddle both maxima of an unresolved doublet.
            for offset in (step, step / 16):
                if not sample(f - offset)[1][j] > 0 > sample(f + offset)[1][j]:
                    raise ArithmeticError("Stationary point is not a resolved local maximum")
        y, slope, _ = sample(f)
        if y[j] == 0:
            raise ArithmeticError("Zero amplitude at a candidate peak")
        if not edge and abs(slope[j]) > 1e-6 * y[j] ** 2:
            raise ArithmeticError("Stationarity not resolved at the requested tolerance")
        peaks.append(
            dict(
                blade=int(j + 1),
                hz=float(f),
                peak_um=float(1e6 * y[j]),
                edge=edge,
                relative_slope=float(slope[j] / y[j] ** 2),
            )
        )
    peaks.sort(key=lambda p: p["peak_um"], reverse=True)
    # A neighbouring blade can overtake at an evaluated frequency.
    if not peaks:
        raise ArithmeticError("No nonzero physical peak candidate")
    ceiling = peaks[0]["peak_um"] * (1 + 1e-7)
    if 1e6 * a.max() > ceiling:
        # A grid estimate can be wrong. Check it physically before rejecting the peak.
        sample(hz[np.unravel_index(a.argmax(), a.shape)[0]])
    if max(y.max() for y, _, _ in samples.values()) * 1e6 > ceiling:
        raise ArithmeticError("A competing blade exceeds the refined candidates")
    return dict(
        peaks=peaks,
        solves=len(samples),
        max_residual=max(v[2] for v in samples.values()),
        interior_candidates=len(visible),
        interior_refined=len(chosen),
        interior_skipped=len(visible) - len(chosen),
        all_peaks=all_peaks,
    )


def sweep(
    part,
    basis,
    free,
    solve,
    feedback,
    *,
    points=501,
    tol=1e-6,
    check_all=False,
    extended=False,
    all_peaks=False,
    recycle=False,
):
    """Select frequencies from all 22 blade responses, then solve independent tangent systems."""

    def inverse(rhs):
        return solve(rhs.real) + 1j * solve(rhs.imag)

    hz = np.linspace(*arrangement.BAND, points)
    grid = adaptive_sweep.interpolate(
        part,
        np.zeros(len(free)),
        basis,
        free,
        inverse,
        hz,
        eo=EO,
        feedback=feedback,
        limit=48,
        warm=True,
        modes=free.shape[-1],
        check_all=check_all,
        keep_seeds=recycle,
    )

    def evaluate(f):
        return tangent(
            part,
            basis,
            free,
            inverse,
            feedback,
            f,
            tol=tol,
            extended=extended,
            seeds=grid.get("seeds"),
        )

    result = refine(hz, grid["tips"], evaluate, all_peaks=all_peaks)
    return dict(
        points=points,
        tangent_tol=tol,
        recycle=recycle,
        extended=extended,
        anchors=len(grid["anchors"]),
        grid_estimate=float(grid["estimate"].max()),
        grid_checks=int(np.isfinite(grid["residual"]).sum()),
        grid_residual=float(np.nanmax(grid["residual"])),
        **result,
    )
