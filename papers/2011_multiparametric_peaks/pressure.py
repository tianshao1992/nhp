"""叶冠预载沿半径重新分配 / Local min over pressure settings of the EO4 peak."""

import argparse
from dataclasses import replace
from importlib import import_module

import numpy as np
from scipy.optimize import root

from papers.shroud import sectors

peaks = import_module("papers.2006_direct_resonance.distributed")
history = import_module("papers.2006_direct_resonance.continuous")
PAPER = "2011_multiparametric_peaks"


def radial(face, area):
    """Unit peak contrast, zero change in area-weighted load."""
    r = np.linalg.norm(face[:, :2], axis=1)
    if r.shape != area.shape or not np.all(area > 0) or not np.isclose(area.sum(), 1):
        raise ValueError("Expected one normalized area per point")
    v = r - area @ r / area.sum()
    if not np.isfinite(v).all() or np.ptp(r) == 0:
        raise ValueError("Need distinct finite radii")
    return v / np.max(abs(v))


def profile(model, direction, preload, tilt):
    """Pᵢ = P + t dᵢ before multiplying by area. t is in N, not an angle."""
    if any(np.ndim(v) or not np.isrealobj(v) or not np.isfinite(v) for v in (preload, tilt)):
        raise ValueError("Expected a finite scalar preload and tilt")
    if (
        np.shape(direction) != model.surf.area.shape
        or np.iscomplexobj(direction)
        or not abs(model.surf.area @ direction) < 1e-11
    ):
        raise ValueError("Expected a real, area-centered distribution")
    offset = tilt * np.asarray(direction)
    if not np.all(np.isfinite(offset)) or np.any(preload + offset < 0):
        raise ValueError("Invalid local preload")
    return replace(model, law=replace(model.law, preload=preload), preload_offset=offset)


def gradient(point, direction):
    return np.array(
        [point.slopes["hz"], point.slopes["preload"], point.local["preload"] @ direction]
    )


def envelope(hessian):
    """先消元峰频 / Curvature on the peak locus, with frequency re-optimized."""
    h = np.asarray(hessian)
    if h.shape != (3, 3) or not np.isfinite(h).all() or np.iscomplexobj(h):
        raise ValueError("Expected a finite real Hessian for (Hz, N, N)")
    if not np.allclose(h, h.T, rtol=1e-4, atol=1e-6):
        raise ArithmeticError("Inconsistent mixed derivatives")
    h = 0.5 * (h + h.T)
    if not h[0, 0] < 0:
        raise ArithmeticError("Not a frequency maximum")
    curvature = h[1:, 1:] - np.outer(h[1:, 0], h[0, 1:]) / h[0, 0]
    if not np.linalg.eigvalsh(curvature)[0] > 0:
        raise ArithmeticError("Not a strict local minimum on the peak envelope")
    return curvature


def design(model, uniform, direction, *, steps=(0.05, 0.001, 0.002)):
    """Solve A_f=A_P=A_t=0 near the uniform optimum, then test its type.

    The six perturbed equilibria differentiate analytic gradients. The Hessian
    is a numerical diagnostic, not a second-order contact law.
    """
    if model.law.method != "continuous" or uniform.case.orbit.preload_offset is not None:
        raise ValueError("Start from a uniform peak and use continuous histories")
    if np.shape(steps) != (3,) or not np.all(np.isfinite(steps)) or min(steps) <= 0:
        raise ValueError("Expected three positive finite difference steps")
    base = np.array([uniform.hz, uniform.case.law.preload, 0.0])
    scale = np.array([1.0, 0.01, 0.03])
    cache = {}

    def at(x):
        if not np.isfinite(x).all() or np.max(abs(x)) > 30:
            raise ArithmeticError("Left the local search box")
        if tuple(x) not in cache:
            f, p, t = base + scale * x
            current = profile(model, direction, p, t)
            near = min(cache, key=lambda z: np.linalg.norm(x - z)) if cache else None
            seed = uniform if near is None else cache[near]
            cache[tuple(x)] = peaks.evaluate(current, f, seed, by_point=True)
        return cache[tuple(x)]

    def equations(x):
        return scale * gradient(at(x), direction)

    options = dict(eps=1e-6, maxfev=23, diag=np.ones(3), factor=12)
    opt = root(equations, np.zeros(3), options=options, tol=1e-7)
    if not np.max(abs(opt.fun)) < 2e-9:
        raise ArithmeticError(f"Unresolved peak gradients: {opt.fun}")
    top = at(opt.x)
    _, p, t = base + scale * opt.x
    if not np.all(p + t * np.asarray(direction) > 0):
        raise ArithmeticError("A boundary optimum needs a constrained search")
    hessian = np.empty((3, 3))
    for j, dx in enumerate(np.diag(steps / scale)):
        left, right = at(opt.x - dx), at(opt.x + dx)
        if j == 0 and not (
            left.slopes["hz"] > 0 > right.slopes["hz"]
            and top.amplitude > max(left.amplitude, right.amplitude)
        ):
            raise ArithmeticError("Failed the two-sided frequency check")
        hessian[:, j] = (gradient(right, direction) - gradient(left, direction)) / (2 * steps[j])
    return top, t, hessian, envelope(hessian)


def neighbors(model, top, direction, tilt, step=0.01):
    """Four independent peak searches. Keep the design point as their common seed."""
    p = top.case.law.preload
    if not 0 < step < p:
        raise ValueError("Expected a positive step below the mean preload")
    for dp, dt in step * np.array([[-1, 0], [1, 0], [0, -1], [0, 1]]):
        current = profile(model, direction, p + dp, tilt + dt)
        peak = history.stationary(current, top)
        if not peak.amplitude > top.amplitude:
            raise ArithmeticError("Lower neighboring peak found")
        yield dict(tilt_N=tilt + dt, **peak.row())


def main():
    from papers.output import table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=(1, 2, 3, 5), default=1)
    parser.add_argument("--harmonics", type=int, default=7)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--neighbors", action="store_true", help="Re-locate four nearby peaks")
    parser.add_argument("--transfer", action="store_true", help="Use positive-contact transfers")
    args = parser.parse_args()
    s, h = args.split, args.harmonics
    frames, sampled, _, hz = peaks.prepare(s, h, 512, args.solver)
    _, area, face = sectors(s)
    direction = radial(face, area)
    # 局部初值来自均压扫参 / A starting guess from the uniform preload sweep.
    p = 2.26 if s == 1 else 2.285
    sampled = replace(sampled, law=replace(sampled.law, preload=p))
    model = history.continuous(sampled)
    if args.transfer:
        model = replace(model, law=replace(model.law, transfer=True))
    seed = peaks.evaluate(sampled, hz)
    uniform = history.stationary(model, seed, envelope=True)
    top, tilt, hessian, curvature = design(model, uniform, direction)
    name = f"pressure_s{s}_h{h}"
    rows = []
    for t, pt in [(0.0, uniform), (tilt, top)]:
        check = peaks.verify(frames, model, pt, args.solver, preload_direction=direction)
        if not abs(check["full_dA_dpreload"]) < 1e-6 or (
            pt is top and not abs(check["full_dA_dtilt"]) < 1e-6
        ):
            raise ArithmeticError("Full-field pressure gradient did not pass")
        rows.append(dict(tilt_N=t, **pt.row(), **check))
        print(f"P={pt.case.law.preload:.7f} N, t={t:.7f} N, {pt.hz:.7f} Hz, {pt.amplitude:.9f} µm")
    print("Hessian", hessian, "envelope eigenvalues", np.linalg.eigvalsh(curvature))
    table(PAPER, name, rows)
    if args.neighbors:
        table(PAPER, name + "_neighbors", list(neighbors(model, top, direction, tilt)))


if __name__ == "__main__":
    main()
