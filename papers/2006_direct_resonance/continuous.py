"""双切向连续滑移 / Re-equilibrate a sampled EO4 maximum or a minimum of its envelope."""

import argparse
from dataclasses import replace

import numpy as np
from scipy.optimize import root

from nhp.harmonic.distributed import PhaseGrid

from .distributed import PAPER, evaluate, minimum, peak, prepare, verify


def continuous(model, *, panels=64, rtol=1e-11):
    """ODE panels and tolerance are independent of the sampled starting orbit."""
    law = replace(model.law, method="continuous", samples=panels, rtol=rtol)
    return replace(model, law=law, grid=PhaseGrid())


def stationary(model, seed, *, envelope=False, side=0.1):
    """Δf in Hz, ΔP in 0.01 N. Re-solve the HB equations at every distinct point."""
    if not 0 < side < 1 or model.law.method != "continuous":
        raise ValueError("Need a continuous model and a shoulder distance in (0, 1) Hz")
    cache = {}

    def at(x):
        if not np.isfinite(x).all() or max(abs(x)) > 4:
            raise ArithmeticError("Stationary point left the local search box")
        if tuple(x) not in cache:
            nearest = min(cache, key=lambda t: np.linalg.norm(x - t)) if cache else None
            previous = seed if nearest is None else cache[nearest]
            law = model.law
            if envelope:
                law = replace(law, preload=law.preload + 0.01 * x[1])
            cache[tuple(x)] = evaluate(replace(model, law=law), seed.hz + x[0], previous)
        return cache[tuple(x)]

    def gradient(x):
        point = at(x)
        values = [point.slopes["hz"]]
        if envelope:
            values.append(0.01 * point.slopes["preload"])
        return np.array(values)

    # MINPACK differences the scaled gradient, not the FE equilibrium equations.
    x0 = np.zeros(2 if envelope else 1)
    opt = root(gradient, x0, tol=1e-7, options=dict(eps=1e-6, factor=2, maxfev=20))
    if not np.max(abs(opt.fun)) < 2e-9:
        raise ArithmeticError(f"Unresolved stationarity: {opt.message}, {opt.fun}")
    best = at(opt.x)
    for sign in (-1, 1):
        x = opt.x.copy()
        x[0] += sign * side
        neighbor = at(x)
        if not (neighbor.amplitude < best.amplitude and sign * neighbor.slopes["hz"] < 0):
            raise ArithmeticError("Not a resolved frequency maximum")
    return best


def trough(model, seed, *, step=0.01):
    """Minimize peak amplitude locally. Re-locate both pressure neighbors in frequency."""
    if not 0 < step < min(0.04, seed.case.law.preload):
        raise ValueError("Require a positive local pressure step below the seed preload")
    current = replace(model, law=replace(model.law, preload=seed.case.law.preload))
    center = stationary(current, seed, envelope=True)
    points = [center]
    for sign in (-1, 1):
        law = replace(center.case.law, preload=center.case.law.preload + sign * step)
        neighbor = stationary(replace(model, law=law), center)
        if not (neighbor.amplitude > center.amplitude and sign * neighbor.slopes["preload"] > 0):
            raise ArithmeticError("Unresolved minimum of the peak envelope")
        points.append(neighbor)
    return points[1], center, points[2]


def main():
    from papers.output import table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=(1, 2, 3, 5), default=1)
    parser.add_argument("--harmonics", type=int, default=3)
    parser.add_argument("--samples", type=int, default=512, help="Starting sampled solution")
    parser.add_argument("--panels", type=int, default=64)
    parser.add_argument("--rtol", type=float, default=1e-11)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--minimum", action="store_true", help="Also correct the lowest local peak")
    parser.add_argument("--kn-check", action="store_true", help="Vary kn and locate each peak anew")
    args = parser.parse_args()
    s, h, n = args.split, args.harmonics, args.samples
    frames, sampled, guess, valley = prepare(s, h, n, args.solver)
    model = continuous(sampled, panels=args.panels, rtol=args.rtol)
    name = f"continuous_s{s}_h{h}_n{n}_p{args.panels}_tol{args.rtol:g}"

    def check(kind, seed, point):
        data = verify(frames, model, point, args.solver)
        if kind == "trough" and not abs(data["full_dA_dpreload"]) < 1e-6:
            raise ArithmeticError("Unresolved full-order envelope slope")
        table(PAPER, name + "_" + kind, [dict(**point.row(), **data)])
        table(PAPER, name + "_" + kind + "_seed", [seed.row()])
        print(
            f"{kind} at {point.case.law.preload:.8f} N: {point.hz:.8f} Hz, "
            f"{point.amplitude:.9f} µm, dA/dkn {data['full_dA_dkn']:.8g} µm²/N"
        )

    seed = peak(sampled, guess)
    point = stationary(model, seed)
    check("peak", seed, point)
    if args.kn_check:
        rows = []
        for step in (0.001, 0.0005):
            heights = []
            for change in (-step, step):
                law = replace(model.law, kn=model.law.kn + change)
                perturbed = replace(model, law=law)
                top = stationary(perturbed, point)
                check_top = verify(frames, perturbed, top, args.solver)
                heights.append(check_top["full_axial_um"])
            derivative = (heights[1] - heights[0]) / (2 * step)
            rows.append(
                dict(
                    step=step,
                    lower_um=heights[0],
                    upper_um=heights[1],
                    difference=derivative,
                    tangent=point.slopes["kn"],
                )
            )
            print(f"kn ± {step:g} N/µm: dA/dkn {derivative:.8g} µm²/N")
        table(PAPER, name + "_kn_check", rows)
    if args.minimum:
        seed = minimum(sampled, valley)[1]
        path = trough(model, seed)
        check("trough", seed, path[1])
        table(PAPER, name + "_neighbors", [p.row() for p in path])


if __name__ == "__main__":
    main()
