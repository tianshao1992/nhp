"""Wang et al. (2022), §4.1 — 四质量立方弹簧与孤立环 / A detached resonance curve."""

from argparse import ArgumentParser
from math import tau
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nhp import CubicSearch, FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.continuation import correct_fold
from nhp.forces import CoupledCubic
from nhp.tools import Display
from nhp.tools.Experiment import parse_demo
from nhp.tools.Results import write_csv


def build(harmonics=1, derivatives="analytic"):
    """Table 1, Eqs. (18)–(24). SI units, r = x₄ − x₃, base acceleration 1 m/s²."""
    masses = np.array([50.0, 200.0, 100.0, 10.0])
    k1, k2, k3 = 6e7, 8e7, 1e7
    K = np.array(
        [
            [k1 + k2, -k2, 0, 0],
            [-k2, k2 + k3, -k3, 0],
            [0, -k3, k3, 0],
            [0, 0, 0, 0],
        ]
    )
    b = np.array([0, 0, -1, 1])
    # 连接阻尼只计一次 / Include the linear dashpot in C.
    model = Model(M=np.diag(masses), C=2e-4 * K + 500 * np.outer(b, b), K=K)
    fl = HarmonicLoad((0, 1, 2, 3), sine=-masses)
    fn = CoupledCubic((2, 3), k=1.5e15)
    return HarmonicBalance(
        model, fl, fn, HBConfig(harmonics, max(128, 4 * harmonics + 1), derivatives)
    )


def trace(problem, *, step=0.03):
    """从主支遗漏的根出发 / Choose sections from the H=1 discriminant, not the paper."""
    search = CubicSearch(problem)
    lo, hi = 10 * tau, 100 * tau
    folds = search.folds(np.linspace(lo, hi, 181))
    options = dict(
        arc_len=step,
        weight=5000,
        weight_w=1 / (10 * tau),
        endpoints=True,
        newton_options=dict(max_err=1e-11),
    )
    main = FrequencySweep(hi, lo, **options).solve(problem, initial=search.seeds(hi)[0])
    if main.failure:
        raise RuntimeError(main.failure)
    curves = [main]
    for left, right in zip(folds, folds[1:]):
        w = (left + right) / 2
        if len(search.seeds(w)) == 1:
            continue
        missing = search.uncovered(w, curves)
        while missing:
            # 以相同方向回到同一解才闭合。The other crossing is a different solution.
            loop = FrequencySweep(w, hi, **(options | dict(weight=1e5))).solve_loop(
                problem, initial=missing[0]
            )
            if loop.failure:
                raise RuntimeError(loop.failure)
            curves.append(loop)
            remaining = search.uncovered(w, curves)
            if len(remaining) >= len(missing):
                raise RuntimeError("a traced loop did not cover its seed")
            missing = remaining
    return curves


def turning_points(problem, curve):
    """网格折返仅作初值 / Optionally pad to refine folds at a higher HB order."""
    dw = np.diff(curve.values)
    indices = np.flatnonzero(dw[:-1] * dw[1:] < 0) + 1
    frequencies = []
    for i in indices:
        q = curve.coefficients[i, 0]
        seed = np.pad(q, (0, problem.size - len(q)))
        w, _ = correct_fold(problem, curve.values[i], seed)
        frequencies.append(w / tau)
    return sorted(frequencies)


def relative(q):
    """复系数 rₕ = aₕ − i bₕ / One row per response, in metres."""
    pairs = np.asarray(q).reshape(len(q), -1, 2, 4) @ np.array([0, 0, -1, 1])
    return pairs[:, :, 0] - 1j * pairs[:, :, 1]


def waveform(r, samples=4096):
    """在独立细网格重构相对运动 / Reconstruct the periodic response on a fine grid."""
    return np.fft.irfft(r, n=samples, axis=-1, norm="forward") / 2 + r[..., :1].real / 2


def order_check(derivatives="analytic"):
    """Fig. 8. Pad to H=20, then compare the complete four-mass Fourier vectors."""

    def states(h):
        search = CubicSearch(build(h, derivatives))
        roots = search.roots(70 * tau, max_err=1e-13)
        if len(roots) != 3:
            raise RuntimeError(f"expected three separate roots at 70 Hz, H={h}")
        q = np.vstack(roots)
        return q[np.argsort(abs(relative(q)[:, 1]))]

    ref = states(20)
    errors, orbits = [], {}
    for h in range(1, 17):
        q = states(h)
        orbits[h] = relative(q)
        padded = np.pad(q, ((0, 0), (0, ref.shape[1] - q.shape[1])))
        errors.append(np.linalg.norm(ref - padded, axis=1) / np.linalg.norm(ref, axis=1))
    return np.asarray(errors), orbits


def run(output, derivatives="analytic", *, show=False, refine=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    curves, sections, folds, response = {}, [], [], {}
    for h in (1, 10):
        start = perf_counter()
        problem = build(h, derivatives)
        main, loop = trace(problem)
        elapsed = perf_counter() - start
        closure = np.linalg.norm(loop.coefficients[-1] - loop.coefficients[0])
        print(
            f"H={h}: {len(main.values)} + {len(loop.values)} points in {elapsed:.2f} s, "
            f"closure {closure:.2e} m"
        )
        for name, curve in (("main", main), ("isola", loop)):
            frequencies = turning_points(problem, curve)
            print(f"  {name} folds (Hz):", ", ".join(f"{f:.6f}" for f in frequencies))
            folds.extend(dict(H=h, branch=name, Hz=f) for f in frequencies)
            if refine and h == 10:
                check = turning_points(build(20, derivatives), curve)
                print(f"  H=20 {name} folds (Hz):", ", ".join(f"{f:.6f}" for f in check))
                folds.extend(dict(H=20, branch=name, Hz=f) for f in check)
            q = curve.coefficients[:, 0]
            peak = np.abs(waveform(relative(q))).max(axis=1) * 1e6
            curves[h, name] = curve.values / tau, peak
            np.savez_compressed(output / f"{name}_H{h}.npz", omega=curve.values, q=q)
            for f in (18.8, 37, 39, 40.5, 70, 80):
                roots = curve.crossings(problem, f * tau)
                for root in roots:
                    r = relative(root.numpy())[0]
                    if f == 39:
                        response[h] = r
                    residual = problem.equilibrium(root, problem.scalar(f * tau), False)[0]
                    sections.append(
                        dict(
                            H=h,
                            branch=name,
                            Hz=f,
                            fundamental_um=abs(r[1]) * 1e6,
                            peak_um=abs(waveform(r)).max() * 1e6,
                            residual_N=residual.abs().max().item(),
                        )
                    )
        for f in (70, 80):
            if CubicSearch(problem).uncovered(f * tau, [main, loop]):
                raise RuntimeError(f"unmatched root at {f} Hz, H={h}")
    errors, orbits = order_check(derivatives)
    print("70 Hz, H=10 relative errors against H=20:", errors[9])
    print("39 Hz, H=10, A3,5,7,9 / A1:", abs(response[10][3::2] / response[10][1]))
    write_csv(output / "folds.csv", folds)
    write_csv(output / "sections.csv", sections)
    write_csv(
        output / "orders.csv",
        [dict(H=i, inner=a, middle=b, outer=c) for i, (a, b, c) in enumerate(errors, 1)],
    )
    write_csv(
        output / "response.csv",
        [
            dict(H=h, branch=name, Hz=x, peak_um=y)
            for (h, name), (freq, peak) in curves.items()
            for x, y in zip(freq, peak, strict=True)
        ],
    )

    def phase(r, f):
        velocity = 1j * tau * f * np.arange(r.shape[-1]) * r
        return waveform(r) * 1e6, waveform(velocity) * 1e3

    Display.plot_isola(curves, sections, path=output / "isola.png", show=show)
    Display.plot_isola_orders(
        {h: phase(orbits[h], 70) for h in (1, 3)},
        {h: phase(r, 39) for h, r in response.items()},
        errors,
        abs(response[10][1:] / response[10][1]),
        path=output / "orders.png",
        show=show,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", choices=("analytic", "ad"), default="analytic")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--refine", action="store_true", help="Re-solve the H=10 folds at H=20")
    args = parse_demo(parser, __file__)
    torch.set_num_threads(1)
    run(args.output, args.derivatives, show=not args.no_show, refine=args.refine)
