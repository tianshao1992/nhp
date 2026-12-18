"""Petrov 接触截面 / Compare independent shooting seeds and HB branch crossings."""

from dataclasses import replace
from math import tau
from pathlib import Path

import numpy as np

from demo.contact_peaks import build, sweep
from demo.contact_sensitivity import solve_at
from nhp.analysis.contact_stability import PARAMETERS, contact_modes
from nhp.tools.Results import write_csv

from .normal import discover
from .plot import plot_section

OUTPUT = Path(__file__).parent / "results"


def _response(p, omega, seed):
    """定频校正，含滑块记忆的变分 / Correct the full orbit and propagate memory."""
    q = solve_at(p, omega, seed)
    modes, dq, phases = contact_modes(p, omega, q)
    j = PARAMETERS.index("ky")
    x, y = q.numpy().reshape(-1, 2, 2)[1].T
    dy = dq[:, j].reshape(-1, 2, 2)[1, :, 1]
    residual, _ = p.equilibrium(q, p.scalar(omega), False)
    row = dict(
        Ax=np.linalg.norm(x),
        Ay=np.linalg.norm(y),
        open_fraction=sum(angle for name, angle in phases if name == "open") / tau,
        growth=max(roots[0].real for roots, _ in modes),
        sigma_y=modes[1][0][0].real,
        dAy_dky=y @ dy / np.linalg.norm(y),
        dsigma_y_dky=modes[1][1][0, j].real,
        residual_inf=residual.abs().max().item(),
    )
    return q, row, [name for name, _ in phases]


def _check_slope(p, omega, q, sequence):
    """同支重求解 / Hold ω fixed and reject changes of event sequence."""
    step = 1e-5 * p.fn.ky
    values = []
    for delta in (-step, step):
        perturbed = p.with_parameters(ky=p.fn.ky + delta)
        x, row, events = _response(perturbed, omega, q)
        if events != sequence or (x - q).abs().max() > 0.1:
            raise RuntimeError("the finite difference left the local branch")
        values.append(np.array([row["Ay"], row["sigma_y"]]))
    return (values[1] - values[0]) / (2 * step)


def compare(omega=10.3):
    """先独立求解，再扫频匹配 / The sweep supplies no initial guesses to discovery."""
    p, ad = build(), build(derivatives="ad")
    grid, values, seeds = discover(omega, n0=p.fn.n0, ky=p.fn.ky, harmonics=p.config.harmonics)
    rows, solutions = [], []
    for seed in seeds:
        q, row, events = _response(p, omega, seed.q)
        other, auto, _ = _response(ad, omega, seed.q)
        if any(np.allclose(q, prev, rtol=1e-8, atol=1e-9) for prev in solutions):
            raise RuntimeError("different normal seeds converged to the same HB orbit")
        solutions.append(q)
        d_amp, d_sigma = _check_slope(p, omega, q, events)
        rows.append(
            dict(
                omega=omega,
                angle=seed.angle,
                open_shooting=1 - seed.angle / tau,
                sigma_y_shooting=seed.growth,
                **row,
                dAy_dky_fd=d_amp,
                dsigma_y_dky_fd=d_sigma,
                ad_q_error=(q - other).abs().max().item(),
                ad_dAy_error=abs(row["dAy_dky"] - auto["dAy_dky"]),
                ad_dsigma_error=abs(row["dsigma_y_dky"] - auto["dsigma_y_dky"]),
            )
        )

    branch = replace(sweep(9.95, 11.45), arc_len=0.05).solve(p)
    if branch.failure:
        raise RuntimeError(branch.failure)
    crossings = branch.crossings(p, omega)
    if not rows or len(rows) != len(crossings):
        raise RuntimeError(f"found {len(rows)} shooting seeds and {len(crossings)} HB crossings")
    # 保留延拓顺序，比较整个 Fourier 向量。Match full states one-to-one.
    seen = set()
    for row, q in zip(rows, solutions):
        errors = [(q - other).abs().max().item() for other in crossings]
        i = int(np.argmin(errors))
        if errors[i] > 1e-7 or i in seen:
            raise RuntimeError(f"ambiguous or unmatched state at ω={omega:g}, errors={errors}")
        seen.add(i)
        row.update(crossing=i + 1, crossing_error=errors[i])
    return rows, branch, grid, values


def main():
    rows, branch, grid, values = compare()
    write_csv(OUTPUT / "section.csv", rows)
    plot_section(rows, branch, grid, values, OUTPUT / "section.png")
    print("Crossing      Ay       open       growth    dσy/dky     AD error    FD error")
    for r in rows:
        print(
            f"{r['crossing']:>5} {r['Ay']:11.6f} {r['open_fraction']:10.4%} "
            f"{r['growth']:11.6f} {r['dsigma_y_dky']:10.6f} {r['ad_dsigma_error']:11.2e} "
            f"{abs(r['dsigma_y_dky'] - r['dsigma_y_dky_fd']):11.2e}"
        )
    print(OUTPUT)


if __name__ == "__main__":
    main()
