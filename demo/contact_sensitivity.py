"""Petrov 2017 stability derivatives applied to the 2003 two-axis interface.

切向滑块具有记忆。并列给出周期切线近似和带粘着记忆的一周期变分。
"""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import eig

from demo.contact_peaks import build, sweep
from nhp import NewtonSolver
from nhp.analysis.contact_stability import PARAMETERS, contact_modes
from nhp.forces.analytic.friction import prepare
from nhp.tools import Display
from nhp.tools.Experiment import result_dir
from nhp.tools.Results import write_csv


def projected_modes(problem, w, q, dq):
    """Frequency-domain comparison only. Retain both roots in the primary band.

    由 J=R_q 构造二次特征问题，沿响应支求 D_p J。该近似对周期扰动
    使用相同的滑块历史切线，不能替代有记忆的全周期状态变分。
    """
    projection = prepare(problem.fn, q.numpy().reshape(-1, 2, 2), problem.config.samples)
    jac = problem.matrix(w)[0].numpy() + projection.jacobian[:, : problem.size]
    directions = np.vstack((dq, np.eye(4)))
    changes = [projection.directional(v)[:, : problem.size] for v in directions.T]
    b1, b2 = problem.linear.get_B(w)
    results = []
    for axis in (0, 1):
        # 法向方程不依赖切向位移，两个对角块的根给出全耦合系统的谱。
        indices = np.r_[axis, np.arange(4 + axis, problem.size, 2)]
        block = np.ix_(indices, indices)
        eye = np.eye(len(indices))
        zero = np.zeros_like(eye)
        a = np.block([[zero, eye], [jac[block], b1.numpy()[block]]])
        b = np.block([[eye, zero], [zero, -b2.numpy()[block]]])
        roots, left, right = eig(a, b, left=True)
        chosen = np.argsort(abs(roots.imag))[:2]
        # 同一共轭对只取虚部非负者，两实根取实部较大者。
        i = max(chosen, key=lambda j: (round(roots[j].real, 9), roots[j].imag))
        ell, r = left[:, i].conj(), right[:, i]
        den = ell @ b @ r
        if abs(den) < 1e-10:
            raise ValueError("ill-conditioned projected sensitivity")
        deriv = [ell[len(eye) :] @ dj[block] @ r[: len(eye)] / den for dj in changes]
        results.append((roots[i], np.array(deriv)))
    return results


def evaluate(problem, omega, q):
    """沿一条正则支求两个方向的基频幅值、指数与四参数一阶导数。"""
    modes, dq, phases = contact_modes(problem, omega, q)
    approx = projected_modes(problem, problem.scalar(omega), q, dq)
    row = dict(
        omega=omega, open_fraction=sum(t for state, t in phases if state == "open") / (2 * np.pi)
    )
    for i, axis in enumerate("xy"):
        ab = q.numpy().reshape(-1, 2, 2)[1, :, i]
        amp = np.linalg.norm(ab)
        da = (ab / amp) @ dq.reshape(-1, 2, 2, 4)[1, :, i, :]
        roots, deriv = modes[i]
        root, hill = approx[i]
        row.update(
            {
                f"A{axis}": amp,
                f"sigma_{axis}": roots[0].real,
                f"beta_{axis}": roots[0].imag,
                f"projected_{axis}": root.real,
            }
        )
        for j, p in enumerate(PARAMETERS):
            row[f"dA{axis}_{p}"] = da[j]
            row[f"dsigma_{axis}_{p}"] = deriv[0, j].real
            row[f"dprojected_{axis}_{p}"] = hill[j].real
    row["sequence"] = "/".join(name for name, _ in phases)
    row["growth"] = max(row["sigma_x"], row["sigma_y"])
    return row


def solve_at(problem, omega, seed):
    return NewtonSolver(problem, max_iter=40, max_err=2e-13).solve_w_X(omega, X0=seed)


def paths(derivatives="analytic"):
    """只保留原始弧长次序。Never sort multi-valued data by frequency."""
    model = build(derivatives=derivatives)
    rows, section = [], []
    previous = None
    for w, q, info in replace(sweep(9.95, 11.45), arc_len=0.027).steps(model):
        row = evaluate(model, float(w), q)
        rows.append(row | dict(residual=info.residual_norm))
        if previous is not None and (previous < 10.3) != (float(w) < 10.3):
            section.append(solve_at(model, 10.3, q))
        previous = float(w)
    if len(section) != 3:
        raise RuntimeError("expected three crossings near the normal resonance")
    return rows, section


def check_section(section, omega=10.3, *, derivatives="analytic"):
    """Re-solve the same branch on each side. Check amplitude and both stability estimates."""
    m = build(derivatives=derivatives)
    for branch, q in enumerate(section, 1):
        base = evaluate(m, omega, q)
        for p in PARAMETERS:
            v = getattr(m.fn, p)
            step = 1e-5 * v
            perturbed = []
            for u in [v - step, v + step]:
                case = m.with_parameters(**{p: u})
                x = solve_at(case, omega, q)
                if (x - q).abs().max() > 0.1:
                    raise RuntimeError("perturbation left the reference branch")
                row = evaluate(case, omega, x)
                if row["sequence"] != base["sequence"]:
                    raise RuntimeError("perturbation changed the event sequence")
                perturbed.append(row)
            for metric in ("Ax", "Ay", "sigma_x", "sigma_y", "projected_x", "projected_y"):
                pred = base[f"d{metric}_{p}"]
                fd = (perturbed[1][metric] - perturbed[0][metric]) / (2 * step)
                if not np.isclose(fd, pred, rtol=1e-5, atol=1e-7):
                    raise RuntimeError(f"check {metric}, {p}, branch {branch}: {pred} vs {fd}")
                yield dict(
                    branch=branch,
                    omega=omega,
                    metric=metric,
                    value=base[metric],
                    parameter=p,
                    step=step,
                    derivative=pred,
                    central=fd,
                    error=abs(fd - pred),
                )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--derivatives",
        choices=("analytic", "ad"),
        default="analytic",
        help="HB orbit and its sensitivities only. Floquet derivatives are analytic.",
    )
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = result_dir(__file__, args.derivatives)
    rows, section = paths(args.derivatives)
    checks = list(check_section(section, derivatives=args.derivatives))
    write_csv(args.output / "branches.csv", rows)
    write_csv(args.output / "checks.csv", checks)
    np.savetxt(args.output / "section.csv", np.vstack([q.numpy() for q in section]), delimiter=",")
    p = build().fn
    Display.plot_contact_sensitivity(
        rows,
        checks,
        {k: getattr(p, k) for k in PARAMETERS},
        path=args.output / "figure.png",
        show=not args.no_show,
    )
    print(len(rows), "points", len(checks), "checks", max(r["error"] for r in checks))


if __name__ == "__main__":
    main()
