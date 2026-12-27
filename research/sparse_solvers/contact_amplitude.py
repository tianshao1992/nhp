"""Continue a period-doubled branch by odd harmonic amplitude, then return to fixed k."""

import argparse
from dataclasses import replace

import numpy as np
import torch

from nhp.analysis import AdaptiveContact
from nhp.analysis.contact_cycle import _inspect
from nhp.analysis.contact_order import _align_period
from nhp.continuation import correct_amplitude
from nhp.fem import ContactHarmonics
from nhp.harmonic.receptance import _pairs
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import CASES, SCALE, _Path, forcing
from research.sparse_solvers.contact_family import check_double, experiment
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_order import _work
from research.sparse_solvers.contact_validation import FAILURES
from research.sparse_solvers.run import record

# 第一个种子来自自由积分，其余沿已核验的两周期支加载。
RAMP = (
    48,
    47,
    46.5,
    46.25,
    46,
    45.9,
    45.8,
    45.75,
    45.7,
    45.675,
    45.665,
    45.66,
    45.658,
    45.6572,
    45.6569,
)


def section(solver, half, k, d, amplitude):
    """One HB section at prescribed ||d_odd||, with s = 0.005 log(k) free."""
    path = _Path(solver, half, drive=2)
    state = torch.from_numpy(np.r_[_pairs(d), SCALE * np.log(k)])[None]
    mask = torch.zeros(state.shape[1], dtype=torch.bool)
    mask[:-1].reshape(-1, 4)[1::2] = True
    z = correct_amplitude(path.equations, state, mask, amplitude, tol=5e-14)
    d = path.eq.phasor(z[0, :-1].numpy())
    d[0] = d[0].real
    return np.exp(z[0, -1].item() / SCALE), d


def predict(k, left, right):
    """Interpolate even coefficients and d_odd/A in A², after aligning the T shift."""
    lo, u = left
    hi, v = right
    if not min(lo, hi) <= k <= max(lo, hi) or hi == lo or u.shape != v.shape:
        raise ValueError("Need two distinct sections bracketing the target stiffness")
    a, b = (np.linalg.norm(d[1::2]) for d in (u, v))
    if not min(a, b) > 1e-6 or a == b:
        raise ValueError("Need two distinct resolved odd amplitudes")
    p, q = u[1::2] / a, v[1::2] / b
    if np.vdot(p, q).real < 0:
        q = -q
    if not np.linalg.norm(p - q) < 0.5:
        raise ArithmeticError("Odd mode shape changed across the bracket")
    w = (k - lo) / (hi - lo)
    guess = (1 - w) * u + w * v
    # Local predictor only. 固定目标重新平衡，不能直接把插值结果视为解。
    guess[1::2] = np.sqrt((1 - w) * a * a + w * b * b) * ((1 - w) * p + w * q)
    return guess


def relative_change(d, old):
    """Compare spectra modulo a shift of one forcing period, in units of ||d_odd||."""
    padded = np.pad(old, ((0, len(d) - len(old)), (0, 0)))
    padded, _ = _align_period(d, padded, ())
    return np.linalg.norm(d - padded) / np.linalg.norm(d[1::2])


def fixed(solver, model, half, k, seed):
    """Identical local corrector and time audit for both predictors."""
    load, cfg = forcing(half.order, drive=2)
    law = half.law(k)
    out = solver.solve(
        half.omega, load, law, cfg, initial=seed, krylov_order=15, max_err=5e-14, port_atol=2e-10
    )
    d = out.displacement
    cycle, events = _inspect(law, d, matrix_free=True)
    power = _work(model[0], model[2], half.omega, load[2], out, cycle, drive=2)
    work = max(power["work_defect"], power["harmonic_defect"])
    if not (out.field_residual <= 1e-8 and work <= 1e-8):
        raise ArithmeticError("Field or power balance failed")
    check = check_double(half, k, out, events, step_scale=0.5)
    return dict(check, field=out.field_residual, work=work), d


def compare(folder, case, seed, targets, orders, amplitudes):
    """Repeat with the same starting spectrum. Never use a shooting result to predict k."""
    if not orders or orders[0] + 1 < len(seed) or any(b <= a for a, b in zip(orders, orders[1:])):
        raise ValueError("Need increasing orders retaining the whole seed")
    if len(amplitudes) != 2 or not 1e-6 < min(amplitudes) < max(amplitudes) < np.inf:
        raise ValueError("Select two distinct finite amplitudes above the odd threshold")
    if not targets or len(set(targets)) != len(targets) or not all(0 < k < np.inf for k in targets):
        raise ValueError("Need distinct finite positive stiffnesses")
    model = chain(4)
    solver = ContactHarmonics(*model)
    previous = {}
    rows, sections = [], []
    for h in orders:
        half = replace(case, omega=case.omega / 2, order=h)
        start = np.pad(seed, ((0, h + 1 - len(seed)), (0, 0)))
        ends = []
        k, d = RAMP[-1], start
        failure = ""
        for a in amplitudes:
            try:
                k, d = section(solver, half, k, d, a)
                ends.append((k, d))
            except FAILURES as exc:
                failure = f"Section at A={a}: {exc}"
            sections.append(dict(order=h, amplitude=a, k=None if failure else k, error=failure))
            write_csv(folder / "sections.csv", sections)
            if failure:
                break
        for mode in ("fixed", "amplitude"):
            last = start
            for target in targets:
                key = mode, target
                row = dict(
                    order=h,
                    method=mode,
                    k=target,
                    verified=False,
                    across=None,
                    confirmed=False,
                    error="",
                )
                try:
                    if mode == "amplitude" and failure:
                        raise ArithmeticError(failure)
                    initial = last if mode == "fixed" else predict(target, *ends)
                    check, d = fixed(solver, model, half, target, initial)
                    row.update(check)
                    if not relative_change(d, initial) < 0.5:
                        raise ArithmeticError("Fixed correction moved away from its predictor")
                    if key in previous:
                        old, valid, stability = previous[key]
                        row["across"] = relative_change(d, old)
                        # 两个相邻试验阶次都通过时域核验，再查谱差与稳定性。
                        row["confirmed"] = (
                            valid
                            and row["verified"]
                            and row["across"] < 0.01
                            and row["stability"] == stability != "unresolved"
                        )
                    last = d
                    previous[key] = d, row["verified"], row["stability"]
                except FAILURES as exc:
                    row.update(verified=False, error=str(exc))
                    previous.pop(key, None)
                rows.append(row)
                fields = dict.fromkeys(key for r in rows for key in r)
                write_csv(folder / "comparison.csv", [fields | r for r in rows])
                print(
                    h,
                    mode,
                    target,
                    row["verified"],
                    row.get("error_over_odd"),
                    row["error"],
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, nargs="+", default=[479, 607, 735, 863])
    parser.add_argument("--targets", type=float, nargs="+", default=[45.65675, 45.65665, 45.6566])
    parser.add_argument("--amplitudes", type=float, nargs=2, default=[1.05e-4, 4e-5])
    args = parser.parse_args()
    case = replace(CASES[31], omega=1.44, preload=0.13, step=0.001)
    policy = AdaptiveContact(
        (159, *range(351, 1184, 32)), probe=47, margin_factor=1, duration_rtol=0.01
    )
    with record("odd-continuation", dict(**vars(args), ramp=RAMP)) as folder:
        seed = experiment(
            folder, case, (10, 65), [48], limit=1600, double=RAMP, double_policy=policy
        )
        compare(folder, case, seed, **vars(args))


if __name__ == "__main__":
    main()
