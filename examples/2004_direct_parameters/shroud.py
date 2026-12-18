"""2004 直接参数延拓 / At each fixed frequency use the full Jacobian [R_q, R_p]."""

from math import tau

from examples.shroud.model import problem
from examples.shroud.output import plot, save, table
from examples.shroud.response import amplitude, contact, solve
from nhp import ArcLengthSolver

PAPER = "2004_direct_parameters"


def branch(hz, end=8):
    p = -0.5
    hb = problem(p)
    q = solve(hb, hz)
    arc = ArcLengthSolver(hb, arc_len=0.65, weight_p=6.0, max_iter=20, max_err=1e-9)
    rows = []
    for _ in range(450):
        # 弧长状态携带当前 p / The arc solver need not mutate the original force.
        current = hb.with_parameters(n0=p)
        state = contact(current, q)
        rows.append(dict(Hz=hz, p_N=p, axial_um=amplitude(q) / 2, **state))
        if p >= end:
            return rows
        pressure, q = arc.solve_p_X(hz * tau, p, q, "n0")
        p = pressure.item()
        if p > end:
            p = end
            hb = problem(p)
            q = solve(hb, hz, q)
    raise ArithmeticError("preload continuation stopped inside the requested range")


def main():
    fig, (a, b) = plot()
    rows = []
    for hz in (2700, 2750, 2800, 2840):
        data = branch(hz)
        rows.extend(data)
        p = [r["p_N"] for r in data]
        a.plot(p, [r["axial_um"] for r in data], label=f"{hz} Hz")
        b.plot(p, [r["loss_uJ"] for r in data], label=f"{hz} Hz")
    a.set(
        title="Fixed frequency   /   Direct continuation",
        xlabel="Signed preload (N)",
        ylabel="Axial amplitude (µm)",
    )
    b.set(
        title="Friction dissipation per joint",
        xlabel="Signed preload (N)",
        ylabel="Work per cycle (µJ)",
    )
    a.legend()
    b.legend()
    table(PAPER, "parameters", rows)
    save(PAPER, "parameters", fig)
    print("Accepted states", len(rows))


if __name__ == "__main__":
    main()
