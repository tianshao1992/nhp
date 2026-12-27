"""自发对称破缺 / EO4 periodic branches of identical bistable crown supports."""

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import brentq

from nhp import HBConfig
from nhp.forces import Cubic
from nhp.forces.analytic.cubic import prepare
from nhp.harmonic import solve_receptance
from papers.output import plot, save, table
from papers.waves import transfer

PAPER = "2015_symmetry_breaking"
SPRING = Cubic((0,), 0.18)  # N/µm³


def stiffness(order, hz=2400):
    """相邻叶片错开半周期 / EO4 uses spatial order 0 at even h and 4 at odd h."""
    z = np.array([1 / transfer(h * hz, 4 * (h % 2))[0] for h in range(order + 1)])
    z[0] = z[0].real
    # Tune the negative linear support to give equilibria q = 0, ±1 µm.
    return z - (z[0].real + 0.18)


def state(z, drive, seed=None):
    """x is the complex axial displacement in µm. The force is in newtons."""
    config = HBConfig(len(z) - 1, 128, "analytic")
    f = np.zeros_like(z)
    f[1] = drive
    # 主支只求奇次谐波。Remove the singular even block from the symmetric
    # solve, then check the full force residual and the unconstrained tangent.
    g = 1 / z
    if seed is None:
        g[::2] = 0
    x, cubic = solve_receptance(
        g[:, None, None],
        (f / z)[:, None],
        SPRING,
        config,
        initial=None if seed is None else seed[:, None],
        reuse_state=True,
    )
    defect = np.max(abs(z * x[:, 0] + cubic[:, 0] - f))
    if not defect < 1e-9:
        raise ArithmeticError(f"port residual {defect} N")
    return x[:, 0], defect


def even_mode(z, x):
    """直流与偶次谐波的切线 / Signed smallest singular value, dropping the DC sine."""
    pairs = np.stack((x.real, -x.imag), axis=1)
    j = prepare(SPRING, pairs[:, :, None], 128).jacobian[:, : pairs.size]
    linear = block_diag(*([[k.real, k.imag], [-k.imag, k.real]] for k in z))
    even = np.arange(pairs.size)
    even = even[(even // 2 % 2 == 0) & (even != 1)]
    block = (j + linear)[np.ix_(even, even)]
    return np.linalg.slogdet(block)[0] * np.linalg.svd(block, compute_uv=False)[-1]


def critical(z):
    def test(load):
        x, _ = state(z, load)
        if max(abs(x[::2])) > 1e-8:
            raise ArithmeticError("left the half-period symmetric solution")
        return even_mode(z, x)

    return brentq(test, 0.1, 2.25, xtol=1e-11)


def branches(z, loads):
    """正负势阱独立起步 / Never inject an asymmetric force or manufacture a reflected curve."""
    seed = np.zeros_like(z)
    seed[0] = 1
    left, right = -seed, seed
    rows = []
    for load in loads:
        middle, r = state(z, load)
        left, a = state(z, load, left)
        right, b = state(z, load, right)
        mirror = max(abs(left + (-1) ** np.arange(len(z)) * right))
        if not (left[0].real < -1e-4 and right[0].real > 1e-4 and mirror < 1e-8):
            raise ArithmeticError("lost a distinct mirror branch")
        rows.append(
            dict(
                load_N=load,
                left_um=left[0].real,
                right_um=right[0].real,
                symmetric_um=middle[0].real,
                fundamental_um=abs(middle[1]),
                tangent_N_um=even_mode(z, middle),
                mirror_um=mirror,
                residual_N=max(a, b, r),
            )
        )
    return rows


def main():
    z = stiffness(13)
    checks = []
    for h in (1, 3, 5, 9, 13):
        load = critical(z[: h + 1])
        x, defect = state(z[: h + 1], load)
        checks.append(
            dict(
                order=h,
                critical_N=load,
                residual_N=defect,
                tangent_N_um=even_mode(z[: h + 1], x),
                max_even_um=max(abs(x[::2])),
            )
        )
    loads = load * (1 - np.linspace(1, 0.005, 101) ** 2)
    rows = branches(z, loads)
    fig, (branch, tangent) = plot()
    fig.suptitle("H8 disc   /   Identical bistable supports, EO4, 2400 Hz")
    sample = np.linspace(0, 2.2, 81)
    q0 = [state(z, f)[0][0].real for f in sample]
    branch.plot(sample, q0, "--", label="Symmetric, zero mean")
    for key, label in [("left_um", "Negative well"), ("right_um", "Positive well")]:
        branch.plot(loads, [r[key] for r in rows], label=label)
    branch.plot(load, 0, "ko", label=f"Critical {load:.5f} N")
    branch.set(title="Independent solutions", xlabel="Drive per blade (N)", ylabel="Mean (µm)")
    branch.legend(loc="upper right", fontsize=8, frameon=False)
    tangent.axhline(0, color="0.6", lw=1)
    tangent.axvline(load, color="0.6", ls="--")
    sample = np.linspace(1.81, 1.85, 81)
    for h in (1, 13):
        s = z[: h + 1]
        tangent.plot(sample, [even_mode(s, state(s, f)[0]) for f in sample], label=f"H = {h}")
    tangent.set(
        title="Symmetric branch   /   Near the threshold",
        xlabel="Drive per blade (N)",
        ylabel="Signed even-mode singular value (N/µm)",
    )
    tangent.legend(frameon=False)
    table(PAPER, "symmetry", rows)
    table(PAPER, "order", checks)
    save(PAPER, "symmetry", fig)


if __name__ == "__main__":
    main()
