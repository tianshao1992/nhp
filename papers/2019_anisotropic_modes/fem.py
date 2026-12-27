"""八叶盘开冠、节径 4 / Rotated cubic elasticity, frequency and mode-shape derivatives."""

from math import tau

import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.linalg import eigsh, spsolve

from papers.disk import geometry
from papers.material import Crystal

PAPER = "2019_anisotropic_modes"


def sector():
    x, cells, _, fe, t0, t1, *_ = geometry()
    t = t0 - t1
    return Crystal.assemble(x, cells, t), t.T @ fe.M @ t


def modes(k, m):
    """Three mass-normalized real modes, including one guard mode."""
    lam, v = eigsh(k, M=m, k=3, sigma=0, v0=np.random.default_rng(9).normal(size=k.shape[0]))
    error = np.linalg.norm(k @ v - (m @ v) * lam, axis=0) / np.linalg.norm(k @ v, axis=0)
    if not (np.all(lam > 0) and max(error) < 1e-7 and min(np.diff(lam) / lam[:-1]) > 1e-5):
        raise ArithmeticError("Require well-separated positive eigenvalues and accurate modes")
    return lam, v, error


def derivative(k, dk, m, lam, v):
    """Simple eigenpair tangent. Enforce vᵀ M v′ = 0 with one extra row."""
    mv = m @ v
    slope = v @ (dk @ v)
    border = csr_matrix(mv[:, None])
    system = bmat([[k - lam * m, border], [border.T, None]], format="csc")
    dv = spsolve(system, np.r_[slope * mv - dk @ v, 0])[:-1]
    return slope / (2 * tau * np.sqrt(lam)), dv


def compare(crystal, m, degrees=12.0):
    """检查同一简单特征对 / Compare finite differences only after mass-MAC sign alignment."""
    a = np.deg2rad(degrees)
    k, dk = crystal.evaluate(a)
    lam, v, _ = modes(k, m)
    slope, dv = derivative(k, dk, m, lam[0], v[:, 0])
    rows = []
    for step in (2.0, 1.0, 0.5, 0.1, 0.01):
        h = np.deg2rad(step)
        pairs = []
        for angle in (a - h, a + h):
            eig, shape, _ = modes(crystal.evaluate(angle)[0], m)
            overlap = v[:, 0] @ (m @ shape)
            i = np.argmax(abs(overlap))
            if overlap[i] ** 2 < 0.95:
                raise ArithmeticError("Ambiguous mode match")
            pairs.append((np.sqrt(eig[i]) / tau, np.sign(overlap[i]) * shape[:, i]))
        fd, vd = [(hi - lo) / (2 * h) for lo, hi in zip(*pairs)]
        rows.append(
            dict(
                angle_deg=degrees,
                step_deg=step,
                slope_Hz_rad=slope,
                central_Hz_rad=fd,
                frequency_error=abs(fd / slope - 1),
                shape_error=np.sqrt((vd - dv) @ (m @ (vd - dv)) / (dv @ (m @ dv))),
            )
        )
    return rows


def main():
    from papers.output import plot, save, table

    crystal, m = sector()
    rows = []
    previous = None
    for degrees in np.arange(0, 46, 1):
        angle = np.deg2rad(degrees)
        k, dk = crystal.evaluate(angle)
        lam, v, error = modes(k, m)
        mac = np.ones(2) if previous is None else np.diag(previous.T @ (m @ v))[:2] ** 2
        if min(mac) < 0.95:
            raise ArithmeticError("Resolve the mode crossing before plotting")
        previous = v
        for i in (0, 1):
            slope = v[:, i] @ (dk @ v[:, i]) / (2 * tau * np.sqrt(lam[i]))
            rows.append(
                dict(
                    angle_deg=degrees,
                    mode=i + 1,
                    frequency_Hz=np.sqrt(lam[i]) / tau,
                    slope_Hz_deg=np.deg2rad(slope),
                    mac=mac[i],
                    residual=error[i],
                )
            )

    checks = compare(crystal, m)
    table(PAPER, "orientation", rows)
    table(PAPER, "derivatives", checks)
    fig, (left, right) = plot()
    for mode in (1, 2):
        line = [r for r in rows if r["mode"] == mode]
        left.plot(
            [r["angle_deg"] for r in line], [r["frequency_Hz"] for r in line], label=f"Mode {mode}"
        )
    left.set(
        xlabel="Crystal rotation about x (deg)",
        ylabel="Frequency (Hz)",
        title="Open shrouds   /   Nodal diameter 4",
    )
    for key, label in (("frequency_error", "Frequency"), ("shape_error", "Mode shape (mass norm)")):
        right.loglog([r["step_deg"] for r in checks], [r[key] for r in checks], "o-", label=label)
    right.set(
        xlabel="Central difference step (deg)",
        ylabel="Relative derivative error",
        title="Mode 1 at 12°   /   Signed, matched shapes",
    )
    for ax in (left, right):
        ax.legend()
    save(PAPER, "orientation", fig)
    print(rows[:2], rows[-2:], checks[-1], "min MAC", min(r["mac"] for r in rows))


if __name__ == "__main__":
    main()
