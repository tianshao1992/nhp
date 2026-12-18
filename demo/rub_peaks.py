"""二维转子碰摩 / Synchronous rotor rub, two peak loci and their stability.

SI units internally. In this isotropic rotor, x + iy = Z exp(iωt), R = |Z|.
D = K - Mω² + i Cω + k_c (1 + iμ) max(1 - g/R, 0),  D Z = U ω².
The two checks below assume a circular orbit and a fixed direction of rub.
"""

from argparse import ArgumentParser
from math import hypot, sqrt
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

from nhp import FrequencySweep, HarmonicBalance, HBConfig, Model, PeakSearch, UnbalanceLoad
from nhp.analysis.stability import StabilitySolver
from nhp.forces import Rub
from nhp.tools import Display
from nhp.tools.Experiment import result_dir
from nhp.tools.Results import write_csv

M, C, K = 2.0, 80.0, 60_000.0
GAP, CONTACT = 100e-6, 80_000.0
UNBALANCES = (50, 60, 80, 100, 120)  # g mm
FRICTIONS = (0.20, 0.30, 0.45, 0.55, 0.70)
SWEEP = FrequencySweep(
    115,
    285,
    endpoints=True,
    arc_len=0.035,
    weight=1 / GAP,
    weight_w=0.01,
    max_iter=25,
    max_step=28,
    min_step=1e-11,
    max_err=1e-11,
)
SEARCH = PeakSearch(SWEEP, step=0.5, check_step=0.05, slope_tol=1e-15)


def rotor(unbalance, mu, derivatives="analytic"):
    """沿用 1_rub_2d 的各向同性模型 / U in g mm, ω in rad/s."""
    eye = np.eye(2)
    model = Model(K=K * eye, C=C * eye, M=M * eye)
    u = unbalance * 1e-6
    load = UnbalanceLoad((0, 1), cosine=(u, 0), sine=(0, u))
    rub = Rub((0, 1), g=GAP, k=CONTACT, miu=mu)
    # The orbit is synchronous, but its rotating tangent needs additional Hill modes.
    return HarmonicBalance(model, load, rub, HBConfig(3, 64, derivatives))


def circular_peak(unbalance, mu):
    """独立校核 / Eliminate ω from ∂ω(|D|² / ω⁴) = 0 at constant R.

    With A = K + k_eff, B = μ k_eff, solve
    (2 M A - C²) ω² - 3 C B ω - 2 (A² + B²) = 0 on the rubbing branch.
    """

    def state(radius):
        ke = CONTACT * (1 - GAP / radius)
        a, b = K + ke, mu * ke
        alpha, beta = 2 * M * a - C**2, 3 * C * b
        w = (beta + sqrt(beta**2 + 8 * alpha * (a * a + b * b))) / (2 * alpha)
        return w, radius * hypot(a - M * w**2, C * w + b) / w**2

    r = brentq(lambda r: state(r)[1] - unbalance * 1e-6, GAP, 10 * GAP, xtol=1e-16)
    return state(r)[0], r


def rotating_growth(w, radius, mu):
    """旋转系变分 / Maximum Floquet real part in s⁻¹ at a full-rub peak.

    In the radial and tangential basis, time differentiation becomes d/dt + ωJ.
    """
    if radius <= GAP:
        raise ValueError("The full-rub tangent requires strict contact")
    eye = np.eye(2)
    j = np.array([[0, -1], [1, 0]])
    tangent = CONTACT * (eye + mu * j) @ np.diag([1.0, 1 - GAP / radius])
    stiffness = (K - M * w**2) * eye + C * w * j + tangent
    damping = C * eye + 2 * M * w * j
    system = np.block([[0 * eye, eye], [-stiffness / M, -damping / M]])
    return float(np.linalg.eigvals(system).real.max())


def trace(axis, derivatives):
    """改变一个参数，另一个固定 / Two slices through (U, μ) = (80, 0.70)."""
    if axis not in ("U", "mu"):
        raise ValueError("Select U or mu")
    if axis == "U":
        grid, seed = range(50, 121), 178.5
    else:
        # Locate the neutral point independently, then verify it with the HB solution.
        critical = brentq(lambda mu: rotating_growth(*circular_peak(80, mu), mu), 0.2, 0.7)
        grid = sorted([i / 100 for i in range(20, 71)] + [critical], reverse=True)
        seed = 200.0

    def parameters(p):
        return (p, 0.70) if axis == "U" else (80, p)

    def build(p):
        return rotor(*parameters(p), derivatives)

    for point in SEARCH.trace(build, grid, seed, max_jump=1.0):
        peak = point.peak
        if peak is None or peak.kind != "stationary" or point.segment != 1:
            raise RuntimeError(f"Check peak continuity at {axis}={point.parameter}")
        u, mu = parameters(point.parameter)
        w, r = peak.frequency, peak.amplitude
        w_ref, r_ref = circular_peak(u, mu)
        model = build(point.parameter)
        modes, _ = StabilitySolver(model).solve(model.scalar(w), peak.coefficients)
        growth = rotating_growth(w, r, mu)
        hill = modes[:, 0].max()
        if abs(w - w_ref) > 1e-6 or abs(r - r_ref) > 1e-12 or abs(hill - growth) > 1e-6:
            raise RuntimeError(f"Independent peak check failed at U={u}, μ={mu}")
        status = "neutral" if abs(growth) < 1e-7 else "stable" if growth < 0 else "unstable"
        yield dict(
            axis=axis,
            U_g_mm=u,
            mu=mu,
            omega_rad_s=w,
            radius_um=r * 1e6,
            status=status,
            hill_per_s=hill,
            rotating_per_s=growth,
            reference_rad_s=w_ref,
            reference_um=r_ref * 1e6,
            residual_N=peak.residual,
            left_um=peak.left.amplitude * 1e6,
            right_um=peak.right.amplitude * 1e6,
        )


def branch(u, mu, derivatives):
    """保留弧长次序、检查圆轨道 / Verify Z along the original arclength path."""
    for index, (omega, q, info) in enumerate(SWEEP.steps(rotor(u, mu, derivatives))):
        w = float(omega)
        pairs = q.detach().numpy().reshape(-1, 2, 2)
        x, y = pairs[1, 0]
        orbit = np.zeros_like(pairs)
        orbit[1] = [[x, y], [-y, x]]
        r = hypot(x, y)
        d = K - M * w**2 + 1j * C * w + CONTACT * (1 + 1j * mu) * max(1 - GAP / r, 0)
        if np.max(abs(pairs - orbit)) > 1e-12 or abs(d * complex(x, y) - u * 1e-6 * w**2) > 1e-8:
            raise RuntimeError(f"Non-circular or unbalanced orbit at ω={w}")
        yield dict(
            U_g_mm=u,
            mu=mu,
            index=index,
            omega_rad_s=w,
            radius_um=r * 1e6,
            contact=r > GAP,
            residual_N=info.residual_norm,
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=result_dir(__file__))
    parser.add_argument("--derivatives", choices=("analytic", "ad"), default="analytic")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = [(u, 0.7) for u in UNBALANCES] + [(80, mu) for mu in FRICTIONS if mu != 0.7]
    paths = {case: list(branch(*case, args.derivatives)) for case in cases}
    peaks = [p for axis in ("U", "mu") for p in trace(axis, args.derivatives)]
    write_csv(args.output / "sweeps.csv", [p for path in paths.values() for p in path])
    write_csv(args.output / "peaks.csv", peaks)
    Display.plot_rub_peaks(
        paths,
        peaks,
        UNBALANCES,
        FRICTIONS,
        GAP,
        path=args.output / "figure.png",
        show=not args.no_show,
    )
    print(len(paths), "sweeps,", len(peaks), "peak records")
    print("Neutral friction coefficient", next(p["mu"] for p in peaks if p["status"] == "neutral"))


if __name__ == "__main__":
    main()
