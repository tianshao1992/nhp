"""限位接触三重核验。Run python -m demo.stop_balance from the repository root."""

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import roots_legendre

from nhp import HBConfig
from nhp.forces import DoubleGap, Gap
from nhp.harmonic import refine_reaction, solve_receptance

TAU = 2 * np.pi


@dataclass(frozen=True)
class Oscillator:
    """SI units. One mass, a grounded spring, a dashpot and one or two stops."""

    pair: bool
    mass: float = 1.0
    damping: float = 0.15
    stiffness: float = 4.0
    omega: float = 1.4
    load: float = 2.0
    gap: float = 0.45
    stop: float = 30.0

    def elastic(self, x):
        y = np.maximum(x - self.gap, 0.0)
        if self.pair:
            y = y - np.maximum(-x - self.gap, 0.0)
        return self.stop * y

    def system(self, h):
        w = np.arange(h + 1) * self.omega
        z = self.stiffness - self.mass * w**2 + 1j * w * self.damping
        b = np.zeros(h + 1, complex)
        b[1] = self.load
        return z, b

    def inputs(self, h):
        z, b = self.system(h)
        cls = DoubleGap if self.pair else Gap
        force = cls([0], self.gap, self.stop, integration="event")
        cfg = HBConfig(h, 4 * (h + 1), "analytic")
        return (1 / z)[:, None, None], (b / z)[:, None], force, cfg


def waveform(q, theta):
    """x(theta) = Re sum q[h] exp(i h theta), including the unscaled mean."""
    return np.polynomial.polynomial.polyval(np.exp(1j * theta), q).real


def cuts(model, q, n):
    """Independent crossings for these broad, transversal contact windows."""
    grid = np.linspace(0, TAU, n + 1)
    x = waveform(q, grid)
    edges = [0.0, TAU]
    for sign in (1, -1) if model.pair else (1,):
        f = sign * x - model.gap
        edges.extend(grid[(f == 0) & (grid > 0) & (grid < TAU)])
        for j in np.flatnonzero(np.signbit(f[1:]) != np.signbit(f[:-1])):
            edges.append(
                brentq(
                    lambda t: sign * waveform(q, t) - model.gap, grid[j], grid[j + 1], xtol=1e-14
                )
            )
    return np.unique(edges)


def project(model, q, density=1):
    """Piecewise Gauss integration, independent of all NHP event kernels."""
    q = np.asarray(q, complex)
    if q.ndim != 1 or len(q) < 2 or not np.isfinite(q).all() or q[0].imag:
        raise ValueError("expected one finite displacement series with real DC")
    h = len(q) - 1
    edges = cuts(model, q, density * max(512, 64 * h))
    nodes, weights = roots_legendre(density * (4 * h + 64))
    coeff = np.zeros_like(q)
    duty = energy = 0.0
    pieces = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        theta = mid + half * nodes
        measure = (half / TAU) * weights
        force = model.elastic(waveform(q, theta))
        if model.elastic(waveform(q, mid)) != 0:
            duty += (hi - lo) / TAU
        coeff += np.exp(-1j * np.outer(np.arange(h + 1), theta)) @ (measure * force)
        energy += measure @ (force * force)
        pieces.append((theta, measure, force))
    coeff[1:] *= 2
    # Integrate the difference directly to avoid subtracting two nearly equal energies.
    tail = sum(w @ ((f - waveform(coeff, th)) ** 2) for th, w, f in pieces)
    return coeff, duty, np.sqrt(tail / energy) if energy else 0.0


def return_error(model, q):
    """Return errors in metres and m/s after one independent initial-value solve."""
    omega = model.omega
    y0 = [float(q.real.sum()), -omega * np.arange(len(q)) @ q.imag]

    def rhs(t, state):
        x, v = state
        b = model.load * np.cos(omega * t)
        return v, (b - model.elastic(x) - model.stiffness * x - model.damping * v) / model.mass

    period = TAU / omega
    result = solve_ivp(
        rhs, (0, period), y0, method="DOP853", max_step=period / 512, atol=1e-13, rtol=1e-11
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return abs(result.y[:, -1] - y0)


@dataclass(frozen=True)
class Result:
    stops: int
    h: int
    fundamental_m: float
    duty: float
    peak_N: float
    motion_difference_m: float
    reaction_difference_N: float
    force_defect_N: float
    equilibrium_N: float
    quadrature_change_N: float
    tail_ratio: float
    return_m: float
    return_m_s: float


def compare(model, orders=(1, 3, 7, 15, 31, 63)):
    """Compare two corrections from the same seed at every retained order."""
    previous = None
    for h in orders:
        if h < 1 or (previous is not None and h < len(previous)):
            raise ValueError("orders must be positive and strictly increasing")
        data = model.inputs(h)
        initial = None
        if previous is not None:
            initial = np.pad(previous, ((0, h + 1 - len(previous)), (0, 0)))
        opts = {"initial": initial, "max_err": 1e-11}
        x, r = solve_receptance(*data, **opts)
        y, s = solve_receptance(*data, krylov_order=0, **opts)
        d, reaction = refine_reaction(*data, s, force_tol=1e-9, motion_tol=1e-10)
        q = d[:, 0]
        f0, duty0, ratio0 = project(model, q)
        f, duty, ratio = project(model, q, 2)
        if max(abs(duty0 - duty), abs(ratio0 - ratio)) > 1e-9:
            raise ArithmeticError("check contact intervals and quadrature")
        z, b = model.system(h)
        peak = abs(model.elastic(waveform(q, np.arange(65536) * TAU / 65536))).max()
        yield Result(
            1 + int(model.pair),
            h,
            abs(q[1]),
            duty,
            peak,
            abs(x - y).max(),
            abs(r - s).max(),
            abs(reaction[:, 0] - f).max(),
            abs(z * q + f - b).max(),
            abs(f0 - f).max(),
            ratio,
            *return_error(model, q),
        )
        previous = x


def static_case():
    """A displacement tolerance can hide a force defect for a stiff closed gap."""
    k = 5e6
    seed = 2.0**-22
    offset = 5 * 2.0**-41
    free = np.array([[(1 + k) * seed - offset], [0.0]])
    G = np.ones((2, 1, 1))
    law = Gap([0], 0.0, k, integration="event")
    trial = np.array([[k * seed], [0.0]])
    d, r = refine_reaction(
        G, free, law, HBConfig(1, 32, "analytic"), trial, force_tol=1e-8, motion_tol=1e-9
    )
    return dict(
        motion_before_m=offset,
        force_before_N=abs(trial - k * (free - trial)).max(),
        force_after_N=abs(r - k * (free - r)).max(),
        motion_after_m=abs(d + k * d - free).max(),
    )


def cold_start(model, h):
    """Record failures without using a previous-order solution as rescue."""
    data = model.inputs(h)
    for name, order in [("direct", None), ("gmres", 0)]:
        status, amplitude = "converged", None
        try:
            x, _ = solve_receptance(*data, krylov_order=order, max_err=1e-11)
        except (RuntimeError, ArithmeticError) as exc:
            status = f"{type(exc).__name__} {exc}"
        else:
            amplitude = float(abs(x[1, 0]))
        yield dict(
            stops=1 + int(model.pair), h=h, method=name, status=status, fundamental_m=amplitude
        )


def figure(rows, path):
    from matplotlib import rc_context

    with rc_context({"svg.hashsalt": "nhp-stops", "font.family": "DejaVu Sans"}):
        _figure(rows, path)


def _figure(rows, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7), layout="constrained")
    for n, color, shape in ((1, "#006957", "o"), (2, "#aa431c", "s")):
        group = [row for row in rows if row.stops == n]
        for ax, key, title in zip(
            axes,
            ("peak_N", "tail_ratio", "return_m"),
            ("Peak reaction (N)", "Out-of-band RMS / total RMS", "One-period mismatch (m)"),
            strict=True,
        ):
            ax.plot(
                [r.h for r in group],
                [getattr(r, key) for r in group],
                marker=shape,
                color=color,
                label="One stop" if n == 1 else "Two stops",
            )
            ax.set(title=title, xscale="log", xlabel="Highest harmonic H")
            ax.set_xticks([r.h for r in group], labels=[str(r.h) for r in group])
            ax.grid(axis="y", alpha=0.25)
    for ax in axes[1:]:
        ax.set_yscale("log")
    axes[0].legend(frameon=False)
    fig.savefig(path, metadata={"Date": None})
    # Keep generated path commands readable in a text diff.
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    Path(path).write_text(
        "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n"
    )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("demo/results/stop_balance"))
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for pair in (False, True) for r in compare(Oscillator(pair))]
    trials = [row for pair in (False, True) for row in cold_start(Oscillator(pair), 7)]
    for name, values in [
        ("orders", [asdict(r) for r in rows]),
        ("closed", [static_case()]),
        ("cold", trials),
    ]:
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    figure(rows, out / "orders.svg")
    print(out)


if __name__ == "__main__":
    main()
