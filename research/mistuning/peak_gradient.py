"""逐叶峰值灵敏度 / Analytic, autograd, and re-optimized finite differences."""

import argparse
from itertools import combinations
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import brentq

from nhp.fem.mistuning import blade_peak
from research.mistuning import arrangement, reduction, rotating


def autograd_peak(basis, feedback, delta, blade, hz):
    """Evaluate the stationarity equations in PyTorch, without differentiating a search."""
    n, k = basis.lam.shape
    d = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
    f = torch.tensor(hz, dtype=torch.float64, requires_grad=True)
    # U_{jn} maps wave n into physical sector j. No material derivative of the basis.
    u = torch.fft.fft(torch.eye(n, dtype=torch.float64), norm="ortho")
    u = u.repeat_interleave(k, dim=1)
    coupling = u.mH @ (d[:, None] * u)
    stiffness = coupling * torch.as_tensor(basis.blade)
    stiffness = stiffness + torch.diag(torch.as_tensor(basis.lam.ravel()))
    z = (1 + 1j * arrangement.LOSS) * stiffness + torch.as_tensor(feedback)
    z = z - (2 * torch.pi * f) ** 2 * torch.eye(n * k, dtype=torch.float64)
    force = torch.zeros((n, k), dtype=torch.complex128)
    force[arrangement.EO % n] = n**0.5 * torch.as_tensor(basis.drive[arrangement.EO % n])
    q = torch.linalg.solve(z, force.ravel())
    amplitude = abs((u[blade] * torch.as_tensor(basis.tip.ravel())) @ q)
    slope, da = torch.autograd.grad(amplitude, (f, d), create_graph=True)
    curvature, mixed = torch.autograd.grad(slope, (f, d))
    if not curvature < 0 or not abs(slope / curvature) < 1e-8:
        raise ArithmeticError("The fixed-frequency response is not at a smooth peak")
    return (-mixed / curvature).numpy(), da.detach().numpy()


def compare(basis, matrix, delta, blade, bracket, *, repeats=3, step=1e-6):
    """All methods share the initial peak. FD re-optimizes every perturbed system."""

    def peak(d):
        return blade_peak(
            basis, d, arrangement.EO, arrangement.LOSS, blade, bracket, feedback=matrix
        )

    ref = peak(delta)
    print("Peak Hz, blade, µm", ref.hz, blade + 1, 1e6 * ref.amplitude)

    def analytic():
        p = blade_peak(
            basis, delta, arrangement.EO, arrangement.LOSS, blade, ref.hz, feedback=matrix
        )
        return p.dhz, p.damplitude

    def autograd():
        return autograd_peak(basis, matrix, delta, blade, ref.hz)

    def difference():
        rows = []
        for unit in np.eye(len(delta)):
            lo, hi = (peak(delta + sign * step * unit) for sign in (-1, 1))
            rows.append([hi.hz - lo.hz, hi.amplitude - lo.amplitude])
        return np.array(rows).T / (2 * step)

    times = {method: [] for method in (analytic, autograd, difference)}
    for i in range(repeats + 1):
        for method in list(times)[:: 1 if i % 2 == 0 else -1]:
            start = perf_counter()
            derivatives = method()
            elapsed = perf_counter() - start
            if i:
                times[method].append(elapsed)
            errors = [
                np.linalg.norm(x - y) / np.linalg.norm(y)
                for x, y in zip(derivatives, (ref.dhz, ref.damplitude), strict=True)
            ]
            print(i, method.__name__, elapsed, "gradient differences", *errors, flush=True)
            if not max(errors) < 1e-5:
                raise ArithmeticError("Inconsistent local sensitivities")
    for method, t in times.items():
        print(method.__name__, np.percentile(t, [0, 50, 100]))
    print("Hz per 1%", 0.01 * ref.dhz)
    print("µm per 1%", 1e4 * ref.damplitude)
    return ref


def pole_check(system, matrix, *, with_frequency=False):
    """Recheck all grid-visible maxima and endpoints with the full projected pencil."""
    k, force, output = system
    poles, v = np.linalg.eig((1 + 1j * arrangement.LOSS) * k + matrix)
    if np.linalg.cond(v) > 1e6:
        raise ArithmeticError("Ill-conditioned modal matrix")
    residue = (output @ v) * np.linalg.solve(v, force)
    hz = np.linspace(*arrangement.BAND, 5001)
    amp = abs((1 / (poles - (2 * np.pi * hz[:, None]) ** 2)) @ residue.T)
    candidates = np.argwhere((amp[1:-1] >= amp[:-2]) & (amp[1:-1] >= amp[2:]))
    peaks = [(amp[i].max(), amp[i].argmax(), hz[i]) for i in (0, -1)]
    for i, j in candidates:

        def value(f):
            r = 1 / (poles - (2 * np.pi * f) ** 2)
            y = residue[j] @ r
            yf = 8 * np.pi**2 * f * (residue[j] @ r**2)
            return abs(y), (y.conj() * yf).real

        f = brentq(lambda f: value(f)[1], hz[i], hz[i + 2])
        peaks.append((value(f)[0], j, f))
    best = max(peaks)
    return (best if with_frequency else best[:2]), len(candidates)


def exchanges(delta):
    """Distinct two-position swaps. Return zero-based labels and aligned patterns."""
    pairs = np.array(
        [(i, j) for i, j in combinations(range(len(delta)), 2) if delta[i] != delta[j]],
        dtype=int,
    ).reshape(-1, 2)
    patterns = np.tile(delta, (len(pairs), 1))
    for row, (j, k) in zip(patterns, pairs, strict=True):
        row[[j, k]] = row[[k, j]]
    return pairs, patterns


def swaps(basis, matrix, delta, ref, blade, *, fraction=1.0, check=False):
    """Compare a smooth, single-blade prediction with the recomputed blade envelope."""
    if not 0 < fraction <= 1:
        raise ValueError("Expected a swap fraction in (0,1]")
    pairs, patterns = exchanges(delta)
    if not len(pairs):
        raise ValueError("At least two different deviations are required")
    change = fraction * (patterns - delta)
    predicted = ref.amplitude + change @ ref.damplitude
    hz = np.linspace(*arrangement.BAND, 2501)
    keep = np.arange(0, basis.lam.size, basis.lam.shape[1])
    actual = np.empty(len(pairs))
    control = np.empty(len(pairs), int)
    count, largest = 0, 0.0
    for i, pattern in enumerate(delta + change):
        system = basis.system(pattern, arrangement.EO)
        response = arrangement.condensed(system, matrix, keep, hz).response
        peaks = []
        for j in np.argsort(abs(response).max(0))[-2:]:
            ix = abs(response[:, j]).argmax()
            if not 0 < ix < len(hz) - 1:
                raise ArithmeticError("Peak on a band boundary")
            p = blade_peak(
                basis,
                pattern,
                arrangement.EO,
                arrangement.LOSS,
                j,
                (hz[ix - 1], hz[ix + 1]),
                feedback=matrix,
            )
            peaks.append((p.amplitude, j))
        actual[i], control[i] = max(peaks)
        if check:
            (amplitude, j), cuts = pole_check(system, matrix)
            count += cuts
            largest = max(largest, abs(amplitude - actual[i]))
            if j != control[i] or not np.isclose(amplitude, actual[i], rtol=1e-7, atol=0.0):
                raise ArithmeticError(f"Recheck swap {pairs[i] + 1}")
    if check:
        print("Rechecked maxima", count, "largest difference [µm]", 1e6 * largest)
    for i in (predicted.argmin(), actual.argmin()):
        print(
            "swap",
            pairs[i] + 1,
            "predicted, selected µm",
            1e6 * predicted[i],
            1e6 * actual[i],
            "blade",
            control[i] + 1,
        )
    print(
        "fraction",
        fraction,
        "changed controlling blade",
        np.sum(control != blade),
        "wrong sign",
        np.sum((predicted - ref.amplitude) * (actual - ref.amplitude) < 0),
        "RMS µm",
        1e6 * np.sqrt(np.mean((predicted - actual) ** 2)),
    )
    return pairs, predicted, actual, control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--swaps", action="store_true")
    parser.add_argument("--check", action="store_true", help="Cross-check all swaps via poles")
    args = parser.parse_args()
    part, delta, feedback = rotating.prepare(args.solver, mapped=True)
    basis, v = reduction.reduce(part, len(delta), solver=args.solver, steps=4)
    matrix = feedback.project(part, v)
    blade = 9
    ref = compare(basis, matrix, delta, blade, (517.76, 518.76), repeats=5)
    if args.swaps or args.check:
        for fraction in (0.01, 0.1, 1.0):
            swaps(basis, matrix, delta, ref, blade, fraction=fraction, check=args.check)


if __name__ == "__main__":
    main()
