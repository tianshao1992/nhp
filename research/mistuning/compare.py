"""对照逐频求解与极点展开 / Separated setup and sweep timings with complex errors."""

import argparse
from time import perf_counter

import numpy as np

from nhp.fem.mistuning import sweep
from research.mistuning import rotor67, wheel
from research.mistuning.reduction import reduce


def compare(system, hz, loss, *, repeats=5):
    """Include the eigendecomposition in every timed sweep. Alternate method order."""
    times = {True: [], False: []}
    for j in range(repeats + 1):
        for flag in (True, False) if j % 2 else (False, True):
            start = perf_counter()
            u = sweep(*system, hz, loss, direct=flag)
            elapsed = perf_counter() - start
            if j:
                times[flag].append(elapsed)
            if flag:
                direct = u
            else:
                fast = u
        error = np.linalg.norm(direct - fast) / np.linalg.norm(direct)
        if not error < 1e-7:
            raise ArithmeticError(f"Different responses: {error}")
    for flag, values in times.items():
        print(
            "direct" if flag else "poles",
            "seconds [min, median, max]",
            np.percentile(values, [0, 50, 100]),
        )
    print(
        f"relative complex L2 {error:.3g}, median speedup {np.median(times[True]) / np.median(times[False]):.2f}x"
    )


def band(freq, center, coupling=0.01, eo=2):
    """Unit modal masses, local stiffness from measured Hz. Coupling and load are hypotheses."""
    count = len(freq)
    eye = np.eye(count)
    laplacian = 2 * eye - np.roll(eye, 1, axis=0) - np.roll(eye, -1, axis=0)
    stiffness = np.diag((2 * np.pi * freq) ** 2) + coupling * (2 * np.pi * center) ** 2 * laplacian
    return stiffness, np.exp(-2j * np.pi * eo * np.arange(count) / count), eye


def peak(hz, y):
    a = np.abs(y)
    j, b = np.unravel_index(a.argmax(), a.shape)
    if j == 0 or j == len(hz) - 1:
        raise ValueError("Maximum is on the boundary, increase the sweep interval")
    return hz[j], b + 1, a[j, b], a[j, b] / a[j].mean()


def measured():
    machine, manual = wheel.read()
    print("band, method, Hz, blade, peak/tuned, peak/mean at peak")
    for j, (m, h) in enumerate(zip(machine.T, manual.T, strict=True), start=1):
        center = m.mean()
        hz = np.linspace(0.89, 1.11, 2201) * center
        ref = sweep(*band(np.full_like(m, center), center), hz, 0.01)
        for label, freq in (("machine", m), ("manual", h)):
            f, b, a, ratio = peak(hz, sweep(*band(freq, center), hz, 0.01))
            print(j, label, f, b, a / abs(ref).max(), ratio)
    compare(band(machine[:, 0], machine[:, 0].mean()), np.linspace(3700, 4500, 801), 0.01)


def rotor(solver, all_bases):
    start = perf_counter()
    model, d = rotor67.sector()
    print("Mesh, load and assembly [s]", perf_counter() - start)
    choices = {"enriched": {}}
    if all_bases:
        choices.update(plain={"enrich": 0}, modes={"modes": 24}, extended={"steps": 4})
    for label, options in choices.items():
        start = perf_counter()
        b, _ = reduce(model, len(d), solver=solver, **options)
        print(label, "order", b.lam.size, "basis and projection [s]", perf_counter() - start)
        hz = np.linspace(338, 410, 3601)
        for scale in (0.0, 0.5, 1.0, 1.5):
            setup = b.system(scale * d, 2)
            f, blade, amp, ratio = peak(hz, sweep(*setup, hz, 0.01))
            print(scale, f, blade if scale else "all", amp * 1e6, ratio)
        if label == "enriched":
            compare(b.system(d, 2), np.linspace(350, 400, 201), 0.01)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("wheel", "rotor67"))
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--all-bases", action="store_true")
    args = parser.parse_args()
    if args.case == "wheel":
        measured()
    else:
        rotor(args.solver, args.all_bases)
