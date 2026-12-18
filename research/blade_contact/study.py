"""Three-dimensional friction on the TurboTopo mesh, with explicitly assumed stiffness."""

import argparse
import csv
from dataclasses import asdict, replace

import numpy as np
from scipy.optimize import minimize_scalar

from .jenkins import Law, project
from .petrov import Structure
from .turbotopo import DATA, RESULTS, assemble, inputs


def row(response, law, freq, order):
    return dict(
        omega=freq,
        H=order,
        **asdict(law),
        amplitude=response.amplitude,
        fundamental=response.fundamental,
        sliding=sum(response.slipped),
        opening=sum(response.opened > 1e-10),
        longest_open=max(response.opened),
        work=response.work,
        input_work=response.input_work,
        energy_error=response.energy_error,
        residual=response.residual,
        closure=response.closure,
        iterations=response.iterations,
    )


def frequency(structure, base):
    """Continue in frequency at constant stiffness. Use identical observation frequencies."""
    omega = np.loadtxt(DATA / "ref_sol.csv", skiprows=1, delimiter=",", usecols=2)
    for h in (1, 3):
        previous = {}
        for freq in np.sort(np.r_[omega, 5451.0]):
            section = structure.at(freq, h)
            for scale in (0.3, 1.0, 10.0):
                law = replace(base, kn=scale * base.kn, kt=scale * base.kt)
                result = section.solve(law, previous.get(scale))
                previous[scale] = result.q
                yield row(result, law, freq, h)


def preload(structure, base):
    for h in (1, 3):
        section = structure.at(5451, h)
        state = None
        for n in range(140, 19, -2):
            law = replace(base, preload=n)
            result = section.solve(law, state)
            state = result.q
            yield row(result, law, section.omega, h)


def peaks(structure, base):
    """Local maxima of the fundamental near the first resonance, checked on both sides."""
    for h in (1, 3):
        for scale in (0.3, 1.0, 10.0):
            law = replace(base, kn=scale * base.kn, kt=scale * base.kt)
            states = {}

            def point(omega):
                if omega not in states:
                    start = states[min(states, key=lambda w: abs(w - omega))].q if states else None
                    states[omega] = structure.at(omega, h).solve(law, start)
                return states[omega]

            reference = np.loadtxt(DATA / "ref_sol.csv", skiprows=1, delimiter=",", usecols=2)
            grid = np.sort(np.r_[reference, 5451.0])
            top = np.argmax([point(w).fundamental for w in grid])
            if not 0 < top < len(grid) - 1:
                raise RuntimeError("No interior peak bracket")
            # A contact switch can introduce more than one local maximum in the bracket.
            fine = np.unique(np.r_[np.linspace(grid[top - 1], grid[top + 1], 25), grid[top]])
            best = np.argmax([point(w).fundamental for w in fine])
            if not 0 < best < len(fine) - 1:
                raise RuntimeError("No interior refined peak bracket")
            peak = minimize_scalar(
                lambda w: -point(w).fundamental,
                bounds=(fine[best - 1], fine[best + 1]),
                method="bounded",
                options={"xatol": 1e-5},
            )
            w = max((peak.x, fine[best]), key=lambda freq: point(freq).fundamental)
            result = point(w)
            sides = [point(w + dw).fundamental for dw in (-0.02, 0.02)]
            if not peak.success or max(sides) >= result.fundamental:
                raise RuntimeError("Local peak check failed")
            yield dict(**row(result, law, w, h), left=sides[0], right=sides[1])


def chord(structure, base):
    """Compare two tangential updates at the same phase resolution."""
    for h in (1, 3):
        section = structure.at(5451, h)
        state = None
        for n in (70, 55, 45, 30):
            law = replace(base, preload=n, method="chord")
            result = section.solve(law, state)
            yield row(result, law, section.omega, h)
            state = result.q


def circle():
    """Independent exact work W=2π√(a²-1) for a unit-radius Coulomb disk."""
    amplitude = np.array([1.2, 1.01, 1.0001])
    exact = 2 * np.pi * np.sqrt(amplitude**2 - 1)
    q = np.zeros((len(amplitude), 3, 3))
    q[:, 1, 1] = q[:, 2, 2] = amplitude
    for method in ("return", "chord"):
        for samples in (64, 128, 256, 512, 1024, 2048, 4096):
            force, _, _, defect = project(q, Law(1, 1, 1, 1, samples, method))
            work = np.pi * amplitude * (force[:, 2, 1] - force[:, 1, 2])
            for i, a in enumerate(amplitude):
                yield dict(
                    method=method,
                    samples=samples,
                    radius=a,
                    exact=exact[i],
                    work=work[i],
                    relative_error=work[i] / exact[i] - 1,
                    closure=defect[i],
                )


def convergence(structure, base):
    """Vary one discretisation at a time at the same forcing frequency."""
    for samples, orders in [(64, (1, 2, 3, 5, 7, 9)), (128, (1, 3, 5)), (256, (1, 3))]:
        state = None
        for h in orders:
            section = structure.at(5451, h)
            if state is not None:
                state = np.pad(state, ((0, 0), (0, 0), (0, 2 * h + 1 - state.shape[2])))
            for n in (70, 55, 45, 30):
                law = replace(base, preload=n, samples=samples)
                result = section.solve(law, state)
                state = result.q
                if n == 70:
                    start = state
                yield row(result, law, section.omega, h)
            state = start


def run(name, experiment):
    RESULTS.mkdir(exist_ok=True)
    if experiment is circle:
        records = circle()
    else:
        case = inputs()
        fe, b, _, tip, _ = assemble(case, change_frame=True)
        structure = Structure(fe, b, tip, case["connectors"]["Forcing"]["amp"])
        records = experiment(structure, Law(1e6, 5e5, 70, 0.4))
    target = RESULTS / f"contact_{name}.csv"
    partial = target.with_suffix(".partial")
    with partial.open("w", newline="", encoding="utf8") as file:
        for i, data in enumerate(records):
            if i == 0:
                writer = csv.DictWriter(file, fieldnames=data)
                writer.writeheader()
            writer.writerow(data)
            file.flush()
            if i % 10 == 0 or name in ("convergence", "peaks", "chord"):
                print(name, i + 1, data["work"], flush=True)
    partial.replace(target)


if __name__ == "__main__":
    options = dict(
        frequency=frequency,
        preload=preload,
        convergence=convergence,
        peaks=peaks,
        chord=chord,
        circle=circle,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=(*options, "all"), default="all", nargs="?")
    args = parser.parse_args()
    for name, experiment in options.items():
        if args.study in (name, "all"):
            run(name, experiment)
