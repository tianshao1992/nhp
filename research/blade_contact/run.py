"""交叉检查三维叶根接触 / python -m research.blade_contact.run --download"""

import argparse

import numpy as np

from .dlft import DLFT, sweep
from .turbotopo import DATA, RESULTS, assemble, inputs


def check_path(fe, b, tip, case, omega, baseline):
    """Vary the start path and the number of passes over the friction history."""
    model = DLFT(fe, b, tip, case)
    state = None
    for w in np.r_[5430.0, np.arange(5449.3, 5452.25, 0.5), omega[24]]:
        state, value, _, error, opened = model.solve(w, state)
    print(f"Coarse path at {w:.6f}: A={value:.9f}, residual={error:.3g}, opened={opened}")

    # With 0.05 rad/s subdivision this additional point falls between CSV rows 26 and 27.
    intervals = int(np.ceil((omega[27] - omega[26]) / 0.05))
    target = np.linspace(omega[26], omega[27], intervals + 1)[7]
    seed = None
    for w in np.arange(5449.3, 5453.85, 0.1):
        seed = model.solve(w, seed)[0]
    for passes in (3, 6, 12):
        probe = DLFT(fe, b, tip, case, passes=passes)
        try:
            _, value, _, error, opened = probe.solve(target, seed)
        except RuntimeError as exc:
            print(f"{passes} passes: {exc}")
        else:
            print(f"{passes} passes at {target:.8f}: A={value:.9f}, residual={error:.3g}")
    refined, _, err, opened = sweep(DLFT(fe, b, tip, case, passes=6), omega, step=0.05)
    print(
        f"6 passes / 0.05, max difference vs baseline {max(abs(refined / baseline - 1)):.6%}, "
        f"max residual {max(err):.3g}, max opened pairs {int(max(opened))}"
    )


def run(download=False, check=False):
    case = inputs(download)
    fe, b, v, tip, xyz = assemble(case)
    stick_model = fe.project(v).to_model()
    hz = stick_model.natural_frequencies()[0]
    print(f"{len(b) // 3} pairs, {len(v)} -> {stick_model.Nf} DOFs tied, f1={hz:.6f} Hz")
    omega, ref = np.loadtxt(DATA / "ref_sol.csv", skiprows=1, delimiter=",", usecols=(2, 3)).T
    model = DLFT(fe, b, tip, case)
    dc, tied, err, opened = sweep(model, omega)
    ac, _, ac_err, ac_open = sweep(DLFT(fe, b, tip, case, dc=False), omega)
    _, b2, _, _, _ = assemble(case, change_frame=True)
    other, _, alt_err, alt_open = sweep(DLFT(fe, b2, tip, case), omega)

    # Independent check of the Lagrange multiplier solve by exact DOF elimination.
    k, c, m = (a.numpy() for a in (stick_model.K, stick_model.C, stick_model.M))
    for i in [0, ref.argmax(), len(ref) - 1]:
        w = omega[i]
        x = np.linalg.solve(k - w**2 * m + 1j * w * c, v.T @ model.f)
        np.testing.assert_allclose(abs(v[tip] @ x), tied[i], rtol=1e-7)

    for name, result in [("DC + H1", dc), ("H1", ac), ("Frame change", other), ("Tied", tied)]:
        print(
            f"{name:14} A({omega[ref.argmax()]:.6f})={result[ref.argmax()]:.9f}, "
            f"max relative difference vs CSV={max(abs(result / ref - 1)):.6%}"
        )
    print(f"DC + H1 max residual {max(err):.3g}, max opened pairs {int(max(opened))}")
    np.savetxt(
        RESULTS / "frf.csv",
        np.column_stack(
            [omega, ref, dc, ac, other, tied, err, ac_err, alt_err, opened, ac_open, alt_open]
        ),
        header="omega,reference,dc_h1,h1,changed_frame,tied,residual_dc,residual_h1,"
        "residual_frame,opened_dc,opened_h1,opened_frame",
        comments="",
        delimiter=",",
    )
    from .plot import compare

    compare(xyz, omega, ref, dc, ac, tied)
    if check:
        check_path(fe, b, tip, case, omega, dc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch missing public inputs")
    parser.add_argument(
        "--check-path", action="store_true", help="also probe step and memory effects"
    )
    args = parser.parse_args()
    run(args.download, args.check_path)
