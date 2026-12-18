"""GT2011-46188, Fig. 9, contact contribution to the LCO energy balance."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nhp.forces import drifting_slider

RESULTS = Path(__file__).with_name("results")


def dissipation(amplitude, limit, stiffness=1e4):
    # x=A sin θ, hence ∮ T dx=π A T_cos. Higher harmonics are orthogonal.
    shear, _ = drifting_slider([0.0, 0.0, 0.0, amplitude], 0.0, stiffness, limit)
    return np.pi * amplitude * shear[2]


def main():
    RESULTS.mkdir(exist_ok=True)
    fig, (ax, error) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    a = np.linspace(0, 0.09, 451)
    rows = []
    for limit in (90, 180, 360):
        values = np.array([dissipation(x, limit) for x in a])
        exact = 4 * limit * np.maximum(a - limit / 1e4, 0)
        np.testing.assert_allclose(values, exact, atol=1e-10, rtol=0)
        (line,) = ax.plot(a, values, label=f"L={limit} N")
        ax.plot(a, 4 * limit * a, ":", c=line.get_color(), lw=1)
        error.plot(a, values - exact)
        rows.extend(zip(np.full_like(a, limit), a, values, exact, 4 * limit * a))
    ax.set(ylabel="Cycle work (N mm)", xlabel="Amplitude (mm)", title="Jenkins vs. 4LA (dotted)")
    ax.legend(frameon=False)
    error.set(
        ylabel="Work error (N mm)",
        xlabel="Amplitude (mm)",
        title="Projection minus exact loop area",
    )
    fig.savefig(RESULTS / "fig09.png", dpi=145)
    plt.close(fig)
    np.savetxt(
        RESULTS / "energy.csv",
        rows,
        header="limit,A,projection,exact,asymptotic",
        delimiter=",",
        comments="",
    )


if __name__ == "__main__":
    main()
