"""GT2010-23295, Eqs. (7)–(10). Synthetic 16-mass chain, not the paper's FE data."""

from math import tau
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh

from nhp import Model
from nhp.fem.matrices import FEMatrices
from nhp.tools.Results import write_csv

OUT = Path(__file__).parent / "results"
LOSS = 0.006
COUNTS = (3, 5, 8, 12, 16)
JOINTS = (0.0, 1.0e4, 1.0e6, 1.0e8, 1.0e10)


def chain():
    """16 质量链，左端固定，右端受力 / Force and interface columns form a port matrix."""
    eye = np.eye(16)
    d = eye - np.eye(16, k=-1)
    model = Model(M=eye, K=1.0e4 * d.T @ d, C=np.zeros_like(eye))
    return model, np.column_stack((eye[-1], eye[3] - eye[11]))


def reduce_model(model, ports, count):
    """质量归一化振型 / Galerkin projection of the free-interface model."""
    if not 1 <= count <= model.Nf:
        raise ValueError("Invalid number of modes")
    data = FEMatrices(M=model.M.numpy(), C=model.C.numpy(), K=model.K.numpy())
    _, basis = eigh(model.K.numpy(), model.M.numpy(), subset_by_index=[0, count - 1])
    return data.project(basis).to_model(), basis.T @ ports


def stiffness(model, frequency):
    """结构阻尼仅用于本算例的复数 FRF / Structural loss factor at positive frequencies."""
    w = tau * np.asarray(frequency)[..., None, None]
    return (1 + 1j * LOSS) * model.K.numpy() + 1j * w * model.C.numpy() - w * w * model.M.numpy()


def transfer(model, ports, frequency):
    d = stiffness(model, frequency)
    return ports.T @ np.linalg.solve(d, np.broadcast_to(ports, d.shape[:-1] + (ports.shape[1],)))


def attach(h, joint):
    """内力代替大罚刚度 / Use the interface reaction to avoid multiplying by a large k."""
    if joint == 0:
        force = np.zeros_like(h[..., 1, 0])
    else:
        force = h[..., 1, 0] / (h[..., 1, 1] + 1 / joint)
    return h[..., 0, 0] - h[..., 0, 1] * force, force


def direct(model, ports, frequency, joint):
    """独立全阶基准 / Solve the full saddle-point system for displacement and reaction."""
    d = stiffness(model, frequency)
    if joint == 0:
        x = np.linalg.solve(d, np.broadcast_to(ports[:, 0, None], d.shape[:-1] + (1,)))
        return x[..., 0] @ ports[:, 0], np.zeros(x.shape[:-2])
    n = model.Nf
    matrix = np.zeros(d.shape[:-2] + (n + 1, n + 1), complex)
    matrix[..., :n, :n] = d
    matrix[..., n, :n] = matrix[..., :n, n] = ports[:, 1]
    matrix[..., n, n] = -1 / joint
    rhs = np.zeros(matrix.shape[:-1] + (1,), complex)
    rhs[..., :n, 0] = ports[:, 0]
    x = np.linalg.solve(matrix, rhs)[..., 0]
    return x[..., :n] @ ports[:, 0], x[..., n]


def approximations(model, ports, count, frequencies):
    """参考柔度修正 / H ≈ Hr(ω) + H(ωref) − Hr(ωref)."""
    reduced, basis = reduce_model(model, ports, count)
    h = transfer(reduced, basis, frequencies)
    yield "modal", h
    for reference in (0.0, 3.0):
        residual = transfer(model, ports, reference) - transfer(reduced, basis, reference)
        yield f"ref_{reference:g}Hz", h + residual


def main():
    model, ports = chain()
    freq = np.linspace(0, 8, 1601)
    exact = {k: direct(model, ports, freq, k) for k in JOINTS}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Reference FRF correction  /  synthetic 16-mass chain")
    rows = []
    curves = []
    for ax, k in zip(axes[0], (0.0, JOINTS[-1])):
        ax.semilogy(freq, abs(exact[k][0]), "k", lw=2, label="Full model")
        ax.set(xlabel="Frequency (Hz)", ylabel="Tip |x| (m)", title=f"Interface k = {k:g} N/m")
    for count in COUNTS:
        for method, h in approximations(model, ports, count, freq):
            for k, (full, reaction) in exact.items():
                y, load = attach(h, k)
                error = 100 * (abs(y) - abs(full)) / abs(full)
                norm = np.linalg.norm(y - full) / np.linalg.norm(full)
                rows.append(
                    dict(
                        modes=count,
                        method=method,
                        k=k,
                        frf_relative_l2=norm,
                        peak_hz=freq[abs(y).argmax()],
                        full_peak_hz=freq[abs(full).argmax()],
                        peak_m=max(abs(y)),
                        full_peak_m=max(abs(full)),
                        max_pointwise_percent=max(abs(error)),
                        max_force_error_N=max(abs(load - reaction)),
                    )
                )
                if count == 5 and k in (0.0, JOINTS[-1]):
                    ax = axes[0, int(k > 0)]
                    ax.semilogy(freq, abs(y), lw=1.1, label=f"{method}, r=5")
                    curves.extend(
                        dict(
                            hz=f,
                            k=k,
                            method=method,
                            full_m=a,
                            approx_m=b,
                            relative_percent=e,
                            full_force_N=u,
                            approx_force_N=v,
                        )
                        for f, a, b, e, u, v in zip(
                            freq, abs(full), abs(y), error, abs(reaction), abs(load)
                        )
                    )
                    if k == 0:
                        axes[1, 0].semilogy(freq, abs(error), label=method)
    write_csv(OUT / "errors.csv", rows)
    write_csv(OUT / "response.csv", curves)
    axes[1, 0].set(
        xlabel="Frequency (Hz)", ylabel="Absolute relative error (%)", title="Free interface, r = 5"
    )
    axes[1, 1].set(
        xlabel="Retained modes",
        ylabel="Relative L2 error, complex FRF",
        title="Nearly welded interface, k = 1e10 N/m",
        xticks=COUNTS,
    )
    for method in ("modal", "ref_0Hz", "ref_3Hz"):
        values = [
            r["frf_relative_l2"] for r in rows if r["method"] == method and r["k"] == JOINTS[-1]
        ]
        axes[1, 1].semilogy(COUNTS, values, "o-", label=method)
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "reference_frf.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
