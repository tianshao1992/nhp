"""Fixed-interface corrections on a grounded chain, without external inputs.

Run python -m research.cuda_fem.correction_order. All outputs use SI units.
"""

import numpy as np
from scipy.sparse import diags

from nhp.fem import FEMatrices, craig_bampton


def chain(n=96):
    """Two retained end masses, 1 N/m links and grounded end conditions."""
    k = diags([-1.0, 2.2, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    m = diags(np.linspace(0.9, 1.1, n), format="csr")
    return FEMatrices(M=m, K=k), [n - 1, 0]


def dependent(perturbation=0.0, weak=1.0):
    """Three ports, two nearly coincident directions and a separate weak port."""
    k = np.diag(np.r_[np.full(3, 30.0), np.arange(1.0, 14.0)])
    k[0, 5:10] = 0.3
    k[1, 5:10] = 0.3
    k[1, 10] = perturbation
    k[2, 11:] = weak
    k[3:, :3] = k[:3, 3:].T
    return FEMatrices(M=np.eye(len(k)), K=k)


def compare(orders=(0, 1, 2, 3, 4, 5, 6), omega=(0.1, 0.3, 0.45, 0.65)):
    """Recompute full equilibrium separately from projected equilibrium."""
    fe, b = chain()
    n = fe.K.shape[0]
    f = np.zeros(n)
    f[b] = [1.0, 0.2]
    systems = []
    norm = np.linalg.norm
    for w in omega:
        z = fe.K - w**2 * fe.M
        reference = np.linalg.solve(z.toarray(), f)
        if norm(z @ reference - f) > 1e-10 * norm(f):
            raise ArithmeticError("Check the direct reference")
        systems.append((w, z, reference))
    for order in orders:
        v, _, stats = craig_bampton(fe, b, 4, correction_order=order, max_basis_bytes=128 * 1024)
        for w, z, reference in systems:
            reduced = v.T @ (z @ v)
            load = v.T @ f
            q = np.linalg.solve(reduced, load)
            x = v @ q
            yield dict(
                order=order,
                omega=w,
                columns=v.shape[1],
                bytes=stats["basis_bytes"],
                port=norm(x[b] - reference[b]) / norm(reference[b]),
                displacement=norm(x - reference) / norm(reference),
                balance=norm(z @ x - f) / norm(f),
                projected=norm(reduced @ q - load) / norm(load),
            )


def draw(rows, path):
    """Plot the two diagnostics at fixed frequencies with optional Matplotlib."""
    from io import StringIO

    from matplotlib import rc_context
    from matplotlib.figure import Figure

    with rc_context({"svg.hashsalt": "nhp-cb", "svg.fonttype": "none", "font.size": 10}):
        fig = Figure(figsize=(9.2, 3.8), layout="constrained")
        for ax, w in zip(fig.subplots(1, 2), (0.3, 0.65), strict=True):
            points = [r for r in rows if r["omega"] == w]
            for key, name, style, color in [
                ("port", "Port error", "o-", "#18618b"),
                ("balance", "Full residual", "s--", "#a94424"),
            ]:
                ax.semilogy(
                    [r["order"] for r in points],
                    [r[key] for r in points],
                    style,
                    label=name,
                    color=color,
                )
            ax.set(xlabel="Correction order", ylabel="Relative 2-norm", title=f"{w} rad/s")
            ax.legend(frameon=False)
            ax.grid(alpha=0.25)
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={"Date": None})
        lines = [line.rstrip() for line in svg.getvalue().splitlines()]
        path.write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="Optional SVG output path")
    options = parser.parse_args()
    results = list(compare())
    print("order  rad/s  columns  V_bytes  port_error    field_error   balance       projected")
    for row in results:
        print(
            "{order:5d}  {omega:5.2f}  {columns:7d}  {bytes:7d}  {port:12.5e}  "
            "{displacement:12.5e}  {balance:12.5e}  {projected:12.5e}".format(**row)
        )
    if options.figure:
        draw(results, options.figure)
