"""Weakly anchored thermal ring. Separate rounded updates from sparse products."""

import argparse

import numpy as np
from scipy import sparse
from scipy.linalg import norm

from nhp.fem import accurate_residual, compensated_add


def ring(n):
    """Two manufactured forcings. Only even nodes have a weak sink."""
    if type(n) is not int or n < 4 or n % 4:
        raise ValueError("Expected a positive multiple of four")
    g, t = 2.0**-37, 2.0**-56
    diagonal = np.full(n, 2.0)
    diagonal[::2] += g
    a = sparse.diags(
        [-1.0, -1.0, diagonal, -1.0, -1.0], [1 - n, -1, 0, 1, n - 1], shape=(n, n), format="csr"
    )
    base = np.ones((n, 2))
    delta = np.tile([[0.0, 0.0], [t, t], [0.0, 0.0], [t, -t]], (n // 4, 1))
    # Integer stencil, prior to rounding the state. Every load is dyadic.
    load = np.tile([[g - 2 * t, g], [2 * t, 2 * t], [g - 2 * t, g], [2 * t, -2 * t]], (n // 4, 1))
    return a, base, delta, load


def compare(n, *, device="cpu"):
    from nhp.fem.warp_compensated import CompensatedCSR

    a, x, delta, b = ring(n)
    h, low = compensated_add(x, np.zeros_like(x), delta)
    if (
        not np.array_equal(x + delta, x)
        or not np.array_equal(h, x)
        or not np.array_equal(low, delta)
    ):
        raise ArithmeticError("The chosen perturbation must round away in ordinary addition")
    op = CompensatedCSR(a, device=device)
    norms = np.array([norm(f) for f in b.T])
    results = []
    for name, state in (("rounded", None), ("retained", low)):
        top, rest = op.apply(h, state)
        host = accurate_residual(a, h, b, low=state)
        # Compare to an independent host sum. Reconstruct b - (top + rest)
        # without a premature addition of the two action components.
        residual = (b - top) - rest
        for j, ref in enumerate(host.T):
            r = norm(residual[:, j]) / norms[j]
            check = norm(ref) / norms[j]
            if not np.array_equal(residual[:, j], ref) or not np.isfinite(r + check):
                raise ArithmeticError("Product or independent check disagrees")
            if (state is None and check <= 1e-6) or (state is not None and check != 0.0):
                raise ArithmeticError("Unexpected update sensitivity")
            results.append((name, j, r, check))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=4096)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    table = compare(args.size, device=args.device)
    print("n device state column relative independent")
    for row in table:
        print(args.size, args.device, *row)


if __name__ == "__main__":
    main()
