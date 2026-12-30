"""Two fixed ends, three policies for changing pairs of loads."""

import argparse

import numpy as np
from scipy import sparse
from scipy.linalg import norm

from nhp.fem import PCG, accurate_residual, block_pcg


def bar(n):
    """n internal nodes with unit spring stiffness. Known unit-load solutions."""
    if type(n) is not int or n < 6:
        raise ValueError("Expected at least six internal nodes")
    a = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    j = np.arange(1, n + 1)[:, None]
    k = np.array([1, n, 2, n - 1])
    loads = (j == k).astype(float)
    solutions = np.minimum(j, k) * ((n + 1 - np.maximum(j, k)) / (n + 1))
    return a, loads, solutions


def cases(n):
    a, loads, solutions = bar(n)
    b, x = loads[:, :2], solutions[:, :2]
    c = np.array([[1.0, 0.02], [0.0, 1.0]])
    yield "span", a, b, x, b @ c
    new = b.copy()
    new[-2, 1] += 0.02
    yield "local", a, b, x, new
    # The old loads are symmetric. Their new component is antisymmetric
    # and is a single vibration mode of the chain with a unit diagonal mass.
    transform = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    b, x = loads @ transform, solutions @ transform
    mode = np.sin(2 * np.pi * np.arange(1, n + 1) / (n + 1))
    new = b.copy()
    new[:, 1] += 0.02 * mode / norm(mode)
    yield "mode", a, b, x, new


def compare(n, *, cuda=False):
    for key, a, old, x, b in cases(n):
        solver = PCG(a, cuda=cuda)
        # Both reference loads have the same norm and are orthogonal.
        fit = x @ np.linalg.lstsq(old, b, rcond=None)[0]
        settings = [("cold", {}), ("warm", {"x0": fit}), ("reuse", {"reuse": (old, x)})]
        for policy, opts in settings:
            ans = block_pcg(solver, b, rtol=1e-8, maxiter=4 * n, **opts)
            r = accurate_residual(a, ans.x, b)
            worst = max(norm(r[:, j]) / norm(b[:, j]) for j in (0, 1))
            # The diagonal is constant, so both relative norms coincide.
            if not (ans.converged and worst <= 1e-8):
                raise ArithmeticError(f"Failed equilibrium for {key}, {policy}")
            yield key, policy, ans.steps, worst


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=120)
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    print("case policy steps checked_relative")
    for row in compare(args.size, cuda=args.cuda):
        print(*row)


if __name__ == "__main__":
    main()
