"""高刚度弹簧链 / Separate loss of equilibrium digits from linear solver failure."""

import argparse
from fractions import Fraction
from math import isqrt, nextafter

import numpy as np
from scipy import sparse

from nhp.fem import PCG, SchurPCG, accurate_residual
from nhp.fem.schur import _factor
from nhp.tools.Results import write_csv
from research.sparse_solvers.run import record


def _root_interval(a):
    """Rational enclosure of a square root, rounded outwards."""
    scale = 10**30
    v = isqrt((a.numerator * scale**2) // a.denominator)
    return Fraction(v, scale), Fraction(v + 1, scale)


def _centered_distance2(t, h):
    """Squared distance to multiples of h after removing an arbitrary mean."""
    residues = sorted(v % h for v in t)
    n = len(residues)
    total, squares = sum(residues), sum(v * v for v in residues)
    best = squares - total**2 / n
    # A nearest choice lies in an interval of width h. Try every cut of the
    # sorted residues, shifting the prefix by one period before centering.
    for v in residues:
        total += h
        squares += h * (2 * v + h)
        best = min(best, squares - total**2 / n)
    return best


def residual_floor(k, b, q):
    """Lower bound on ||b−Ax|| / ||b|| for any binary64 x on this open chain.

    Only for the small manufactured problem, with nonzero load and exact k.
    按存储的载荷做有理数运算。下界低于容差不能证明存在合格位移。
    """
    k = Fraction(float(k))
    b, q = ([Fraction(float(v)) for v in col] for col in (b, q))
    n = len(b)
    t = [f - 1 - u / k for f, u in zip(b, q, strict=True)]
    dq = [0] + [v - u for u, v in zip(q, q[1:])] + [0]
    eta = [v - (dq[i] - dq[i + 1]) for i, v in enumerate(t)]

    def upper_norm(u):
        return _root_interval(sum(v * v for v in u))[1]

    # If any x_i is outside [1/2, 2), use ||A^-1|| = 1.
    noise = upper_norm(eta)
    outside = Fraction(1, 2) - upper_norm(q) / k - noise
    # Inside the interval, k DᵀD x lies on a grid of spacing k·2^(-53).
    # The inverse on the zero-mean subspace has norm at most alpha.
    distance = _root_interval(_centered_distance2(t, k / 2**53))[0]
    alpha = n**2 / (n**2 + 4 * k)
    inside = (distance - alpha * noise) / (1 + alpha)
    lower = min(outside, inside) / upper_norm(b)
    return nextafter(float(lower), 0.0) if lower > 0 else 0.0


def force_solution(d, k, b):
    """Retain spring forces y = k D x and scaled fluctuations z with D z = y."""
    # (D Dᵀ + I/k) y = D b. D has full row rank on an open chain.
    y = _factor(d @ d.T + sparse.eye(d.shape[0]) / k).solve(d @ b)
    z = np.r_[0.0, np.cumsum(y)]
    z -= z.mean()
    x = b.mean() + z / k
    return x, y, z


def _solve(method, a, d, k, labels, b, rtol, maxiter):
    corrections = steps = 0
    if method == "forces":
        x, y, z = force_solution(d, k, b)
        force_error = np.linalg.norm(b - (x + d.T @ y)) / np.linalg.norm(b)
        extension_error = np.linalg.norm(d @ z - y) / (np.linalg.norm(y) or 1.0)
        return x, steps, corrections, force_error, extension_error
    if method in ("direct", "refined"):
        lu = _factor(a)
        x = lu.solve(b)
        if method == "refined":
            scale = 1 / np.sqrt(a.diagonal())
            for _ in range(5):
                r = accurate_residual(a, x, b)
                if _error(r, b, scale) <= rtol:
                    break
                update = x + lu.solve(r)
                if np.array_equal(update, x):
                    break
                x = update
                corrections += 1
    else:
        solver = (
            PCG(a)
            if method == "Jacobi"
            else SchurPCG(a, labels, cache_bytes=4096 if method == "cached" else 0)
        )
        out = solver.solve(b, rtol=rtol, maxiter=maxiter)
        x = out.x
        steps = int(np.sum(out.steps))
        corrections = int(np.sum(out.restarts))
    return x, steps, corrections, None, None


def _error(r, b, scale):
    """Larger of the unscaled and diagonally scaled relative residuals."""
    return max(
        np.linalg.norm(r) / np.linalg.norm(b), np.linalg.norm(scale * r) / np.linalg.norm(scale * b)
    )


def study(powers, *, maxiter=1500, rtol=1e-8):
    """129 grounded DOFs, eight interiors, seven separators. No diagonal shifts."""
    n = 129
    d = sparse.diags([-1.0, 1.0], [0, 1], shape=(n - 1, n), format="csr")
    lap = d.T @ d
    labels = np.minimum(np.arange(n) // 16, 7)
    labels[16:-1:16] = -1
    for power in powers:
        k = 10.0**power
        a = (sparse.eye(n) + k * lap).tocsr()
        scale = 1 / np.sqrt(a.diagonal())
        for case in ("soft", "mixed"):
            q = np.zeros(n) if case == "soft" else np.random.default_rng(42).standard_normal(n)
            reference = 1 + q / k
            # Avoid forming b from a rounded displacement with nearly identical components.
            b = reference + lap @ q
            floor = residual_floor(k, b, q)
            for method in ("direct", "refined", "Jacobi", "local", "cached", "forces"):
                row = dict(
                    case=case,
                    power=power,
                    method=method,
                    residual_floor=floor,
                    steps=None,
                    corrections=None,
                    csr=None,
                    compensated=None,
                    element=None,
                    displacement=None,
                    force_error=None,
                    extension_error=None,
                    split_passed=None,
                    passed=False,
                    error=None,
                )
                try:
                    x, steps, corrections, force, extension = _solve(
                        method, a, d, k, labels, b, rtol, maxiter
                    )
                    csr = _error(b - a @ x, b, scale)
                    precise = _error(accurate_residual(a, x, b), b, scale)
                    element = _error(b - (x + d.T @ (k * (d @ x))), b, scale)
                    row.update(
                        steps=steps,
                        corrections=corrections,
                        csr=csr,
                        compensated=precise,
                        element=element,
                        displacement=np.linalg.norm(x - reference) / np.linalg.norm(reference),
                        force_error=force,
                        extension_error=extension,
                        split_passed=None if force is None else bool(max(force, extension) <= rtol),
                        passed=bool(max(precise, element) <= rtol),
                    )
                except (ArithmeticError, np.linalg.LinAlgError) as exc:
                    row["error"] = str(exc)
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--powers", nargs="+", type=int, choices=range(15), default=list(range(15)))
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--maxiter", type=int, default=1500)
    args = parser.parse_args()
    if not 0 < args.rtol < 1 or args.maxiter < 1:
        parser.error("Choose a positive iteration budget and 0 < rtol < 1")
    with record("spring-balance", vars(args)) as folder:
        rows = list(study(**vars(args)))
        write_csv(folder / "balance.csv", rows)
        for case in ("soft", "mixed"):
            group = [r for r in rows if r["case"] == case]
            print(case, "single-vector checks", sum(r["passed"] for r in group), "/", len(group))


if __name__ == "__main__":
    main()
