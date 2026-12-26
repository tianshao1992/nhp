"""小模型精确复核 / Integer checks on the stored binary64 static problem."""

from fractions import Fraction

import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse import issparse


def _integers(values):
    """Represent the full array as Python integers divided by one power of two."""
    ratios = [float(v).as_integer_ratio() for v in values.flat]
    scale = max(d for _, d in ratios)
    data = np.array([n * (scale // d) for n, d in ratios], dtype=object)
    return data.reshape(values.shape), scale


def _verify(dense, matrix, scale, floor):
    """Prove A − αI positive definite by exact congruence."""
    # Cholesky only suggests a basis. The actual check uses integer products.
    identity = np.eye(len(dense))
    lower = np.linalg.cholesky(dense - floor * identity)
    t, _ = _integers(solve_triangular(lower.T, identity))
    num, den = floor.as_integer_ratio()
    m = matrix * den
    np.fill_diagonal(m, m.diagonal() - num * scale)
    gram = t.T @ (m @ t)
    if not np.all(2 * gram.diagonal() > np.abs(gram).sum(axis=1)):
        raise ArithmeticError("Could not prove positive definiteness at the requested floor")


def _interval(m, d, f, u, floor):
    b, e = _integers(f)
    x, g = _integers(u)
    # r = b/e − (m/d) (x/g). 保留每次乘法和减法的精确整数分子。
    r = b * (d * g) - (m @ x) * e
    h = e * d * g
    lower = Fraction(b @ x, e * g) + Fraction(x @ r, g * h)
    upper = lower + Fraction(r @ r, h * h) / Fraction(floor)
    return np.nextafter(float(lower), -np.inf), np.nextafter(float(upper), np.inf)


def within_interval_goal(value, lo, hi, goal):
    """Require the relative error target at both ends of a positive interval."""
    if not 0 < lo <= hi or not np.isfinite([value, lo, hi, goal]).all():
        return False
    x, left, right, tol = (Fraction(float(v)) for v in (value, lo, hi, goal))
    return abs(x - left) <= tol * left and abs(x - right) <= tol * right


def certified_compliance(a, loads, x, floor):
    """Enclose each static self-compliance for small stored binary64 systems.

    Exact integer products cost O(n³) time and O(n²) space. 仅供小样本核验。
    Input columns are load vectors and arbitrary approximate displacements.
    """
    floor = float(floor)
    if (
        not issparse(a)
        or a.format != "csr"
        or a.ndim != 2
        or not 0 < a.shape[0] <= 512
        or a.dtype != np.float64
        or a.shape[1] != a.shape[0]
        or not a.has_canonical_format
        or not np.isfinite(a.data).all()
        or not 0 < floor < np.inf
    ):
        raise ValueError("Use a small symmetric canonical binary64 CSR and a positive floor")
    f, x = np.asarray(loads), np.asarray(x)
    if (
        f.ndim != 2
        or not f.size
        or len(f) != a.shape[0]
        or f.shape != x.shape
        or any(v.dtype != np.float64 or not np.isfinite(v).all() for v in (f, x))
    ):
        raise ValueError("Expected matching binary64 load and displacement columns")
    dense = a.toarray()
    matrix, scale = _integers(dense)
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("Expected exact symmetry")
    _verify(dense, matrix, scale, floor)
    return [_interval(matrix, scale, b, u, floor) for b, u in zip(f.T, x.T, strict=True)]
