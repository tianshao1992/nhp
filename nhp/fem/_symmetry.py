"""Relative symmetry checks for assembled real sparse matrices."""

import numpy as np


def _small_defect(a, skew, rtol):
    if not skew.size:
        return True
    # Opposite finite entries can overflow the subtraction. Never accept inf/inf.
    if not np.isfinite(skew).all():
        return False
    scale = max(abs(a.data.min()), abs(a.data.max()))
    return np.linalg.norm(skew / scale) <= rtol * np.linalg.norm(a.data / scale)


def symmetric(a, *, rtol=1e-12):
    """Compare Frobenius norms after summing duplicates and checking finite input."""
    with np.errstate(over="ignore", under="ignore"):
        return _small_defect(a, (a - a.T).data, rtol)


def symmetric_part(a):
    """Use the original if exact, otherwise average only assembly-scale skew."""
    with np.errstate(over="ignore", under="ignore"):
        skew = (a - a.T).data
        if not skew.size:
            return a
        if not _small_defect(a, skew, 1e-12):
            raise ValueError("Expected symmetric positive definite input")
        # Avoid doubling the diagonal beyond the finite range.
        if max(abs(a.data.min()), abs(a.data.max())) > np.finfo(float).max / 2:
            half = a * 0.5
            return half + half.T
        return (a + a.T) * 0.5
