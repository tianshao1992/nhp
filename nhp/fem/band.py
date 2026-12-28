"""窄频带动态凝聚 / Repeated solves of a fixed, mass-normalized complex pencil."""

from dataclasses import dataclass
from numbers import Integral
from warnings import catch_warnings, simplefilter

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve


def _frequencies(hz):
    # Match the complex128 pencil before forming (2πf)². Near resonance
    # even a tiny shift error is amplified by the inverse loss factor.
    values = np.asarray(hz)
    if values.dtype.kind not in "iuf":
        raise ValueError("Expected real frequencies in Hz")
    return values.astype(float, copy=False)


@dataclass(frozen=True)
class BandResult:
    response: np.ndarray  # [frequency, output]
    residual: np.ndarray  # high-block remainder divided by the load norm
    state: np.ndarray | None  # reconstructed coordinates, only if explicitly requested


class CondensedBand:
    """Condense the off-resonant block of (D − ω² I)x = f around one real shift.

    Keep *all* coordinates that can resonate in the interval. D, f and the
    observation must be independent of frequency. This is a local approximation,
    so reject unresolved points instead of extrapolating or returning a poor fit.
    """

    def __init__(self, dynamic, drive, output, keep, band, *, degree=6):
        d = np.asarray(dynamic, complex)
        f = np.asarray(drive, complex)
        c = np.asarray(output, complex)
        keep = np.asarray(keep)
        if (
            f.ndim != 1
            or d.shape != (len(f), len(f))
            or c.ndim != 2
            or c.shape[1] != len(f)
            or not len(c)
            or not all(np.isfinite(a).all() for a in (d, f, c))
            or not 0 < np.linalg.norm(f) < np.inf
        ):
            raise ValueError("Expected a finite pencil, nonzero drive and observation rows")
        if (
            keep.ndim != 1
            or keep.dtype.kind not in "iu"
            or not 0 < len(keep) < len(f)
            or keep.min() < 0
            or keep.max() >= len(f)
            or len(np.unique(keep)) != len(keep)
        ):
            raise ValueError("Retain a nonempty proper subset of distinct coordinates")
        if not isinstance(degree, Integral) or isinstance(degree, bool) or degree < 0:
            raise ValueError("Expected a nonnegative expansion degree")
        bounds = _frequencies(band)
        if bounds.shape != (2,) or not 0 <= bounds[0] < bounds[1] < np.inf:
            raise ValueError("Expected an increasing pair of nonnegative frequencies in Hz")
        self.band = tuple(bounds)
        with np.errstate(over="ignore", under="ignore"):
            lo, hi = (2 * np.pi * bounds) ** 2
            self.radius = (hi - lo) / 2 if np.isfinite(hi) else np.inf
        if not 0 < self.radius < np.inf:
            raise ValueError("Band must span distinct finite squared angular frequencies")
        self.center = lo / 2 + hi / 2
        self.norm = np.linalg.norm(f)
        self.low = keep.copy()
        high = self.high = np.setdiff1d(np.arange(len(f)), keep)
        h = d[np.ix_(high, high)].copy()
        h.flat[:: len(h) + 1] -= self.center
        with catch_warnings():
            simplefilter("error", LinAlgWarning)
            try:
                lu = lu_factor(h)
            except LinAlgWarning as exc:
                raise np.linalg.LinAlgError("Singular eliminated block at band center") from exc

        # w = [1, x_keep].  x_high = sum_j t^j X_j w.
        rhs = np.column_stack((f[high], -d[np.ix_(high, keep)]))
        self.moments = []
        for _ in range(degree + 1):
            x = lu_solve(lu, rhs)
            self.moments.append(x)
            rhs = self.radius * x
        # 上部表示保留方程的负残差，底部同时恢复所有测点。
        coupling = np.vstack((-d[np.ix_(keep, high)], c[:, high]))
        blocks = coupling @ np.stack(self.moments)
        m = len(keep)
        blocks[0, :m, 0] += f[keep]
        blocks[0, :m, 1:] -= d[np.ix_(keep, keep)]
        blocks[0, m:, 1:] += c[:, keep]
        self.polynomial = blocks
        if not np.isfinite(blocks).all():
            raise ArithmeticError("Nonfinite condensation. Narrow the band or retain more modes.")

    def solve(self, hz, *, tol=1e-8, recover=False):
        """Evaluate response and remainder at the requested frequencies, in Hz.

        In exact arithmetic the low residual vanishes and the high residual is
        radius * t**(degree+1) * X_degree @ w. Use recover=True to test roundoff
        by substituting the reconstructed states into the original pencil.
        """
        hz = _frequencies(hz)
        if (
            hz.ndim != 1
            or not hz.size
            or not np.all((hz >= self.band[0]) & (hz <= self.band[1]))
            or not 0 < tol < 1
        ):
            raise ValueError("Expected in-band frequencies and 0 < tol < 1")
        m = len(self.low)
        shift = (2 * np.pi * hz) ** 2
        t = (shift - self.center) / self.radius
        powers = np.vander(t, len(self.moments), increasing=True)
        p = self.polynomial
        blocks = (powers @ p.reshape(len(p), -1)).reshape(len(hz), *p.shape[1:])
        lhs = -blocks[:, :m, 1:]
        diag = np.arange(m)
        lhs[:, diag, diag] -= shift[:, None]
        low = np.linalg.solve(lhs, blocks[:, :m, :1])[:, :, 0]
        w = np.column_stack((np.ones(len(hz)), low))
        y = (blocks[:, m:] @ w[:, :, None])[:, :, 0]
        tail = w @ self.moments[-1].T
        err = np.linalg.norm(tail, axis=1) * (self.radius / self.norm) * abs(t) ** len(self.moments)
        if not np.isfinite(y).all() or not np.all(err <= tol):
            raise ArithmeticError(
                f"Band residual {err.max():g}. Narrow the band or raise the order."
            )
        state = None
        if recover:
            state = np.empty((len(hz), m + len(self.high)), complex)
            state[:, self.low] = low
            for x in reversed(self.moments[:-1]):
                tail = t[:, None] * tail + w @ x.T
            state[:, self.high] = tail
        return BandResult(y, err, state)
