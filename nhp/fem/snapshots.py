"""残差选频 / Minimum-residual interpolation of a fixed complex pencil (A − s M) x = f."""

from numbers import Integral

import numpy as np


class SnapshotSpace:
    """Compress [f, A X, M X] by incremental QR, without forming normal equations.

    The anchor solves X may be inexact. Always supply actual products A x and
    M x, never substitute f for an assumed exact solve. Keep f, A and M fixed.
    This estimates the residual at requested shifts, not the error in x.
    """

    def __init__(self, load, capacity):
        f = np.asarray(load, complex)
        if f.ndim != 1 or not np.isfinite(f).all() or not 0 < np.linalg.norm(f) < np.inf:
            raise ValueError("Expected a finite nonzero load vector")
        if not isinstance(capacity, Integral) or isinstance(capacity, bool) or capacity < 1:
            raise ValueError("Expected positive integer snapshot capacity")
        self.scale = np.linalg.norm(f)
        # Exact binary rescaling avoids rounding Ax and Mx differently before subtraction.
        self.unit = np.ldexp(1.0, np.frexp(self.scale)[1] - 1)
        self.rhs = self.scale / self.unit
        self.capacity = min(capacity, len(f))
        self.size = 0
        self.rank = 1
        rows = min(len(f), 1 + 2 * self.capacity)
        self.q = np.empty((len(f), rows), complex, order="F")
        self.q[:, 0] = f / self.scale
        self.a = np.zeros((rows, self.capacity), complex)
        self.m = np.zeros_like(self.a)
        self.discarded = np.zeros((2, self.capacity))

    def _project(self, column):
        """两遍正交化 / Rank may grow by zero, one or two per snapshot."""
        v = column / self.unit
        norm = np.linalg.norm(v)
        q = self.q[:, : self.rank]
        out = np.zeros(self.q.shape[1], complex)
        for _ in range(2):
            c = (v.conj() @ q).conj()
            v -= q @ c
            out[: self.rank] += c
        length = np.linalg.norm(v)
        if self.rank < len(out) and length > 10 * np.finfo(float).eps * norm:
            self.q[:, self.rank] = v / length
            out[self.rank] = length
            self.rank += 1
            length = 0.0
        return out, length

    def append(self, ax, mx):
        """Append paired products for one and the same physical displacement."""
        if self.size == self.capacity:
            raise ValueError("Snapshot capacity exhausted")
        pair = np.asarray(ax, complex), np.asarray(mx, complex)
        for v in pair:
            if v.shape != (len(self.q),) or not np.isfinite(v).all():
                raise ValueError("Expected two finite vectors matching the load")
        for i, (block, v) in enumerate(zip((self.a, self.m), pair, strict=True)):
            block[:, self.size], self.discarded[i, self.size] = self._project(v)
        self.size += 1

    def fit(self, shifts, *, projection=None):
        """Return coefficients and residual estimates including discarded QR directions.

        Optional rows B = W Q add ||B r_small||² to the fit objective.
        Always return the original unweighted residual estimate.
        The extra term bounds truncation in exact arithmetic, not cancellation
        in the full operator. Re-evaluate physical equilibrium independently.
        """
        shifts = np.asarray(shifts, complex)
        if shifts.ndim != 1 or not len(shifts) or not np.isfinite(shifts).all() or not self.size:
            raise ValueError("Expected finite shifts and at least one snapshot")
        f = np.zeros(self.rank, complex)
        f[0] = self.rhs
        c = np.empty((self.size, len(shifts)), complex)
        r = np.empty(len(shifts))
        a, m = (x[: self.rank, : self.size] for x in (self.a, self.m))
        da, dm = self.discarded[:, : self.size]
        if projection is not None:
            b = np.asarray(projection, complex)
            if b.ndim != 2 or b.shape[1] != self.rank or not np.isfinite(b).all():
                raise ValueError("Projection must act on the current residual basis")
            # ||[I; B] r||₂ = ||R r||₂. Avoid squaring the condition number.
            t = np.linalg.qr(np.vstack((np.eye(self.rank), b)), mode="r")
            ff = t @ f
        for j, s in enumerate(shifts):
            d = a - s * m
            # Shift before weighting to preserve cancellation close to a pole.
            lhs, rhs = (d, f) if projection is None else (t @ d, ff)
            c[:, j] = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            # The lstsq residual array is empty for rank-deficient systems.
            # 近共振时系数可能极大 / Tiny discarded columns can matter near resonance.
            r[j] = np.linalg.norm(f - d @ c[:, j]) + (da + abs(s) * dm) @ abs(c[:, j])
        if not np.isfinite(r).all():
            raise ArithmeticError("Nonfinite residual, check the pencil scaling")
        return c, r / self.rhs
