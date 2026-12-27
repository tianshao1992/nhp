"""局部端口 / Block receptances and real SPD spring updates."""

from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix, issparse


def port_receptance(solve, rows, *, block=16):
    """G = B Z⁻¹ Bᴴ for port rows B. Keep only a block of full fields.

    solve handles a dense n × b RHS and may return complex values. Include
    external loads as extra rows. 不假设动刚度对称，不对 G 作对称化。
    """
    if not isinstance(block, Integral) or isinstance(block, bool) or block < 1:
        raise ValueError("block must be a positive integer")
    if np.ndim(rows) != 2 or not min(np.shape(rows)):
        raise ValueError("Expected nonempty port rows")
    b = csr_matrix(rows)
    if b.dtype.kind not in "iufc" or not np.isfinite(b.data).all():
        raise ValueError("Expected finite numeric port rows")
    p, n = b.shape
    out = np.empty((p, p), dtype=complex)
    for i in range(0, p, block):
        batch = b[i : i + block]
        x = np.asarray(solve(batch.conj().T.toarray(order="F")))
        if x.shape != (n, batch.shape[0]) or not np.isfinite(x).all():
            raise ArithmeticError("Expected finite displacement columns matching the RHS")
        out[:, i : i + block] = b @ x
    if not np.isfinite(out).all():
        raise ArithmeticError("Non-finite port receptance")
    return out


def _real(a):
    a = np.asarray(a)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Expected finite real coefficients")
    return np.asarray(a, dtype=np.float64, order="F")


class PortUpdate:
    """Solve (A + V diag(k) Vᵀ) x = b for a few fixed spring directions.

    Keep the caller's A factorization alive and unchanged. solve(rhs) must support the n × p
    port block and the requested load shapes. Storage grows as O(np + p²).
    每列 V 表示一个弹簧方向，允许稀疏输入。仅回代端口块，不显式求逆。
    """

    def __init__(self, solve, V):
        ports = _real(V.toarray(order="F") if issparse(V) else V)
        if ports.ndim != 2 or not min(ports.shape):
            raise ValueError("Expected a nonempty n × p port matrix")
        self._solve = solve
        self._vt = V.T.copy() if issparse(V) else ports.T.copy()
        self._u = self._apply(ports).copy()
        g = self._vt @ self._u
        if not np.isfinite(g).all() or np.any(g.diagonal() <= 0):
            raise ValueError("Expected positive finite port flexibilities")
        self._root = np.sqrt(g.diagonal())
        if np.any(abs(g - g.T) > 1e-8 * self._root[:, None] * self._root):
            raise ValueError("Port flexibility must be symmetric")
        self._g = 0.5 * g + 0.5 * g.T

    def _apply(self, rhs):
        x = _real(self._solve(rhs))
        if x.shape != rhs.shape:
            raise ValueError("Base solve must preserve the RHS shape")
        return x

    def _base(self, b):
        b = _real(b)
        if b.ndim not in (1, 2) or len(b) != len(self._u) or not b.size:
            raise ValueError("Expected a vector or a block of loads")
        return self._apply(b)

    def solve(self, b, k):
        """Return displacement x and signed force f, with A x + V f = b.

        b has shape (n,) or (n, m). k has shape (p,) and zero disables a spring.
        大刚度下直接求内力，避免从舍入后的微小位移差反推弹簧力。
        """
        return next(self.sweep(b, [k]))

    def sweep(self, b, stiffnesses):
        """Yield (x, f) for each stiffness vector. 固定载荷只回代一次。"""
        y = self._base(b)
        gap = self._vt @ y
        for k in stiffnesses:
            force = self._forces(gap, _real(k))
            yield y - self._u @ force, force

    def _forces(self, gap, k):
        if k.shape != self._root.shape or np.any(k < 0):
            raise ValueError("Expected one nonnegative stiffness per port")

        # G = Vᵀ A⁻¹ V. Equilibrate (G + diag(1/k)) f = Vᵀ A⁻¹ b.
        # sᵢ = 1/√(Gᵢᵢ + 1/kᵢ) 在 kᵢ = 0 时连续延拓为零。
        s = np.zeros_like(k)
        active = k > 0
        s[active] = 1 / np.hypot(1 / np.sqrt(k[active]), self._root[active])
        h = s[:, None] * self._g * s
        np.fill_diagonal(h, 1.0)
        eig = np.linalg.eigvalsh(h)
        if eig[0] <= 1e-12 * eig[-1]:
            raise np.linalg.LinAlgError("Ill-conditioned spring system, check dependent ports")

        if gap.ndim == 2:
            s = s[:, None]
        return s * np.linalg.solve(h, s * gap)
