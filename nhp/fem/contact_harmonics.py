"""稀疏线性体与非线性接触 / Reuse harmonic responses across contact sweeps."""

from collections import OrderedDict
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from scipy.sparse import hstack
from scipy.sparse.linalg import splu

from ..forces.projection import projection_for
from ..harmonic import predict_receptance, solve_receptance
from ..timing import measure
from .matrices import _real_matrix


@dataclass(frozen=True)
class ContactResult:
    """Full x, relative displacement Vᵀx and reaction F(Vᵀx) as a − i b."""

    x: np.ndarray
    displacement: np.ndarray
    reaction: np.ndarray
    residual: float
    mismatch: float
    factorizations: int


class ContactHarmonics:
    """Solve Zₕ xₕ + V Fₕ(Vᵀx) = L bₕ, Zₕ = K − (hω)² M + i hω C.

    V (ports) and L (loads) are fixed real n × p and n × m direction matrices.
    Copy the input matrices once. Cache only W(ν) = Z(ν)⁻¹ [V,L] by exact ν = hω.
    只保留响应列。cache_bytes 不含原矩阵、临时 LU 因子和输出位移。
    All harmonics of one query must fit. Singular harmonic blocks are unsupported.
    """

    def __init__(self, fe, ports, loads, *, cache_bytes=256 * 1024**2):
        if (
            not isinstance(cache_bytes, Integral)
            or isinstance(cache_bytes, bool)
            or cache_bytes < 1
        ):
            raise ValueError("cache_bytes must be a positive integer")
        n = fe.K.shape[0]
        for a in (ports, loads):
            if np.ndim(a) != 2 or np.shape(a)[0] != n or not np.shape(a)[1]:
                raise ValueError("Expected nonempty direction matrices with n rows")
        self._v = _real_matrix(ports, "ports").copy()
        self._l = _real_matrix(loads, "loads").copy()
        self._k, self._m, self._c = fe.K.copy(), fe.M.copy(), fe.C.copy()
        self._block_bytes = 16 * n * (self._v.shape[1] + self._l.shape[1])
        self._capacity = cache_bytes // self._block_bytes
        self._cache = OrderedDict()
        self.factorizations = 0

    @property
    def cached_bytes(self):
        return len(self._cache) * self._block_bytes

    def clear(self):
        """Release cached columns, retaining the lifetime factorization count."""
        self._cache.clear()

    def _responses(self, frequencies, timing_hook):
        if len(frequencies) > self._capacity:
            raise MemoryError(
                f"Response columns require {len(frequencies) * self._block_bytes} bytes"
            )
        # 优先保留本次需要的所有命中项。Protect hits before any LRU eviction.
        for nu in frequencies:
            if nu in self._cache:
                self._cache.move_to_end(nu)
        rhs = None
        for nu in frequencies:
            if nu in self._cache:
                continue
            if len(self._cache) == self._capacity:
                self._cache.popitem(last=False)
            if rhs is None:
                rhs = hstack((self._v, self._l), dtype=complex).toarray(order="F")
            z = self._k - nu**2 * self._m + 1j * nu * self._c
            try:
                with measure(timing_hook, "contact.factor"):
                    self._cache[nu] = splu(z.tocsc()).solve(rhs)
            except RuntimeError as exc:
                raise np.linalg.LinAlgError(
                    f"Cannot solve dynamic stiffness at ν={nu}: {exc}"
                ) from exc
            self.factorizations += 1
        return [self._cache[nu] for nu in frequencies]

    def _project(self, omega, amplitudes, config, timing_hook):
        nh, p = config.harmonics + 1, self._v.shape[1]
        b = np.asarray(amplitudes, complex)
        if b.shape != (nh, self._l.shape[1]) or not np.isfinite(b).all() or b[0].imag.any():
            raise ValueError("Expected finite (H+1,m) amplitudes with real DC")
        if not 0 < omega < np.inf:
            raise ValueError("Frequency must be finite and positive")
        frequencies = float(omega) * np.arange(nh)
        with measure(timing_hook, "contact.responses"):
            responses = self._responses(frequencies, timing_hook)
        # d + G F(d) = g, G = Vᵀ Z⁻¹ V, g = Vᵀ Z⁻¹ L b.
        with measure(timing_hook, "contact.project"):
            projected = np.stack([self._v.T @ w for w in responses])
            g = np.einsum("hij,hj->hi", projected[:, :, p:], b)
        return frequencies, b, responses, projected[:, :, :p], g

    def predict(
        self, omega, amplitudes, force, config, displacement, *, refine=False, timing_hook=None
    ):
        """Check a lower-order displacement against the target amplitudes and config.

        Only missing frequency blocks require a new full-system factorization.
        refine adds one update with the same port tangent. 仍需 solve 独立校正与验收。
        """
        _, _, _, G, g = self._project(omega, amplitudes, config, timing_hook)
        with measure(timing_hook, "contact.predict"):
            return predict_receptance(
                G, g, force, config, displacement, refine=refine, timing_hook=timing_hook
            )

    def solve(
        self,
        omega,
        amplitudes,
        force,
        config,
        *,
        initial=None,
        seed_order=None,
        max_err=1e-10,
        rtol=1e-8,
        reuse_state=False,
        timing_hook=None,
    ):
        """Solve one frequency. b = amplitudes has shape (H+1,m) with real DC.

        force.DOF indexes port coordinates. max_err controls the interface equation.
        Recompute F from recovered x, then require ‖Zx + VF − Lb‖ / ‖Lb‖ ≤ rtol
        over all retained harmonics (absolute residual for zero external forcing).
        seed_order optionally initializes from a lower-order port solution at the
        same frequency and preload. It reuses the current response columns.
        reuse_state applies only to identical port states inside this single
        solve with a fixed law. Full verification always reprojects the force.
        """
        if not all(0 < v < np.inf for v in (max_err, rtol)):
            raise ValueError("Tolerances must be finite and positive")
        before = self.factorizations
        frequencies, b, responses, G, g = self._project(omega, amplitudes, config, timing_hook)
        nh, p = g.shape
        with measure(timing_hook, "contact.interface"):
            d, f = solve_receptance(
                G,
                g,
                force,
                config,
                initial=initial,
                seed_order=seed_order,
                max_err=max_err,
                reuse_state=reuse_state,
                timing_hook=timing_hook,
            )
        with measure(timing_hook, "contact.recover"):
            x = np.empty((nh, self._k.shape[0]), complex)
            for h, w in enumerate(responses):
                x[h] = w @ np.concatenate((-f[h], b[h]))
            actual = (self._v.T @ x.T).T

        # 用重建位移重新求接触力，避免沿用失配的内力使平衡检查失效。
        # The old force would cancel by construction, even at a wrong interface root.
        with measure(timing_hook, "contact.recheck"):
            pairs = np.stack((actual.real, -actual.imag), axis=1)
            aft = projection_for(config.derivatives)(nh, config.samples, p, force)
            aft.process(torch.from_numpy(pairs).reshape(1, -1))
            coeff = aft.get_vector().detach().numpy().reshape(nh, 2, p)
            reaction = coeff[:, 0] - 1j * coeff[:, 1]
        with measure(timing_hook, "contact.balance"):
            errors, norms = [], []
            for h, nu in enumerate(frequencies):
                u = x[h]
                load = self._l @ b[h]
                r = self._k @ u - nu**2 * (self._m @ u) + 1j * nu * (self._c @ u)
                errors.append(np.linalg.norm(r + self._v @ reaction[h] - load))
                norms.append(np.linalg.norm(load))
            residual = np.linalg.norm(errors) / (np.linalg.norm(norms) or 1.0)
            mismatch = np.max(abs(actual - d))
        if not np.isfinite(residual) or residual > rtol:
            raise ArithmeticError(f"Full harmonic residual {residual:.3e} exceeds {rtol:.3e}")
        return ContactResult(x, actual, reaction, residual, mismatch, self.factorizations - before)
