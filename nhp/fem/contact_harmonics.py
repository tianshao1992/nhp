"""稀疏线性体与非线性接触 / Reuse harmonic responses across contact sweeps."""

from collections import OrderedDict
from dataclasses import dataclass
from math import hypot
from numbers import Integral

import numpy as np
import torch
from scipy.linalg import norm
from scipy.sparse import hstack
from scipy.sparse.linalg import splu

from .._roundoff import _product
from ..forces.projection import projection_for
from ..harmonic import predict_receptance, solve_receptance
from ..timing import measure
from .matrices import _real_matrix
from .residual import _action_error, _sum_actions


@dataclass(frozen=True)
class ContactResult:
    """Full x, port displacement and its reprojected force, all as a − i b.

    With independent ports, keep displacement alongside x. field_residual uses
    only x and reaction_gap measures max |F(Vᵀx) − F(d)| in force units.
    """

    x: np.ndarray
    displacement: np.ndarray
    reaction: np.ndarray
    residual: float
    mismatch: float
    factorizations: int
    field_residual: float | None = None
    reaction_gap: float | None = None
    port_error: float | None = None


def _reaction(d, force, config, matrix_free=False):
    """Rebuild the projection independently of the final LM state."""
    nh, p = d.shape
    pairs = np.stack((d.real, -d.imag), axis=1)
    if matrix_free:
        from ..forces.analytic.friction import prepare

        coeff = prepare(force, pairs, None, matrix_free=True).force
        return coeff[:, 0] - 1j * coeff[:, 1]
    aft = projection_for(config.derivatives)(nh, config.samples, p, force)
    aft.process(torch.from_numpy(pairs).reshape(1, -1))
    coeff = aft.get_vector().detach().numpy().reshape(nh, 2, p)
    return coeff[:, 0] - 1j * coeff[:, 1]


def _dynamic(k, m, c, nu):
    """Restore the low part of ν² M after cancellation with K, before LU."""
    if not nu:
        return k.astype(complex)
    with np.errstate(invalid="raise", over="raise"):
        square, tail = _product(nu, nu)
        inertia, error = _product(square, m.data)
        high = m.copy()
        high.data = inertia
        real = k - high
        high.data = error + tail * m.data
        return real - high + 1j * nu * c


def _replay(k, m, c, v, loads, nu, u, f, b):
    """Evaluate both quadratures from the original real blocks, without assembled Z."""
    zero = np.zeros(len(u))
    square, tail = _product(nu, nu)

    def component(x, y, reaction, amplitude, damping):
        return _sum_actions(
            zero,
            (1, k, x),
            (-square, m, x),
            (-tail, m, x),
            (damping, c, y),
            (1, v, reaction),
            (-1, loads, amplitude),
        )

    real = component(u.real, u.imag, f.real, b.real, -nu)
    imag = component(u.imag, u.real, f.imag, b.imag, nu)
    load = _sum_actions(zero, (1, loads, b.real)) + 1j * _sum_actions(zero, (1, loads, b.imag))
    return real + 1j * imag, load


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
        # Factor out max |x| to avoid forming absolute CSR copies every harmonic.
        self._limits = tuple(
            _action_error(a, np.ones(a.shape[1]))
            for a in (self._k, self._m, self._c, self._v, self._l)
        )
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
            z = _dynamic(self._k, self._m, self._c, nu)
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
        self,
        omega,
        amplitudes,
        force,
        config,
        displacement,
        *,
        refine=False,
        krylov_order=None,
        timing_hook=None,
    ):
        """Check a lower-order displacement against the target amplitudes and config.

        Only missing frequency blocks require a new full-system factorization.
        refine adds one update with the same port tangent. 仍需 solve 独立校正与验收。
        """
        _, _, _, G, g = self._project(omega, amplitudes, config, timing_hook)
        with measure(timing_hook, "contact.predict"):
            return predict_receptance(
                G,
                g,
                force,
                config,
                displacement,
                refine=refine,
                krylov_order=krylov_order,
                timing_hook=timing_hook,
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
        port_atol=None,
        reuse_state=False,
        polish=False,
        krylov_order=None,
        warp_device=None,
        timing_hook=None,
    ):
        """Solve one frequency. b = amplitudes has shape (H+1,m) with real DC.

        force.DOF indexes port coordinates. max_err controls the interface equation.
        By default recompute F from x, then require ‖Zx + VF − Lb‖ / ‖Lb‖ ≤ rtol
        over all retained harmonics (absolute residual for zero external forcing).
        Set port_atol to keep d independently and require max |Vᵀx − d| ≤ port_atol
        in displacement units. Recheck d + GF(d) − g and balance with F(d).
        In this mode field_residual is diagnostic and can exceed rtol.
        polish allows local correction if LM stops on a small step above max_err.
        seed_order optionally initializes from a lower-order port solution at the
        same frequency and preload. It reuses the current response columns.
        reuse_state applies only to identical port states inside this single
        solve with a fixed law. Full verification always reprojects the force.
        krylov_order selects Newton–GMRES for an analytic coupled friction port.
        It sets the LU preconditioner order, 0 for none, and leaves H unchanged.
        Use a nearby initial state. A failed correction never launches dense LM.
        warp_device selects Warp Newton–GMRES for a coupled sampled analytic slider.
        Projection of the linear model and independent field verification stay on CPU.
        """
        if not all(0 < v < np.inf for v in (max_err, rtol)):
            raise ValueError("Tolerances must be finite and positive")
        if port_atol is not None and (isinstance(port_atol, bool) or not 0 < port_atol < np.inf):
            raise ValueError("port_atol must be finite and positive")
        before = self.factorizations
        projection = self._project(omega, amplitudes, config, timing_hook)
        G, g = projection[-2:]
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
                polish=polish,
                krylov_order=krylov_order,
                warp_device=warp_device,
                timing_hook=timing_hook,
            )
        return self._recover(
            projection,
            before,
            d,
            f,
            force,
            config,
            max_err,
            rtol,
            port_atol,
            timing_hook,
            matrix_free=krylov_order is not None,
        )

    def recover(
        self,
        omega,
        amplitudes,
        force,
        config,
        displacement,
        *,
        max_err=1e-10,
        rtol=1e-8,
        timing_hook=None,
    ):
        """Recover a field without moving an equilibrium already corrected on an arc.

        折返处固定参数的雅可比接近奇异。直接从端口平衡恢复全场，并核对端口、
        全场与重新投影的非线性力。An invalid input is rejected without an LM retry.
        """
        if not all(0 < v < np.inf for v in (max_err, rtol)):
            raise ValueError("Tolerances must be finite and positive")
        before = self.factorizations
        projection = self._project(omega, amplitudes, config, timing_hook)
        d = np.array(displacement, dtype=complex, copy=True)
        if d.shape != projection[-1].shape or not np.isfinite(d).all() or d[0].imag.any():
            raise ValueError("Expected finite port coefficients with a real DC row")
        with measure(timing_hook, "contact.interface"):
            f = _reaction(d, force, config)
        result = self._recover(
            projection, before, d, f, force, config, max_err, rtol, 2 * max_err, timing_hook
        )
        if not result.field_residual <= rtol:
            raise ArithmeticError("Recovered field fails the independent force check")
        return result

    def _balance(self, frequencies, x, reaction, b, rtol):
        """Check the total relative residual, with accurate replay near the decision."""
        k, m, c, v, loads = self._k, self._m, self._c, self._v, self._l
        ek, em, ec, ev, el = self._limits
        errors, norms, risks = [], [], []
        for nu, u, f, amp in zip(frequencies, x, reaction, b, strict=True):
            load = loads @ amp
            r = k @ u - nu**2 * (m @ u) + 1j * nu * (c @ u) + v @ f - load
            errors.append(norm(r, check_finite=False))
            norms.append(norm(load, check_finite=False))
            risks.append(
                (ek + nu**2 * em + nu * ec) * np.max(abs(u))
                + ev * np.max(abs(f))
                + el * np.max(abs(amp))
            )
        # A nominally zero load may itself have cancelled. Restore its norm
        # before deciding between an absolute and a relative tolerance.
        size, scale, risk = hypot(*errors), hypot(*norms), hypot(*risks)
        goal = rtol * scale
        if risk and not (2 + rtol) * risk < min(goal, abs(size - goal)):
            for h, nu in enumerate(frequencies):
                if risks[h]:
                    r, load = _replay(k, m, c, v, loads, nu, x[h], reaction[h], b[h])
                    errors[h] = norm(r, check_finite=False)
                    norms[h] = norm(load, check_finite=False)
            size, scale = hypot(*errors), hypot(*norms)
        if not np.isfinite(scale):
            raise ArithmeticError("Rescale the harmonic loads")
        return size / (scale or 1.0)

    def _recover(
        self,
        projection,
        before,
        d,
        f,
        force,
        config,
        max_err,
        rtol,
        port_atol,
        timing_hook,
        *,
        matrix_free=False,
    ):
        frequencies, b, responses, G, g = projection
        nh = len(g)
        with measure(timing_hook, "contact.recover"):
            x = np.empty((nh, self._k.shape[0]), complex)
            for h, w in enumerate(responses):
                x[h] = w @ np.concatenate((-f[h], b[h]))
            actual = (self._v.T @ x.T).T

        # 大罚刚度会放大全场相减的舍入误差。Always check the x-only representation.
        # Reusing f alone would cancel by construction, even at a wrong port root.
        with measure(timing_hook, "contact.recheck"):
            mismatch = np.max(abs(actual - d))
            field_force = _reaction(actual, force, config, matrix_free)
            gap = port_error = None
            if port_atol is None:
                d, reaction = actual, field_force
            else:
                if not np.isfinite(mismatch) or mismatch > port_atol:
                    raise ArithmeticError(f"Port mismatch {mismatch:.3e} exceeds {port_atol:.3e}")
                reaction = _reaction(d, force, config, matrix_free)
                gap = np.max(abs(field_force - reaction))
                defect = d + (G @ reaction[..., None])[..., 0] - g
                # LM measures individual real and imaginary coefficients.
                port_error = np.max(np.maximum(abs(defect.real), abs(defect.imag)))
                if not np.isfinite(port_error) or port_error > max_err:
                    raise ArithmeticError(f"Port residual {port_error:.3e} exceeds {max_err:.3e}")
        with measure(timing_hook, "contact.balance"):
            residual = self._balance(frequencies, x, reaction, b, rtol)
            field_residual = (
                residual
                if port_atol is None or np.array_equal(reaction, field_force)
                else self._balance(frequencies, x, field_force, b, rtol)
            )
        if not np.isfinite(residual) or residual > rtol:
            raise ArithmeticError(f"Full harmonic residual {residual:.3e} exceeds {rtol:.3e}")
        return ContactResult(
            x,
            d,
            reaction,
            residual,
            mismatch,
            self.factorizations - before,
            field_residual,
            gap,
            port_error,
        )
