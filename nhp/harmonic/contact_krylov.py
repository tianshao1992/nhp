"""全频带 Newton–GMRES / Matrix-free equilibrium with a low-order port preconditioner."""

import warnings
from dataclasses import replace
from numbers import Integral

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, gmres

from ..forces import DoubleGap, Friction, Gap
from ..forces.analytic.friction import prepare
from ..forces.analytic.gap_action import GapAction
from ..timing import measure
from .receptance import _PortEquation


def linearize(force, pairs):
    """Prepare a new event state from all ports, also used for field replay."""
    if type(force) in (Gap, DoubleGap):
        return GapAction(force, pairs)
    return prepare(force, pairs, None, matrix_free=True)


class KrylovContact(_PortEquation):
    """Solve (I + G F′) Δ = R. Only the preconditioner truncates motion to order q."""

    def __init__(self, G, g, force, config, order, timing_hook):
        coupled = (
            type(force) is Friction
            and force.a0 is None
            and tuple(force.DOF) == (0, 1)
            and g.shape[1] == 2
        )
        if (
            not (coupled or type(force) in (Gap, DoubleGap))
            or callable(getattr(force, "prepare_analytic", None))
            or force.integration != "event"
            or config.derivatives != "analytic"
        ):
            raise ValueError(
                "Newton–GMRES requires analytic event stops or coupled friction on ports (0, 1)"
            )
        if (
            isinstance(order, bool)
            or not isinstance(order, Integral)
            or not 0 <= order < config.harmonics
        ):
            raise ValueError("krylov_order must be an integer in [0, H)")
        super().__init__(G, g, force, config, True, timing_hook)
        self.force = force
        self.action = None
        self.low = None
        if order:
            n = order + 1
            low_config = replace(config, harmonics=order)
            self.low = _PortEquation(G[:n], g[:n], force, low_config, True, timing_hook)

    def reaction(self, x):
        if self.last is None or not np.array_equal(self.last, x):
            with measure(self.timing_hook, "port.force"):
                self.action = linearize(self.force, x.reshape(self.nh, 2, self.n))
                self.last = x.copy()
        return self.action.force.ravel()

    def factor(self, x):
        """Freeze the event linearization and the small LU for the current Newton step."""
        self.reaction(x)
        action = self.action
        shape = x.size, x.size
        preconditioner = None
        if self.low is not None:
            m = self.low.free.size
            with measure(self.timing_hook, "port.precondition"), warnings.catch_warnings():
                warnings.simplefilter("error", LinAlgWarning)
                try:
                    factor = lu_factor(self.low.jacobian(x[:m]))
                except LinAlgWarning as exc:
                    raise np.linalg.LinAlgError("Singular low-order port tangent") from exc

            # P⁻¹ = diag((I + G_q F'_q)⁻¹, I). 高频分量仍参与整个线性方程。
            def apply(v):
                result = v.copy()
                result[:m] = lu_solve(factor, v[:m])
                return result

            preconditioner = LinearOperator(shape, matvec=apply, dtype=float)

        def product(v):
            with measure(self.timing_hook, "port.product"):
                change = action.product(v.reshape(self.nh, 2, self.n))
                return v + (self.blocks @ change.reshape(self.nh, 2 * self.n, 1)).ravel()

        matrix = LinearOperator(shape, matvec=product, dtype=float)

        def correct(r):
            # Tiny residuals still need a nonzero correction below a tight outer tolerance.
            atol = min(1e-16, 0.1 * np.linalg.norm(r))
            with measure(self.timing_hook, "port.gmres"):
                update, status = gmres(
                    matrix, r, M=preconditioner, rtol=1e-10, atol=atol, restart=32, maxiter=4
                )
            if status or not np.isfinite(update).all():
                raise ArithmeticError("Unresolved GMRES correction")
            return update

        return correct

    def solve(self, x, max_err):
        """Warm-started local correction. No dense fallback and no implicit change of branch."""
        if not 0 < max_err < np.inf:
            raise ValueError("Require positive finite max_err")
        r = self.residual(x)
        for i in range(13):
            if np.max(abs(r)) <= max_err:
                return x
            if i == 12:
                break
            update = self.factor(x)(r)
            norm = np.linalg.norm(r)
            for j in range(9):
                alpha = 0.5**j
                trial = x - alpha * update
                trial[self.n : 2 * self.n] = 0.0
                defect = self.residual(trial)
                if np.linalg.norm(defect) <= (1 - 1e-4 * alpha) * norm:
                    x, r = trial, defect
                    break
            else:
                raise ArithmeticError("No decreasing Newton–GMRES step")
        raise ArithmeticError(f"Newton–GMRES residual {np.max(abs(r)):.3g} exceeds {max_err:.3g}")
