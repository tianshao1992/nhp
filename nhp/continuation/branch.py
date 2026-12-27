"""沿弧长顺序保存解与截面交点 / Record accepted states without sorting by frequency."""

from dataclasses import dataclass, replace
from math import isfinite
from warnings import warn

import numpy as np

from ..harmonic import same_state
from ..local import NewtonSolver, SolverError


@dataclass
class Sweep:
    """Each row is one accepted point. Columns of amplitude follow force.DOF."""

    values: np.ndarray
    amplitude: np.ndarray
    iterations: np.ndarray
    coefficients: np.ndarray
    displacement: np.ndarray
    force: np.ndarray
    history: np.ndarray | None = None
    failure: str | None = None
    coordinate: str = "w"
    frequency: float | None = None
    dof_count: int = 1

    def harmonic_amplitude(self, dof=0, harmonic=1):
        """全局自由度的谐波幅值 / √(aₕ²+bₕ²), independent of time sampling."""
        q = self.coefficients.reshape(len(self.values), -1, 2, self.dof_count)
        if not 0 <= dof < self.dof_count or not 1 <= harmonic < q.shape[1]:
            raise ValueError("select a global DOF and a retained positive harmonic")
        return np.linalg.norm(q[:, harmonic, :, dof], axis=1)

    def crossings(self, problem, w, *, rtol=1e-7, max_err=1e-11):
        """定频截面的不同交点 / Re-solve transverse crossings in continuation order.

        Use the full Fourier vector to distinguish responses with equal amplitude.
        Tangencies or crossings skipped between two saved points need finer tracing.
        """
        if self.coordinate != "w" or not isfinite(w) or w <= 0 or not 0 < rtol < 1:
            raise ValueError("require a frequency sweep, positive frequency and tolerance")
        solver = NewtonSolver(problem, max_iter=25, max_err=max_err)
        delta = self.values - float(w)
        roots = []
        for i in range(len(delta)):
            if delta[i] == 0:
                seed = self.coefficients[i]
            elif i and delta[i - 1] * delta[i] < 0:
                fraction = delta[i - 1] / (delta[i - 1] - delta[i])
                left, right = self.coefficients[i - 1 : i + 1]
                seed = left + fraction * (right - left)
            else:
                continue
            q = solver.solve_w_X(w, X0=seed)
            if not any(same_state(q, other, rtol) for other in roots):
                roots.append(q)
        return roots


class SweepLimit(RuntimeError):
    """The requested endpoint was not reached within the configured point budget."""


def _endpoint(solver, frequency, target, before, after):
    """Retry a failed endpoint only with the chord through the two bracketing states."""
    p0, x0 = before
    p1, x1 = after
    try:
        q = solver.solve_w_X(frequency, X0=x1)
    except SolverError as first:
        fraction = (target - p0) / (p1 - p0)
        if not 0.0 < fraction.item() < 1.0:
            raise
        seed = x0 + fraction * (x1 - x0)
        try:
            q = solver.solve_w_X(frequency, X0=seed)
        except SolverError as second:
            info = replace(
                second.info,
                attempts=2,
                section="endpoint-chord",
                message=f"Endpoint failed ({first.info.message}), chord retry: {second.info.message}",
            )
            raise SolverError(info) from second
        return q, replace(solver.last_info, attempts=2, section="endpoint-chord")
    return q, solver.last_info


def _collect(aft, steps, *, coordinate="w", frequency=None, keep_history=False):
    values, amplitudes, iterations, coefficients = [], [], [], []
    history = [] if keep_history else None
    failure = None
    try:
        for value, x, info in steps:
            # 校正后直接读取缓存，避免逐点再投影 / Reuse the accepted projection.
            displacement, force = aft.x_time.detach(), aft.f_time.detach()
            amplitudes.append(displacement.abs().amax(dim=1).cpu().numpy())
            values.append(value.item())
            iterations.append((info.attempts - 1, info.iterations))
            coefficients.append(x.detach().cpu().numpy())
            if keep_history:
                history.append(displacement.cpu().numpy())
    except (SolverError, SweepLimit) as error:
        if not values:
            raise
        failure = str(error)
        warn(f"延拓停止，{failure}", RuntimeWarning, stacklevel=3)

    # 只保留最后一个接受点的滞回环 / Preserve the last accepted loop on failure too.
    return Sweep(
        values=np.asarray(values),
        amplitude=np.asarray(amplitudes),
        iterations=np.asarray(iterations),
        coefficients=np.asarray(coefficients),
        displacement=displacement.cpu().numpy(),
        force=force.cpu().numpy(),
        history=None if history is None else np.asarray(history),
        failure=failure,
        coordinate=coordinate,
        dof_count=aft.Nf,
        frequency=frequency,
    )
