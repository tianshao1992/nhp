"""沿弧长顺序保存解与截面交点 / Record accepted states without sorting by frequency."""

from dataclasses import dataclass, replace
from math import isfinite
from warnings import warn

import numpy as np
import torch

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
                q = solver.solve_w_X(w, X0=self.coefficients[i])
            elif i and (delta[i - 1] < 0 < delta[i] or delta[i] < 0 < delta[i - 1]):
                left, right = self.coefficients[i - 1 : i + 1]
                before = problem.scalar(self.values[i - 1]), problem.coefficients(left)
                after = problem.scalar(self.values[i]), problem.coefficients(right)
                target = problem.scalar(w)
                q, _ = _endpoint(solver, target, target, before, after)
            else:
                continue
            if not any(same_state(q, other, rtol) for other in roots):
                roots.append(q)
        return roots


class SweepLimit(RuntimeError):
    """The requested endpoint was not reached within the configured point budget."""


def _endpoint(solver, frequency, target, before, after):
    """Correct the local chord first. A distant Newton seed can succeed on a different root."""
    p0, x0 = before
    p1, x1 = after
    fraction = (target - p0) / (p1 - p0)
    t = fraction.item()
    if not 0 < t < 1:
        # No interpolation outside the last step.
        q = solver.solve_w_X(frequency, X0=x1)
        return q, solver.last_info

    step = x1 - x0
    seed = x0 + fraction * step
    # A correction longer than the entire bracket is suspect even at zero
    # force residual. Scale before computing norms in displacement units.
    scale = step.abs().amax()
    if scale.item() == 0:
        q = solver.solve_w_X(frequency, X0=seed)
        return q, solver.last_info
    length = torch.linalg.vector_norm(step / scale)

    def correct(initial):
        q = solver.solve_w_X(frequency, X0=initial)
        if torch.linalg.vector_norm((q - seed) / scale) <= length:
            return q
        raise SolverError(
            replace(
                solver.last_info,
                converged=False,
                message="Correction exceeds the local chord length, reduce the continuation step",
            )
        )

    try:
        q = correct(seed)
    except SolverError as first:
        # A straight chord can leave the basin of a highly curved branch.
        # Reuse the closer bounding state without relaxing the tolerance.
        try:
            q = correct(x0 if t <= 0.5 else x1)
        except SolverError as second:
            info = replace(
                second.info,
                attempts=2,
                section="endpoint-nearest",
                message=(
                    f"Endpoint chord failed ({first.info.message}), "
                    f"nearest-state retry: {second.info.message}"
                ),
            )
            raise SolverError(info) from second
        return q, replace(solver.last_info, attempts=2, section="endpoint-nearest")
    return q, replace(solver.last_info, section="endpoint-chord")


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
