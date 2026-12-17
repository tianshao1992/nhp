"""谐波平衡的 Newton 校正与伪弧长延拓 / Newton and pseudo-arclength continuation."""

from dataclasses import dataclass

import torch

from .harmonic import is_finite, solve_linear
from .timing import measure, timed


@dataclass(frozen=True)
class SolveInfo:
    """Diagnostics for the most recent accepted or failed correction."""

    converged: bool
    iterations: int
    residual_norm: float
    scaled_residual: float
    constraint_error: float
    step: float | None
    attempts: int
    message: str
    section: str | None = None


class SolverError(RuntimeError):
    """The requested point was not accepted. Inspect info for the last attempt."""

    def __init__(self, info):
        super().__init__(info.message)
        self.info = info

    def __reduce__(self):
        return type(self), (self.info,)


def _newton(initial, evaluate, scale, tol, max_iter, admissible, hook):
    """带残差下降线搜索的 Newton 法 / Newton with residual backtracking.

    J Δz = -r,  z_trial = z + αΔz,  φ(z) = ‖r(z)/scale‖₂.
    试步减半直至 φ(z_trial) ≤ (1 - 10⁻⁴α)φ(z)。
    Accept convergence once ‖r/scale‖∞ ≤ tol.
    """
    state = initial.detach().clone()
    try:
        residual, _ = evaluate(state, False)
    except torch.linalg.LinAlgError:
        return state, torch.full_like(scale, float("inf")), 0, "singular equilibrium Jacobian"

    for iteration in range(max_iter + 1):
        scaled = residual / scale
        error = scaled.abs().max().item()
        if not is_finite(scaled):
            return state, residual, iteration, "non-finite residual"
        if error <= tol:
            return state, residual, iteration, "converged"
        if iteration == max_iter:
            break

        try:
            _, jacobian = evaluate(state, True)
            if not is_finite(jacobian):
                return state, residual, iteration, "non-finite Jacobian"
            with measure(hook, "solver.linear_solve"):
                correction = solve_linear(jacobian, -residual.unsqueeze(-1))
        except torch.linalg.LinAlgError:
            return state, residual, iteration, "singular Newton correction"
        if not is_finite(correction):
            return state, residual, iteration, "non-finite Newton correction"

        merit = torch.linalg.vector_norm(scaled).item()
        fraction = 1.0
        for _ in range(20):
            trial = state + fraction * correction
            if is_finite(trial) and admissible(trial):
                try:
                    candidate, _ = evaluate(trial, False)
                except torch.linalg.LinAlgError:
                    candidate = torch.full_like(residual, float("inf"))
                trial_merit = torch.linalg.vector_norm(candidate / scale).item()
                if trial_merit <= (1.0 - 1e-4 * fraction) * merit:
                    state, residual = trial, candidate
                    break
            fraction *= 0.5
        else:
            return state, residual, iteration, "line search could not lower the residual"
    return state, residual, max_iter, "Newton iteration limit reached"


def _tangent(jacobian, reference):
    """用增广线性系统定向 / Orient the unit tangent with a bordered solve.

    J t = 0,  referenceᵀ t = 1,  τ = t/‖t‖₂.
    增广方程病态时用 SVD 零空间，并检查 J 的行秩。
    An ill-conditioned border falls back to the null space of a full-row-rank J.
    """
    border = torch.cat((jacobian, reference.unsqueeze(1)), dim=1)
    rhs = torch.zeros_like(reference).unsqueeze(-1)
    rhs[:, -1] = 1.0
    try:
        tangent = solve_linear(border, rhs)
        length = torch.linalg.vector_norm(tangent)
        if is_finite(tangent) and length.item() < 1e6:
            return tangent / length
    except torch.linalg.LinAlgError:
        pass

    # 初始参考方向在折点可能与实际切向正交。
    # The border can be singular if the chosen reference is orthogonal to the tangent.
    _, singular, vh = torch.linalg.svd(jacobian[0], full_matrices=True)
    cutoff = torch.finfo(jacobian.dtype).eps * max(jacobian.shape) * singular[0]
    if singular[-1] <= cutoff:
        raise torch.linalg.LinAlgError("the continuation Jacobian lost row rank")
    tangent = vh[-1].unsqueeze(0)
    return -tangent if (tangent * reference).sum() < 0 else tangent


class _Solver:
    def __init__(self, problem, max_iter, max_err):
        self.balance = problem
        self.timing_hook = self.balance.timing_hook
        self.max_iter = max_iter
        self.max_err = max_err
        self.last_info = None
        if max_iter < 0 or not 0 < max_err < float("inf"):
            raise ValueError("require a nonnegative iteration limit and positive finite tolerance")

    @staticmethod
    def _force_scale(forcing):
        return max(1.0, forcing.abs().max().item())

    def _record(self, residual, scale, iterations, message, *, step=None, attempts=1, section=None):
        balance = residual[:, : self.balance.size]
        constraints = residual[:, self.balance.size :]
        info = SolveInfo(
            message == "converged",
            iterations,
            balance.abs().max().item(),
            (residual / scale).abs().max().item(),
            constraints.abs().max().item() if constraints.numel() else 0.0,
            step,
            attempts,
            message,
            section,
        )
        self.last_info = info
        return info

    def _linear_seed(self, matrix, forcing):
        try:
            seed = solve_linear(matrix, forcing.unsqueeze(-1))
            if is_finite(seed):
                return seed
        except torch.linalg.LinAlgError:
            pass
        # The nonlinear equilibrium can still be regular at a singular
        # linear reference. A provided or zero seed can initialize it.
        return torch.zeros_like(forcing)

    @timed("solver.newton")
    def _correct(self, initial, equations, scale, admissible):
        return _newton(
            initial, equations, scale, self.max_err, self.max_iter, admissible, self.timing_hook
        )

    def peak_curvature(self, w, p, X, name, DOF=0, *, harmonic=1):
        """Return the frequency curvature of half the squared harmonic amplitude."""
        return self.balance.peak_curvature(w, p, X, name, DOF, harmonic=harmonic)

    def solve2(self, w, p, X, D_lu, names):
        """Return implicit response derivatives at the supplied equilibrium."""
        return self.balance.response_derivatives(w, p, X, D_lu, names)


class ArcLengthSolver(_Solver):
    """从已接受点做定向伪弧长延拓 / Continue from an accepted equilibrium.

    δ = W(z - z₀),  z = z₀ + W⁻¹δ,  J_δ = J_z W⁻¹.
    W 为正对角权重，δ 为缩放后的坐标增量。W sets the relative scales of
    displacement, frequency and any continuation parameter.
    折返点可通过延拓方程校正，要求矩形 J_z 保持满行秩。
    Fold traversal requires full row rank of the rectangular J_z.
    """

    def __init__(
        self,
        problem,
        arc_len,
        direction=1,
        max_step=10,
        max_iter=10,
        weight=1.0,
        max_err=1.0e-10,
        *,
        weight_w=None,
        weight_p=None,
        min_step=None,
    ):
        super().__init__(problem, max_iter, max_err)
        self.direction = direction
        self.max_step = max_step
        self.weight = weight
        self.weight_w = weight_w
        self.weight_p = weight_p
        self.ds = self.balance.scalar(arc_len).item()
        self.min_step = self.ds / 1e4 if min_step is None else self.balance.scalar(min_step).item()
        self._previous = None
        if (
            direction not in (-1, 1)
            or max_step < 1
            or not 0 < self.min_step <= self.ds < float("inf")
        ):
            raise ValueError(
                "require direction +/-1, a positive attempt limit and valid arc lengths"
            )

    def _weights(self, size, *, frequency=False, parameter=False):
        weight = (
            torch.as_tensor(self.weight, dtype=torch.double, device=self.balance.device)
            .detach()
            .reshape(-1)
        )
        if weight.numel() == 1:
            weight = weight.repeat(size)
        elif weight.numel() == size:
            weight = weight.clone()
        else:
            raise ValueError(
                "weight must be scalar or contain one entry per continuation coordinate"
            )
        if frequency and self.weight_w is not None:
            weight[self.balance.size] = self.balance.scalar(self.weight_w)
        if parameter and self.weight_p is not None:
            weight[-1] = self.balance.scalar(self.weight_p)
        if not is_finite(weight) or bool((weight <= 0).any()):
            raise ValueError("continuation weights must be positive and finite")
        return weight

    @timed("solver.arclength")
    def _advance(
        self,
        origin,
        equations,
        weight,
        force_scale,
        admissible,
        key,
        *,
        reference=None,
        initial_step=None,
        peak=False,
    ):
        """预测 δ̂ = ds·τ，校正时增加一条截面约束 / Predictor and corrector.

        The corrector plane satisfies τᵀ(δ - δ̂) = 0.
        The fallback sphere uses (‖δ‖² - ds²)/(2ds) = 0.
        平面交点太远且方向急转时尝试前向球面。Failed steps shrink ds.
        """
        step = self.ds if initial_step is None else initial_step
        previous = self._previous
        if (
            reference is None
            and previous is not None
            and previous[0] == key
            and torch.equal(previous[1], origin)
        ):
            reference, step = previous[2:]
        if reference is None:
            reference = torch.zeros_like(origin)
            reference[:, -1] = self.direction

        balance_scale = torch.full_like(origin[:, :-1], force_scale)
        if peak:
            balance_scale[:, -1] = max(1.0, origin[:, : self.balance.size].abs().max().item() ** 2)
        residual = torch.full_like(balance_scale, float("inf"))
        try:
            residual, jacobian = equations(origin, True)
            if not is_finite(residual) or not is_finite(jacobian):
                raise torch.linalg.LinAlgError("non-finite continuation seed residual or Jacobian")
            tangent = _tangent(jacobian / weight, reference)
        except torch.linalg.LinAlgError as error:
            info = self._record(residual, balance_scale, 0, str(error), attempts=0)
            raise SolverError(info) from error

        for attempt in range(1, self.max_step + 1):
            predictor = step * tangent
            scale = torch.cat((balance_scale, torch.full_like(balance_scale[:, :1], step)), dim=1)
            section = "tangent plane"

            def augmented(increment, jacobian):
                balance, derivative = equations(origin + increment / weight, jacobian)
                if section == "sphere":
                    defect = (increment.square().sum(dim=1, keepdim=True) - step**2) / (2 * step)
                    normal = increment / step
                else:
                    defect = ((increment - predictor) * tangent).sum(dim=1, keepdim=True)
                    normal = tangent
                if jacobian:
                    derivative = torch.cat((derivative / weight, normal.unsqueeze(1)), dim=1)
                return torch.cat((balance, defect), dim=1), derivative

            def geometry(increment):
                result = origin + increment / weight
                chord = increment / torch.linalg.vector_norm(increment)
                _, derivative = equations(result, True)
                outgoing = _tangent(derivative / weight, chord)
                return result, chord, outgoing

            def accept(increment):
                return admissible(origin + increment / weight)

            if accept(predictor):
                candidate, error, iterations, message = self._correct(
                    predictor, augmented, scale, accept
                )
            else:
                message = "prediction left the admissible frequency range"
                error = torch.cat((residual, torch.full_like(residual[:, :1], step)), dim=1)
                iterations = 0

            if message == "converged":
                try:
                    result, chord, new_tangent = geometry(candidate)
                    distance = torch.linalg.vector_norm(candidate - predictor).item()
                    alignment = (tangent * new_tangent).sum().item()
                    forward = (chord * new_tangent).sum().item()
                    if distance > 0.8 * step or forward < 0.5:
                        message = "corrected point exceeded the local continuation step"
                        if alignment < 0.5:
                            # At a contact corner, the old tangent plane can
                            # intersect the next segment outside the step radius.
                            section = "sphere"
                            candidate, error, iterations, message = self._correct(
                                step * chord,
                                augmented,
                                scale,
                                accept,
                            )
                            if message == "converged":
                                result, chord, new_tangent = geometry(candidate)
                                alignment = (tangent * new_tangent).sum().item()
                                if (chord * tangent).sum() <= 0.05 or (
                                    chord * new_tangent
                                ).sum() < 0.5:
                                    message = "sphere did not recover a forward local step"
                    if torch.equal(result, origin):
                        message = "corrected point repeated the seed"
                except torch.linalg.LinAlgError:
                    message = "could not orient the tangent at the corrected point"
                if message == "converged":
                    equations(result, False)  # Keep the AFT cache on the accepted point.
                    self._record(
                        error,
                        scale,
                        iterations,
                        message,
                        step=step,
                        attempts=attempt,
                        section=section,
                    )
                    next_step = step
                    if alignment < 0.5:
                        next_step = max(self.min_step, step / 2)
                    elif iterations <= 3 and alignment > 0.9:
                        next_step = min(self.ds, step * 1.25)
                    self._previous = key, result.detach().clone(), new_tangent, next_step
                    return result.detach()

            if step <= self.min_step or attempt == self.max_step:
                break
            step = max(self.min_step, step / 2)

        equations(origin, False)
        info = self._record(
            error,
            scale,
            iterations,
            f"continuation failed: {message}",
            step=step,
            attempts=attempt,
            section=section,
        )
        raise SolverError(info)

    def solve_w_X(self, w0, X0, *, previous=None):
        """Take a frequency step, optionally oriented by a preceding (w, X) point."""
        w0 = self.balance.scalar(w0)
        if not is_finite(w0) or w0.item() <= 0:
            raise ValueError("initial frequency must be positive and finite")
        origin = torch.cat((self.balance.coefficients(X0), w0.reshape(1, 1)), dim=1)
        weights = self._weights(origin.shape[1], frequency=True)

        reference = initial_step = None
        if previous is not None:
            w_previous, X_previous = previous
            w_previous = self.balance.scalar(w_previous)
            X_previous = self.balance.coefficients(X_previous)
            preceding = torch.cat((X_previous, w_previous.reshape(1, 1)), dim=1)
            secant = (origin - preceding) * weights
            length = torch.linalg.vector_norm(secant).item()
            if not 0 < length < float("inf"):
                raise ValueError("the history points must be distinct and finite")
            reference = secant / length
            initial_step = min(self.ds, max(self.min_step, 1.2 * length))

        def equations(state, jacobian):
            return self.balance.equilibrium(state[:, :-1], state[:, -1], jacobian, frequency=True)

        result = self._advance(
            origin,
            equations,
            weights,
            self._force_scale(self.balance.forcing(w0)),
            lambda q: q[0, -1] > 0,
            ("frequency",),
            reference=reference,
            initial_step=initial_step,
        )
        return result[:, -1], result[:, :-1]

    def solve_p_X(self, w0, p0, X0, name):
        w, p = self.balance.scalar(w0), self.balance.scalar(p0)
        if not is_finite(w) or w.item() <= 0 or not is_finite(p):
            raise ValueError("require a positive finite frequency and finite parameter")
        origin = torch.cat((self.balance.coefficients(X0), p.reshape(1, 1)), dim=1)
        weights = self._weights(origin.shape[1], parameter=True)
        matrix, forcing = self.balance.matrix(w), self.balance.forcing(w)

        def equations(state, jacobian):
            return self.balance.equilibrium(
                state[:, :-1],
                w,
                jacobian,
                parameter=(name, state[:, -1]),
                vary_parameter=True,
                matrix=matrix,
                forcing=forcing,
            )

        result = self._advance(
            origin,
            equations,
            weights,
            self._force_scale(forcing),
            lambda _: True,
            ("parameter", name, w.item()),
        )
        return result[:, -1], result[:, :-1]

    @timed("solver.peak")
    def solve_w_p_X(self, w0, p0, X0, name, DOF=0, *, harmonic=1):
        """联立 R=0、g=0 延拓驻点 / Continue [R; g] = 0 in z = (q, ω, p)."""
        self.balance.harmonic_slice(DOF, harmonic)
        w, p = self.balance.scalar(w0), self.balance.scalar(p0)
        if not is_finite(w) or w.item() <= 0 or not is_finite(p):
            raise ValueError("require a positive finite frequency and finite parameter")
        origin = torch.cat((self.balance.coefficients(X0), w.reshape(1, 1), p.reshape(1, 1)), dim=1)
        weights = self._weights(origin.shape[1], frequency=True, parameter=True)

        def equations(state, jacobian):
            return self.balance.peak_equilibrium(
                state[:, :-2],
                state[:, -2],
                (name, state[:, -1]),
                DOF,
                jacobian,
                vary_parameter=True,
                harmonic=harmonic,
            )

        result = self._advance(
            origin,
            equations,
            weights,
            self._force_scale(self.balance.forcing(w)),
            lambda q: q[0, -2] > 0,
            ("peak", name, DOF, harmonic),
            peak=True,
        )
        return result[:, -1], result[:, -2], result[:, :-2]


class NewtonSolver(_Solver):
    """定频平衡或局部谐波驻点 / Fixed-frequency balance or local harmonic extremum.

    定频时 r = R(q, ω, p)，寻峰时 r = [R; g]，同时校正 q 和 ω。
    At fixed p the peak correction treats q and ω as unknowns.
    max_err applies to the scaled residual. Inspect last_info for diagnostics.
    """

    def __init__(
        self,
        problem,
        max_iter=10,
        max_err=1e-8,
    ):
        super().__init__(problem, max_iter, max_err)

    def solve_w_X(self, w, X0=None):
        """在给定 ω 求解 q / Solve R(q, ω, p) = 0 for q at the requested ω."""
        w = self.balance.scalar(w)
        if not is_finite(w) or w.item() <= 0:
            raise ValueError("frequency must be positive and finite")
        matrix, forcing = self.balance.matrix(w), self.balance.forcing(w)
        initial = (
            self._linear_seed(matrix, forcing) if X0 is None else self.balance.coefficients(X0)
        )

        def equations(q, jacobian):
            return self.balance.equilibrium(q, w, jacobian, matrix=matrix, forcing=forcing)

        scale = torch.full_like(initial, self._force_scale(forcing))
        return self._solve(initial, equations, scale, lambda _: True)

    def _solve(self, initial, equations, scale, admissible):
        solution, residual, iterations, message = self._correct(
            initial, equations, scale, admissible
        )
        info = self._record(residual, scale, iterations, message)
        if not info.converged:
            raise SolverError(info)
        return solution.detach()

    @timed("solver.peak")
    def solve_w_p_X(self, w, p, name, X0=None, DOF=0, *, harmonic=1):
        """定参数求驻点 / Solve [R; g] = 0 for (q, ω) at fixed p."""
        self.balance.harmonic_slice(DOF, harmonic)
        w, p = self.balance.scalar(w), self.balance.scalar(p)
        if not is_finite(w) or w.item() <= 0 or not is_finite(p):
            raise ValueError("require a positive finite frequency and finite parameter")
        forcing = self.balance.forcing(w)
        q = (
            self._linear_seed(self.balance.matrix(w), forcing)
            if X0 is None
            else self.balance.coefficients(X0)
        )
        state = torch.cat((q, w.reshape(1, 1)), dim=1)
        scale = torch.full_like(state, self._force_scale(forcing))
        scale[:, -1] = max(1.0, q.abs().max().item() ** 2)

        def equations(candidate, jacobian):
            return self.balance.peak_equilibrium(
                candidate[:, :-1],
                candidate[:, -1],
                (name, p),
                DOF,
                jacobian,
                vary_parameter=False,
                harmonic=harmonic,
            )

        result = self._solve(state, equations, scale, lambda candidate: candidate[0, -1] > 0)
        return result[:, -1], result[:, :-1]
