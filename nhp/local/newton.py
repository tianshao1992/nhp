"""局部 Newton 校正与求解诊断 / Newton correction and shared diagnostics."""

from dataclasses import dataclass

import torch

from ..harmonic import is_finite, solve_linear
from ..timing import measure, timed

_UNRESOLVED_PEAK = "target harmonic has zero or unrepresentable squared amplitude"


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


def _newton(initial, evaluate, scale, tol, max_iter, admissible, hook, *, refine_scale=None):
    """带残差下降线搜索的 Newton 法 / Newton with residual backtracking.

    J Δz = -r,  z_trial = z + αΔz,  φ(z) = ‖r(z)/scale‖₂.
    试步减半直至 φ(z_trial) ≤ (1 - 10⁻⁴α)φ(z)。
    Accept convergence once ‖r/scale‖∞ ≤ tol.
    A factored tangent can supply a callable rhs -> step with the shape of state.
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
            if refine_scale is None:
                return state, residual, iteration, "converged"
            # Keep the merit function fixed during each line search. A small
            # final response can require a stricter test than the initial one.
            rejection = refine_scale(state, scale)
            if rejection:
                return state, residual, iteration, rejection
            scaled = residual / scale
            if not is_finite(scaled):
                return state, residual, iteration, "non-finite scaled residual"
            if scaled.abs().max().item() <= tol:
                return state, residual, iteration, "converged"
        if iteration == max_iter:
            break

        try:
            _, jacobian = evaluate(state, True)
            with measure(hook, "solver.linear_solve"):
                if callable(jacobian):
                    correction = jacobian(-residual)
                    if correction.shape != state.shape:
                        raise ValueError("Linear correction must have the shape of the state")
                else:
                    if not is_finite(jacobian):
                        return state, residual, iteration, "non-finite Jacobian"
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

    @staticmethod
    def _peak_forces(forcing, selected):
        """Do not let a large static load mask imbalance in a driven harmonic."""
        largest = forcing.abs().max().item() or 1.0
        scale = torch.full_like(forcing, largest)
        scale[:, selected] = forcing[:, selected].abs().max().item() or largest
        return scale

    @staticmethod
    def _amplitude_squared(pair):
        value = pair.square().sum().item()
        if torch.finfo(pair.dtype).tiny <= value < float("inf"):
            return value
        return None

    def _peak_scale(self, pair):
        """Scale g = (Pq)ᵀ Pq_ω only by the selected harmonic, in the same units."""
        amplitude2 = self._amplitude_squared(pair)
        if amplitude2 is None:
            # No usable stationarity equation. Never return the previous success.
            scale = pair.new_ones((1, self.balance.size + 1))
            info = self._record(
                torch.full_like(scale, float("inf")),
                scale,
                0,
                _UNRESOLVED_PEAK,
                attempts=0,
            )
            raise SolverError(info)
        return amplitude2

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
    def _correct(self, initial, equations, scale, admissible, *, peak_pair=None):
        def refine(state, weights):
            value = self._amplitude_squared(peak_pair(state))
            if value is None:
                return _UNRESOLVED_PEAK
            i = self.balance.size
            weights[:, i].clamp_(max=value)

        return _newton(
            initial,
            equations,
            scale,
            self.max_err,
            self.max_iter,
            admissible,
            self.timing_hook,
            refine_scale=refine if peak_pair is not None else None,
        )

    def peak_curvature(self, w, p, X, name, DOF=0, *, harmonic=1):
        """Return the frequency curvature of half the squared harmonic amplitude."""
        return self.balance.peak_curvature(w, p, X, name, DOF, harmonic=harmonic)

    def solve2(self, w, p, X, D_lu, names):
        """Return implicit response derivatives at the supplied equilibrium."""
        return self.balance.response_derivatives(w, p, X, D_lu, names)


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
        return self._fixed(w, X0)

    def _fixed(self, w, X0, *, selected=None, parameter=None):
        w = self.balance.scalar(w)
        if not is_finite(w) or w.item() <= 0:
            raise ValueError("frequency must be positive and finite")
        matrix, forcing = self.balance.matrix(w), self.balance.forcing(w)
        initial = (
            self._linear_seed(matrix, forcing) if X0 is None else self.balance.coefficients(X0)
        )

        # TimeCollocation implements fixed-frequency balance only. Parameter
        # overrides belong exclusively to the harmonic peak bootstrap.
        options = dict(matrix=matrix, forcing=forcing)
        if parameter is not None:
            options["parameter"] = parameter

        def equations(q, jacobian):
            return self.balance.equilibrium(q, w, jacobian, **options)

        scale = (
            torch.full_like(initial, self._force_scale(forcing))
            if selected is None
            else self._peak_forces(forcing, selected)
        )
        return self._solve(initial, equations, scale, lambda _: True)

    def _solve(self, initial, equations, scale, admissible, *, peak_pair=None):
        solution, residual, iterations, message = self._correct(
            initial, equations, scale, admissible, peak_pair=peak_pair
        )
        info = self._record(residual, scale, iterations, message)
        if not info.converged:
            raise SolverError(info)
        return solution.detach()

    @timed("solver.peak")
    def solve_w_p_X(self, w, p, name, X0=None, DOF=0, *, harmonic=1):
        """定参数求驻点 / Solve [R; g] = 0 for (q, ω) at fixed p."""
        selected = self.balance.harmonic_slice(DOF, harmonic)
        w, p = self.balance.scalar(w), self.balance.scalar(p)
        if not is_finite(w) or w.item() <= 0 or not is_finite(p):
            raise ValueError("require a positive finite frequency and finite parameter")
        forcing = self.balance.forcing(w)
        q = (
            self._linear_seed(self.balance.matrix(w), forcing)
            if X0 is None
            else self.balance.coefficients(X0)
        )
        if not q[:, selected].any():
            # A higher harmonic can be absent from the linear seed yet generated
            # by the nonlinearity. Balance at the requested p before scaling g.
            q = self._fixed(w, q, selected=selected, parameter=(name, p))
        state = torch.cat((q, w.reshape(1, 1)), dim=1)
        scale = torch.empty_like(state)
        scale[:, :-1] = self._peak_forces(forcing, selected)
        scale[:, -1] = self._peak_scale(q[:, selected])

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

        result = self._solve(
            state,
            equations,
            scale,
            lambda candidate: candidate[0, -1] > 0,
            peak_pair=lambda candidate: candidate[:, selected],
        )
        return result[:, -1], result[:, :-1]
