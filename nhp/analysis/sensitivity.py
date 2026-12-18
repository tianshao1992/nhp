"""规则谐波平衡分支的灵敏度 / Response sensitivity along a regular HB branch."""

from contextlib import contextmanager
from math import pi

import torch
from scipy.optimize import brentq

from ..timing import timed


@contextmanager
def _force_parameters(problem, names, X, values=None):
    """Differentiate scalar force parameters without changing the caller's model."""
    force = problem.fn
    original = {}
    parameters = {}
    values = {} if values is None else values
    try:
        for name in dict.fromkeys(names):
            problem.validate_parameter(name)
            original[name] = getattr(force, name)
            value = torch.as_tensor(
                values.get(name, original[name]), dtype=X.dtype, device=X.device
            )
            if value.numel() != 1:
                raise ValueError(f"Sensitivity parameter {name!r} must be scalar")
            parameter = value.detach().clone().reshape(1).requires_grad_(True)
            setattr(force, name, parameter)
            parameters[name] = parameter
        yield parameters
    finally:
        for name, value in original.items():
            setattr(force, name, value)


class SensitivitySolver:
    """周期响应的隐式灵敏度 / Implicit derivatives of a forced response.

    R(X, ω, p) = A(ω)X + F_N(X, p) - F_E(ω),  J = R_X.
    要求 J 非奇异。二阶导数要求局部响应光滑，接触状态序列保持不变。
    J is singular at a fold. Second derivatives require a locally smooth
    response with the same sequence of contact states.
    """

    def __init__(self, problem):
        self.problem = problem
        self.linear = problem.linear
        self.aft = problem.aft
        self.timing_hook = problem.timing_hook
        self.Nf, self.Nh = problem.Nf, problem.Nh

    def _tangent(self, w, X):
        self.aft.process(X)
        return (self.problem.matrix(w) + self.aft.get_jacobian()).detach()

    def _first_partial(self, w, X, name, parameters):
        if name == "w":
            # 不平衡力随频率变化 / R_ω = A_ω X − F_E,ω.
            load_w = self.problem.fl.get_dfdw(w).reshape_as(X)
            return (self.linear.get_DADw(w) @ X.unsqueeze(-1)).squeeze(-1) - load_w
        return self.aft.get_vector(parameters[name])

    def _mixed_partial(self, w, name, parameters):
        if name == "w":
            return self.linear.get_DADw(w).detach()
        return self.aft.get_parameter_jacobian(parameters[name]).detach()

    @timed("sensitivity.first")
    def solve1(self, w, X, name):
        """一阶响应导数 / First response derivative from J X_p = -R_p."""
        X = X.detach().reshape(1, -1).requires_grad_(True)
        with _force_parameters(self.problem, () if name == "w" else (name,), X) as parameters:
            jacobian = self._tangent(w, X)
            partial = self._first_partial(w, X, name, parameters)
            dXdp = torch.linalg.solve(jacobian, -partial.detach().unsqueeze(-1)).squeeze(-1)
        return dXdp

    @timed("sensitivity.second")
    def solve2(self, w, X, names):
        """复用 J 的 LU 分解求二阶响应导数 / Reuse the LU factors for X_pq.

        J X_pq = -[R_pq + R_Xq X_p + R_Xp X_q + R_XX[X_p, X_q]].
        第二项为 "X" 时，返回一阶响应导数对试探 Fourier 系数的偏导。
        A second name "X" gives the coefficient Jacobian of X_p.
        """
        first, second = names
        if first == "X":
            raise ValueError(
                "The first derivative must be with respect to frequency or a force parameter"
            )
        X = X.detach().reshape(1, -1).requires_grad_(True)
        names_to_set = [name for name in (first, second) if name not in ("w", "X")]
        with _force_parameters(self.problem, names_to_set, X) as parameters:
            lu, pivots = torch.linalg.lu_factor(self._tangent(w, X))
            R_p = self._first_partial(w, X, first, parameters)
            X_p = torch.linalg.lu_solve(lu, pivots, -R_p.detach().unsqueeze(-1))
            R_Xp = self._mixed_partial(w, first, parameters)
            R_XX_Xp = self.aft.get_jacobian(vec2=X_p.squeeze(-1)).detach()
            if second == "X":
                # Differentiate J X_p + R_p = 0 with respect to the trial X.
                dX_p_dX = torch.linalg.lu_solve(lu, pivots, -(R_Xp + R_XX_Xp))
                return X_p.squeeze(-1), dX_p_dX

            if first == second:
                X_q, R_Xq = X_p, R_Xp
            else:
                R_q = self._first_partial(w, X, second, parameters)
                X_q = torch.linalg.lu_solve(lu, pivots, -R_q.detach().unsqueeze(-1))
                R_Xq = self._mixed_partial(w, second, parameters)

            if first == second == "w":
                load_ww = self.problem.fl.get_d2fdw2(w).reshape_as(X_p)
                R_pq = self.linear.get_D2ADw2(w) @ X.unsqueeze(-1) - load_ww
            elif "w" in (first, second):
                R_pq = torch.zeros_like(X_p)
            else:
                R_pq = self.aft.get_vector([parameters[first], parameters[second]]).unsqueeze(-1)

            rhs = R_pq.detach() + R_Xq @ X_p + (R_Xp + R_XX_Xp) @ X_q
            X_pq = torch.linalg.lu_solve(lu, pivots, -rhs)
        return X_p.squeeze(-1), X_pq.squeeze(-1)

    def _waveform(self, X, dof, phase, order=0):
        coefficients = X.detach().reshape(self.Nh, 2, self.Nf)[:, :, dof]
        harmonics = torch.arange(self.Nh, dtype=X.dtype, device=X.device)
        angle = harmonics * phase + order * pi / 2
        return torch.sum(
            harmonics**order
            * (coefficients[:, 0] * torch.cos(angle) + coefficients[:, 1] * torch.sin(angle))
        )

    def _peak_phase(self, X, series, dof, absolute):
        index = int(torch.argmax(series.abs() if absolute else series))
        sign = -1 if absolute and series[index] < 0 else 1
        step = 2 * pi / len(series)
        phase = index * step

        def slope(angle):
            return sign * float(self._waveform(X, dof, angle, 1))

        if slope(phase - step) >= 0 >= slope(phase + step):
            phase = brentq(slope, phase - step, phase + step, xtol=1e-13)
        return phase, sign

    @timed("sensitivity.waveform_first")
    def sen1_cal(self, X, dXdp, DOFs=(0,), *, absolute=True):
        """波形峰值一阶导数 / First derivative at a waveform peak phase θ*.

        x_θ(θ*) = 0,  d[s·x(θ*)]/dp = s·x_p(θ*).
        取绝对峰值时 s = sign(x(θ*))。A signed maximum uses s = 1.
        """
        x = self.aft.freq_time(X).detach()
        S1 = []
        for D in DOFs:
            phase, sign = self._peak_phase(X, x[D], D, absolute)
            S1.append(sign * self._waveform(dXdp, D, phase))
        return S1

    @timed("sensitivity.waveform_second")
    def sen2_cal(self, X, dXdp, d2Xdp1dp2, DOFs=(0,), *, dXdp2=None, absolute=True):
        """孤立波形峰值的二阶导数 / Second derivative at an isolated waveform peak.

        d²[s·x(θ*)]/dpdq = s·(x_pq - x_θp x_θq/x_θθ),  x_θθ ≠ 0.
        各项都在峰值相位求值，校正项来自峰值相位随参数移动。
        For mixed derivatives supply the second direction through dXdp2.
        """
        x = self.aft.freq_time(X).detach()
        dXdp2 = dXdp if dXdp2 is None else dXdp2
        S2 = []
        for D in DOFs:
            phase, sign = self._peak_phase(X, x[D], D, absolute)
            curvature = self._waveform(X, D, phase, 2)
            threshold = torch.finfo(X.dtype).eps * x[D].abs().max()
            if abs(curvature) <= threshold:
                raise ValueError("Peak sensitivity is undefined at zero waveform curvature")
            slope_p = self._waveform(dXdp, D, phase, 1)
            slope_q = self._waveform(dXdp2, D, phase, 1)
            mixed = self._waveform(d2Xdp1dp2, D, phase)
            S2.append(sign * (mixed - slope_p * slope_q / curvature))
        return S2
