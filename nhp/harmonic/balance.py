"""实 Fourier 系数下的周期平衡 / Harmonic balance in real Fourier coordinates."""

from copy import copy
from dataclasses import dataclass
from numbers import Integral

import torch

from ..timing import timed
from .derivatives import directional_jacobian, stationarity_row
from .linear import DynamicStiffness, is_finite, solve_linear


@dataclass(frozen=True)
class HBConfig:
    """截断与求导 / Retain h=0,...,H and sample the period at Nt phases."""

    harmonics: int = 3
    samples: int = 512
    derivatives: str = "ad"

    def __post_init__(self):
        if not all(
            isinstance(n, Integral) and not isinstance(n, bool)
            for n in (self.harmonics, self.samples)
        ):
            raise ValueError("harmonics and samples must be integers")
        if self.harmonics < 0 or self.samples <= 2 * self.harmonics:
            raise ValueError("require harmonics >= 0 and samples > 2 * harmonics")


class HarmonicBalance:
    """周期响应的频域方程 / Fourier equilibrium of a periodic response.

    R(q, ω, p) = A(ω)q + F_N(q, p) - F_E(ω) = 0.
    q 为位移 Fourier 系数，p 为非线性力参数。F_N and F_E are the
    nonlinear and applied force coefficients, respectively.
    """

    def __init__(self, model, fl, fn, config=HBConfig(), *, timing_hook=None):
        from ..forces.projection import projection_for

        self.model, self.config = model, config
        self.Nf, self.Nh = model.Nf, config.harmonics + 1
        self.device, self.size = model.device, 2 * self.Nf * self.Nh
        self.linear = model.harmonics(self.Nh)
        self.fl = fl.bind(self.Nh, self.Nf, self.device) if hasattr(fl, "bind") else fl
        self.fn = fn
        dofs = torch.as_tensor(fn.DOF).reshape(-1)
        if (
            not len(dofs)
            or dofs.is_floating_point()
            or dofs.is_complex()
            or dofs.dtype == torch.bool
            or dofs.min() < 0
            or dofs.max() >= self.Nf
            or dofs.unique().numel() != len(dofs)
        ):
            raise ValueError("require distinct integer force DOFs in [0, Nf)")
        self.aft = projection_for(config.derivatives)(
            self.Nh, config.samples, self.Nf, fn, device=self.device, timing_hook=timing_hook
        )

    @property
    def timing_hook(self):
        return self.aft.timing_hook

    def validate_parameter(self, name):
        """只允许力律的标量物理参数 / Reject structural attributes and vectors."""
        names = getattr(self.fn, "parameters", ())
        if (
            name not in names
            or getattr(self.fn, name, None) is None
            or torch.as_tensor(getattr(self.fn, name)).numel() != 1
        ):
            raise ValueError(f"unknown or non-scalar force parameter {name!r}")

    def with_parameters(self, **parameters):
        """共享只读矩阵，每个工况重建力元和缓存 / Independent law and AFT state."""
        fn = copy(self.fn)
        for name, value in parameters.items():
            self.validate_parameter(name)
            tensor = torch.as_tensor(value, dtype=torch.float64, device=self.device)
            if tensor.numel() != 1 or not is_finite(tensor):
                raise ValueError(f"{name} must be a finite scalar")
            setattr(fn, name, tensor.item())
        return HarmonicBalance(self.model, self.fl, fn, self.config, timing_hook=self.timing_hook)

    def scalar(self, value):
        return torch.as_tensor(value, dtype=torch.double, device=self.device).detach().reshape(1)

    def coefficients(self, X):
        q = torch.as_tensor(X, dtype=torch.double, device=self.device).detach().reshape(1, -1)
        if q.shape[1] != self.size or not is_finite(q):
            raise ValueError("the seed must contain one finite value per Fourier coefficient")
        return q

    def forcing(self, w):
        return self.fl.get_f(w).detach().reshape(1, -1)

    @timed("solver.linear_model")
    def matrix(self, w):
        matrix = self.linear.get_A(w).detach()
        # sin(0θ) 恒为零。Constrain the dummy coefficient itself, even if K is
        # singular (e.g. a purely cubic attachment). Keep the physical DC block.
        if type(self.linear) is DynamicStiffness:
            slot = slice(self.Nf, 2 * self.Nf)
            matrix[:, slot, slot] = torch.eye(self.Nf, dtype=matrix.dtype, device=matrix.device)
        return matrix

    @timed("solver.equilibrium")
    def equilibrium(
        self,
        q,
        w,
        jacobian,
        *,
        parameter=None,
        frequency=False,
        vary_parameter=False,
        matrix=None,
        forcing=None,
    ):
        """返回残差及所需的 Jacobian 列 / Return R and columns of [R_q, R_ω, R_p].

        R_q = A + ∂F_N/∂q,  R_ω = A_ω q - F_E,ω,  R_p = ∂F_N/∂p.
        每个偏导固定其余变量。Each partial holds the other variables fixed.
        """
        if parameter is not None:
            name, value = parameter
            if not (jacobian and vary_parameter and value.is_leaf and value.requires_grad):
                value = value.detach().requires_grad_(jacobian and vary_parameter)
            self.fn.setfrom(name, value)

        # A fresh leaf preserves AFT's local derivatives without retaining
        # the computation graph of previous Newton iterates.
        q = q.detach().requires_grad_(jacobian)
        self.aft.process(q)
        displacement = q.detach().unsqueeze(-1)
        matrix = self.matrix(w) if matrix is None else matrix
        forcing = self.forcing(w) if forcing is None else forcing
        nonlinear = self.aft.get_vector().detach()
        residual = (matrix @ displacement).squeeze(-1) + nonlinear - forcing
        if not jacobian:
            return residual, None

        tangent = matrix + self.aft.get_jacobian().detach()
        if not (frequency or vary_parameter):
            return residual, tangent
        columns = [tangent]
        if frequency:
            forcing_w = self.fl.get_dfdw(w).detach().reshape(1, -1, 1)
            columns.append(self.linear.get_DADw(w).detach() @ displacement - forcing_w)
        if vary_parameter:
            columns.append(self.aft.get_vector(value).detach().reshape(1, self.size, 1))
        return residual, torch.cat(columns, dim=-1)

    @timed("solver.peak_equations")
    def peak_equilibrium(self, q, w, parameter, dof, jacobian, *, vary_parameter, harmonic=1):
        """Petrov 谐波幅值驻值条件 / Petrov's harmonic-amplitude stationarity condition.

        H = ‖Pq‖²/2,  J v = -R_ω,  g = (Pq)ᵀ(Pv) = dH/dω = 0.
        P 提取目标自由度和谐波的余弦、正弦系数，v 为定参数下的 q_ω。
        P selects the cosine/sine pair. J = R_q must be invertible to obtain v.
        """
        selected = self.harmonic_slice(dof, harmonic)
        if jacobian and vary_parameter:
            parameter = parameter[0], parameter[1].detach().requires_grad_(True)
        residual, derivatives = self.equilibrium(
            q,
            w,
            True,
            parameter=parameter,
            frequency=True,
            vary_parameter=jacobian and vary_parameter,
        )
        tangent = derivatives[:, :, : self.size]
        response_w = solve_linear(tangent, -derivatives[:, :, self.size : self.size + 1])

        gradient = torch.zeros_like(q)
        gradient[:, selected] = q[:, selected]
        stationarity = (gradient * response_w).sum(dim=1, keepdim=True)
        residual = torch.cat((residual, stationarity), dim=1)
        if not jacobian:
            return residual, None

        row = stationarity_row(
            self,
            q,
            w,
            parameter,
            selected,
            tangent,
            gradient,
            response_w,
            vary_parameter=vary_parameter,
        )
        return residual, torch.cat((derivatives, row), dim=1)

    @timed("solver.peak_curvature")
    def peak_curvature(self, w, p, X, name, DOF=0, *, harmonic=1):
        """定参数沿平衡支求幅值曲率 / Evaluate curvature along the equilibrium.

        d²H/dω² = g_q q_ω + g_ω.
        在光滑驻点，负曲率给出严格局部极大值。At a smooth stationary point,
        negative curvature identifies a strict local maximum.
        """
        w, p, q = self.scalar(w), self.scalar(p), self.coefficients(X)
        if not is_finite(w) or w.item() <= 0 or not is_finite(p):
            raise ValueError("require a positive finite frequency and finite parameter")
        _, derivative = self.peak_equilibrium(
            q,
            w,
            (name, p),
            DOF,
            True,
            vary_parameter=False,
            harmonic=harmonic,
        )
        response = solve_linear(derivative[:, :-1, :-1], -derivative[:, :-1, -1:])
        return (derivative[:, -1, :-1] * response).sum(dim=-1) + derivative[:, -1, -1]

    @timed("sensitivity.response")
    def response_derivatives(self, w, p, X, D_lu, names):
        """隐式响应灵敏度 / Implicit derivatives along a smooth equilibrium branch.

        J q_a = -R_a,  J q_ab = -[(D_a J)q_b + D_a R_b].
        第二项为 "X" 时，计算频域位移对一阶灵敏度的影响。
        A second name "X" returns ∂q_a/∂q at fixed parameters.
        """
        names = [names] if isinstance(names, str) else list(names)
        parameter_names = set(names) - {"w", "X"}
        if not 1 <= len(names) <= 2 or names[0] == "X" or len(parameter_names) > 1:
            raise ValueError(
                "differentiate with respect to frequency and at most one force parameter"
            )
        w = self.scalar(w)
        q = self.coefficients(X)
        parameter = (parameter_names.pop(), self.scalar(p)) if parameter_names else None
        _, derivatives = self.equilibrium(
            q, w, True, parameter=parameter, frequency=True, vary_parameter=parameter is not None
        )
        size = self.size
        tangent = derivatives[:, :, :size]

        def column(name):
            return size if name == "w" else size + 1

        def solve(rhs):
            if D_lu is None:
                return solve_linear(tangent, rhs)
            return torch.linalg.lu_solve(*D_lu, rhs).squeeze(-1)

        first_column = column(names[0])
        first = solve(-derivatives[:, :, first_column : first_column + 1])
        if len(names) == 1:
            return first

        changes = directional_jacobian(
            self, q, w, parameter, first, names[0], vary_parameter=parameter is not None
        )
        if names[1] == "X":
            second = solve(-changes[:, :, :size])
        else:
            second_column = column(names[1])
            other = solve(-derivatives[:, :, second_column : second_column + 1])
            rhs = changes[:, :, :size] @ other.unsqueeze(-1)
            rhs += changes[:, :, second_column : second_column + 1]
            second = solve(-rhs)
        self.equilibrium(q, w, False, parameter=parameter)
        return first, second

    def harmonic_slice(self, dof, harmonic):
        """Select the cosine and sine coefficients of one response component."""
        if not 1 <= harmonic < self.Nh or not 0 <= dof < self.Nf:
            raise ValueError("peak analysis requires a retained positive harmonic and a valid DOF")
        cosine = 2 * harmonic * self.Nf + dof
        return slice(cosine, cosine + self.Nf + 1, self.Nf)
