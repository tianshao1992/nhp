"""线性多自由度系统的实 Fourier 坐标 / Linear dynamics in real Fourier coordinates.

θ = ωt,  x(θ) = a₀ + Σₕ [aₕ cos(hθ) + bₕ sin(hθ)].
每阶按 [aₕ, bₕ] 排列，保留直流正弦占位。The DC sine slot is a placeholder.
"""

from copy import copy
from dataclasses import dataclass
from math import tau
from numbers import Integral

import torch
from scipy.linalg import eigvalsh

from .forces.projection import projection_for
from .timing import timed


class Model:
    """物理坐标中的 Mẍ + Cẋ + Kx / Physical matrices independent of harmonic order."""

    def __init__(self, *, K, C, M, device="cpu", max_matrix_bytes=None):
        self.device = torch.device(device)
        self.max_matrix_bytes = max_matrix_bytes

        def matrix(value):
            if torch.as_tensor(value).is_complex():
                raise ValueError("physical matrices must be real")
            a = torch.as_tensor(value, dtype=torch.float64, device=self.device)
            return a.reshape(1, 1) if a.ndim == 0 else a

        self.K, self.C, self.M = map(matrix, (K, C, M))
        shape = self.K.shape
        if (
            len(shape) != 2
            or shape[0] == 0
            or shape[0] != shape[1]
            or self.C.shape != shape
            or self.M.shape != shape
        ):
            raise ValueError("M, C and K must be nonempty square matrices of the same size")
        if not all(is_finite(a) for a in (self.K, self.C, self.M)):
            raise ValueError("physical matrices must be finite")
        self.Nf = shape[0]

    def harmonics(self, Nh):
        """为每个 Fourier 阶次生成线性算子 / Nh counts DC and positive orders."""
        return DynamicStiffness(self, Nh)

    def natural_frequencies(self):
        """无阻尼固有频率 / Solve Kφ = (2πf)²Mφ and return f in Hz."""
        return eigvalsh(self.K.detach().cpu().numpy(), self.M.detach().cpu().numpy()) ** 0.5 / tau


class DynamicStiffness:
    """实 Fourier 动刚度与 Hill 扰动 / Real Fourier and Hill operators."""

    def __init__(self, model, Nh):
        if not isinstance(Nh, Integral) or isinstance(Nh, bool) or Nh < 1:
            raise ValueError("Nh must be a positive integer including DC")
        self.K, self.C, self.M = model.K, model.C, model.M
        Nf = model.Nf
        size = 2 * int(Nh) * Nf
        if model.max_matrix_bytes is not None and 8 * size**2 > model.max_matrix_bytes:
            raise MemoryError(
                f"one {size} x {size} HB matrix needs {8 * size**2:,} bytes. "
                "Project the model first or increase max_matrix_bytes."
            )
        self.device = model.device
        self.Nh, self.Nf = Nh, Nf
        harmonics = torch.arange(Nh, device=self.device)
        self._harmonic = harmonics[:, None, None].to(torch.float64)
        self._cosine = 2 * Nf * harmonics[:, None] + torch.arange(Nf, device=self.device)
        self._sine = self._cosine + Nf

    def _assemble(self, diagonal, coupling=None):
        """每阶组装 [[D, G], [-G, D]] / Assemble one block per harmonic.

        正弦与余弦的导数决定非对角块的符号。
        The time derivative maps (aₕ, bₕ) to hω(bₕ, -aₕ).
        """
        size = 2 * self.Nh * self.Nf
        matrix = torch.zeros((size, size), dtype=torch.float64, device=self.device)
        cos, sin = self._cosine, self._sine
        diagonal = diagonal.to(matrix)
        matrix[cos[:, :, None], cos[:, None, :]] = diagonal
        matrix[sin[:, :, None], sin[:, None, :]] = diagonal
        if coupling is not None:
            coupling = coupling.to(matrix)
            matrix[cos[:, :, None], sin[:, None, :]] = coupling
            matrix[sin[:, :, None], cos[:, None, :]] = -coupling
        return matrix

    def get_A(self, w):
        """线性平衡块 / Dynamic stiffness, D = K - (hω)²M and G = hωC."""
        h = self._harmonic
        diagonal = self.K - self.M * (h.square() * w * w)
        coupling = self.C * (h * w)
        return self._assemble(diagonal, coupling).unsqueeze(0)

    def get_DADw(self, w):
        """频率切线 / First derivative, D_ω = -2h²ωM and G_ω = hC."""
        h = self._harmonic
        return self._assemble(-self.M * (h.square() * w) * 2, self.C * h).unsqueeze(0)

    def get_D2ADw2(self, w):
        """频率曲率 / Second derivative, D_ωω = -2h²M and G_ωω = 0."""
        return self._assemble(-2 * self.M * self._harmonic.square()).unsqueeze(0)

    def get_B(self, w):
        """Hill 扰动块 / λ and λ² blocks after d/dt → d/dt + λ.

        B₁ = C + 2M(d/dt),  B₂ = M, with the time derivative in Fourier form.
        """
        B1 = self._assemble(self.C, (2 * self._harmonic * w) * self.M)
        B2 = self._assemble(self.M)
        return B1.detach(), B2.detach()

    def get_DBDw(self, w):
        """B₁ 的频率导数 / Frequency derivative of B₁, with G_ω = 2hM."""
        dB1 = self._assemble(torch.zeros_like(self.C), (2 * self._harmonic) * self.M)
        return dB1.detach()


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


def solve_linear(matrix, rhs):
    """先缩放行和列，再求解 A x = b / Equilibrate rows and columns.

    Solve (D_r⁻¹ A D_c⁻¹)y = D_r⁻¹ b and recover x = D_c⁻¹ y.
    D_r、D_c 取对应方向的最大绝对值。Column norms use the row-scaled matrix.
    """
    tiny = torch.finfo(matrix.dtype).tiny
    row = matrix.abs().amax(dim=-1, keepdim=True).clamp_min(tiny)
    matrix = matrix / row
    column = matrix.abs().amax(dim=-2, keepdim=True).clamp_min(tiny)
    correction = torch.linalg.solve(matrix / column, rhs / row)
    return (correction / column.transpose(-1, -2)).squeeze(-1)


def is_finite(values):
    return bool(torch.isfinite(values).all())


class HarmonicBalance:
    """周期响应的频域方程 / Fourier equilibrium of a periodic response.

    R(q, ω, p) = A(ω)q + F_N(q, p) - F_E(ω) = 0.
    q 为位移 Fourier 系数，p 为非线性力参数。F_N and F_E are the
    nonlinear and applied force coefficients, respectively.
    """

    def __init__(self, model, fl, fn, config=HBConfig(), *, timing_hook=None):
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

        # 伴随方程 / The adjoint satisfies Jᵀ λ = ∇H.
        # dg = (Pv)ᵀ(P dq) - λᵀ[(dJ)v + dR_ω].
        # 二阶项只需计算标量收缩 / Contract second derivatives with v and λ.
        multiplier = solve_linear(tangent.transpose(-1, -2), gradient.unsqueeze(-1))
        a_w = self.linear.get_DADw(w).detach()
        nonlinear_row = self.aft.get_hessian_row(
            multiplier,
            response_w,
            parameter[1] if vary_parameter else None,
        )

        row_q = -(multiplier.unsqueeze(1) @ a_w).squeeze(1) - nonlinear_row[0]
        row_q[:, selected] += response_w[:, selected]
        row_w = -(multiplier.unsqueeze(1) @ a_w @ response_w.unsqueeze(-1)).sum()
        if hasattr(self.aft, "get_directional_jacobian"):
            row_w -= (multiplier.unsqueeze(1) @ self._analytic_frequency_second(w, q)).sum()
        else:
            get_curvature = getattr(self.linear, "get_D2ADw2", None)
            if get_curvature is None:
                row_w -= self.aft.frequency_derivative(
                    lambda omega: (
                        multiplier.unsqueeze(1) @ self.linear.get_DADw(omega) @ q.unsqueeze(-1)
                    ).sum(),
                    w,
                )
            else:
                row_w -= (
                    multiplier.unsqueeze(1) @ get_curvature(w).detach() @ q.unsqueeze(-1)
                ).sum()
            row_w += self.aft.frequency_derivative(
                lambda omega: (multiplier * self.fl.get_dfdw(omega).reshape_as(q)).sum(),
                w,
            )
        columns = [row_q, row_w.reshape(1, 1)]
        if vary_parameter:
            columns.append(-nonlinear_row[1].reshape(1, 1))
        row = torch.cat(columns, dim=1).unsqueeze(1).detach()
        return residual, torch.cat((derivatives, row), dim=1)

    def _analytic_frequency_second(self, w, q):
        """固定 q 的频率二阶偏导 / R_ωω = A_ωω q - F_E,ωω at fixed q."""
        matrix_second = getattr(self.linear, "get_D2ADw2", None)
        forcing_second = getattr(self.fl, "get_d2fdw2", None)
        if matrix_second is None or forcing_second is None:
            raise ValueError("analytic frequency curvature requires get_D2ADw2 and get_d2fdw2")
        return matrix_second(w).detach() @ q.unsqueeze(-1) - forcing_second(w).detach().reshape(
            1, -1, 1
        )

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

    def _directional_jacobian(self, q, w, parameter, response, direction, *, vary_parameter):
        """沿平衡支切向求导 / Differentiate [R_q, R_ω, R_p] along the response.

        D_a = ∂_a + q_a · ∂_q,  a ∈ {ω, p}.
        解析后端直接求方向导数。The analytic backend uses directional derivatives.
        The AD backend uses centered differences of the assembled Jacobian.
        """
        analytic = getattr(self.aft, "get_directional_jacobian", None)
        if analytic is not None:
            name = parameter[0] if vary_parameter else None
            in_frequency = direction == "w"
            nonlinear = analytic(response, name, change=0.0 if in_frequency else 1.0)
            a_w = self.linear.get_DADw(w).detach()
            row_q = nonlinear[:, :, : self.size]
            row_w = a_w @ response.unsqueeze(-1)
            if in_frequency:
                row_q = row_q + a_w
                row_w = row_w + self._analytic_frequency_second(w, q)
            return torch.cat((row_q, row_w, nonlinear[:, :, self.size :]), dim=-1)

        eps = torch.finfo(q.dtype).eps ** (1.0 / 3.0)
        value = w if direction == "w" else parameter[1]
        interval = eps * max(1.0, abs(value.item()), q.abs().max().item())
        interval /= max(1.0, response.abs().max().item())
        if direction == "w":
            interval = min(interval, w.item() / 4.0)

        def at(delta):
            frequency = w + delta if direction == "w" else w
            varied = parameter if direction == "w" else (parameter[0], value + delta)
            _, derivative = self.equilibrium(
                q + delta * response,
                frequency,
                True,
                parameter=varied,
                frequency=True,
                vary_parameter=vary_parameter,
            )
            return derivative

        return (at(interval) - at(-interval)) / (2 * interval)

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

        changes = self._directional_jacobian(
            q, w, parameter, first, names[0], vary_parameter=parameter is not None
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
