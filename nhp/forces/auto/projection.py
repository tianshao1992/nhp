"""Alternating frequency–time transform with automatic differentiation."""

import torch

from ...timing import measure, timed
from ..projection import HarmonicProjection


class AutoAFT(HarmonicProjection):
    """用 PyTorch 自动微分求非线性力切线。Differentiate the projected force F(X, p).

    事件力使用分段积分，其余力使用均匀相位采样后的 FFT。
    Event laws integrate over intervals. Other laws project uniform samples by FFT.
    """

    @torch.enable_grad()
    def process(self, X):
        self.dFdX = None
        self.x_freq = X if X.requires_grad else X.detach().requires_grad_(True)
        pairs = self._harmonic_pairs(self.x_freq)
        self.x_time, self.f_time = self._sampled_history(pairs)
        with measure(self.timing_hook, "aft.project_force"):
            project_fourier = getattr(self.force, "project_fourier", None)
            coefficients = project_fourier(pairs) if project_fourier is not None else None
            if coefficients is None:
                coefficients = self.time_freq(self.f_time)[: self.Nh]
            self._store_force(pairs, coefficients)

    @torch.enable_grad()
    def _differentiate_columns(self, variable, values):
        """Differentiate output columns, keeping the original input-first axes."""
        batch, output_count = values.shape
        if not variable.requires_grad:
            raise ValueError("the differentiation variable must require gradients")
        if not values.requires_grad:
            return variable.new_zeros((batch, variable.numel() // batch, output_count))

        # 用单位向量 eᵢ 求 VJP，Jᵀeᵢ 是第 i 个输出的梯度。分块限制 FFT 反向传播的内存。
        # Unit seeds give Jᵀeᵢ = ∇Fᵢ. Chunk the VJPs to bound memory in FFT backward.
        derivatives = []
        for start in range(0, output_count, 16):
            stop = min(start + 16, output_count)
            block_size = stop - start
            seeds = torch.eye(block_size, dtype=values.dtype, device=values.device)
            columns = values[:, start:stop].sum(dim=0)
            (gradient,) = torch.autograd.grad(
                columns,
                variable,
                grad_outputs=seeds,
                retain_graph=True,
                create_graph=True,
                allow_unused=True,
                is_grads_batched=True,
            )
            if gradient is None:
                gradient = variable.new_zeros((block_size, *variable.shape))
            derivatives.append(gradient.reshape(block_size, batch, -1))
        return torch.cat(derivatives, dim=0).movedim(0, -1)

    def _parameter_vector(self, var):
        force_coefficients = self._local_force
        parameters = var if isinstance(var, (list, tuple)) else (var,)
        for parameter in parameters:
            if not isinstance(parameter, torch.Tensor) or parameter.numel() != 1:
                raise ValueError("force parameter derivatives require scalar tensors")
            force_coefficients = self._differentiate_columns(parameter, force_coefficients).squeeze(
                1
            )
        return self._scatter_force(force_coefficients)

    @torch.enable_grad()
    def get_vector(self, var=None):
        if var is None:
            return self.f_freq
        higher = isinstance(var, (list, tuple)) and len(var) > 1
        stage = "aft.parameter_higher" if higher else "aft.parameter_first"
        with measure(self.timing_hook, stage):
            return self._parameter_vector(var)

    def _coefficient_jacobian(self):
        if self.dFdX is None:
            rows = self._differentiate_columns(self.x_freq, self._local_force).transpose(1, 2)
            self.dFdX = self._scatter_force(rows)
        return self.dFdX

    def _differentiate_force_vector(self, vector):
        if vector.numel() != self.f_freq.numel():
            raise ValueError("the force-space vector has an incompatible size")
        return self._differentiate_columns(self.x_freq, vector.reshape(1, -1)).transpose(1, 2)

    @torch.enable_grad()
    def get_jacobian(self, vec1=None, vec2=None):
        """返回 J = ∂F/∂X，行是力系数，列是位移系数。Return the force Jacobian J.

        vec1 gives ∂(vec1)/∂X for a force-space vector. vec2 gives ∂(J vec2)/∂X.
        在光滑区，第二种写法等价于沿 vec2 的 Jacobian 方向导数。
        In a smooth regime, the latter equals the directional derivative D_vec2 J.
        """
        if vec1 is not None and vec2 is not None:
            raise ValueError("provide only one Jacobian direction")
        if vec1 is not None:
            with measure(self.timing_hook, "aft.mixed_derivative"):
                return self._differentiate_force_vector(vec1)
        if vec2 is not None:
            with measure(self.timing_hook, "aft.directional_derivative"):
                if vec2.numel() != self.f_freq.numel():
                    raise ValueError("the coefficient-space direction has an incompatible size")
                local_jacobian = self._coefficient_jacobian().index_select(1, self._force_indices)
                product = local_jacobian @ vec2.detach().reshape(-1)
                derivative = self._differentiate_columns(self.x_freq, product).transpose(1, 2)
                return self._scatter_force(derivative)
        if self.dFdX is None:
            with measure(self.timing_hook, "aft.jacobian"):
                return self._coefficient_jacobian()
        return self.dFdX

    @torch.enable_grad()
    @timed("aft.mixed_derivative")
    def get_parameter_jacobian(self, var):
        """Return the mixed coefficient and parameter partial F_Xp."""
        return self._differentiate_force_vector(self._parameter_vector(var))

    @torch.enable_grad()
    @timed("aft.hessian_row")
    def get_hessian_row(self, multiplier, direction, var=None):
        """固定 λ 和 v，对 λᵀ F_X v 求导。Differentiate λᵀ F_X v with λ and v fixed."""
        inputs = (self.x_freq,) if var is None else (self.x_freq, var)
        zeros = tuple(torch.zeros_like(value) for value in inputs)
        nonlinear = self.f_freq
        if not nonlinear.requires_grad:
            return zeros
        (weighted,) = torch.autograd.grad(
            nonlinear, inputs[0], multiplier, create_graph=True, allow_unused=True
        )
        if weighted is None or not weighted.requires_grad:
            return zeros
        partials = torch.autograd.grad((weighted * direction).sum(), inputs, allow_unused=True)
        return tuple(zero if part is None else part for zero, part in zip(zeros, partials))

    @staticmethod
    @torch.enable_grad()
    def frequency_derivative(function, w):
        """频率项优先用 AD。Differentiate the frequency term by AD when tracked.

        未接入求导图的外力回调使用中心差分 [g(ω + h) - g(ω - h)]/(2h)。
        A callback outside the graph uses the centered difference.
        """
        omega = w.detach().requires_grad_(True)
        value = function(omega)
        if value.requires_grad:
            (derivative,) = torch.autograd.grad(value, omega, allow_unused=True)
            if derivative is not None:
                return derivative.squeeze()
        step = torch.finfo(w.dtype).eps ** (1.0 / 3.0) * max(1.0, w.item())
        step = min(step, w.item() / 4.0)
        return (function(w + step) - function(w - step)) / (2.0 * step)
