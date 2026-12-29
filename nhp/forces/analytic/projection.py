"""Harmonic-balance force projections with explicit local derivatives."""

from functools import partial

import numpy as np
import torch

from ...timing import measure, timed
from .. import CoupledCubic, Cubic, DoubleGap, Friction, Gap, Rub
from ..projection import HarmonicProjection
from . import cubic, friction, gap, sampled, sampled_friction


class DeriveAFT(HarmonicProjection):
    """用手推公式计算非线性力和导数。Project forces with explicit derivatives.

    局部公式返回力、Jacobian 和 Jacobian 的方向导数。
    Local kernels evaluate F, J = ∂F/∂[X, p], and D_v J using float64 NumPy.
    The assembled results are returned as Torch tensors on the coefficient device.
    """

    def __init__(self, Nh, Nt, Nf, force, device=torch.device("cpu"), *, timing_hook=None):
        super().__init__(Nh, Nt, Nf, force, device=device, timing_hook=timing_hook)
        self._uses_fft_samples = False
        self._can_reuse_events = False
        self._local_projection = None
        prepare = getattr(force, "prepare_analytic", None)
        if callable(prepare):
            self._prepare = prepare
            self._uses_fft_samples = getattr(force, "uses_fft_samples", False)
            return
        if isinstance(force, Friction):
            self._uses_fft_samples = force.integration == "aft"
            self._can_reuse_events = type(force) is Friction and force.integration == "event"
            prepare = sampled_friction.prepare if self._uses_fft_samples else friction.prepare
            self._prepare = partial(prepare, force)
            return
        for law, prepare, uses_fft_samples in (
            (Cubic, cubic.prepare, False),
            (Gap, gap.prepare, False),
            (DoubleGap, gap.prepare_double_gap, True),
            (Rub, sampled.prepare_rub, True),
            (CoupledCubic, sampled.prepare_coupled_cubic, True),
        ):
            if isinstance(force, law):
                self._prepare = partial(prepare, force)
                self._uses_fft_samples = uses_fft_samples
                self._can_reuse_events = type(force) in (Gap, DoubleGap)
                return
        raise TypeError(f"no analytic projection registered for {type(force).__name__}")

    @torch.no_grad()
    def process(self, X):
        self.dFdX = None
        self.x_freq = X.detach()
        pairs = self._harmonic_pairs(self.x_freq)
        # Event laws project from harmonics. Reconstruct diagnostic samples on demand.
        event = self._can_reuse_events and self.force.integration == "event"
        self._history = None if event else self._sampled_history(pairs)
        local = pairs.cpu().numpy()
        reuse = (
            event
            and hasattr(self._local_projection, "matches")
            and self._local_projection.matches(self.force, local)
        )
        with measure(self.timing_hook, "aft.reuse_force" if reuse else "aft.project_force"):
            if not reuse:
                kwargs = (
                    {"displacement": self.x_time} if self._uses_fft_samples and not event else {}
                )
                self._local_projection = self._prepare(local, self.Nt, **kwargs)
            # 残差与切线共用一次事件定位。Reassemble even on a hit: DOFs can move.
            self._store_force(pairs, pairs.new_tensor(self._local_projection.force))

    @torch.no_grad()
    def _time_history(self):
        if self._history is None:
            state = self._local_projection
            pairs = self.f_freq.new_tensor(state.pairs)
            self._history = self._sampled_history(pairs, law=state.saved_law(self.force))
        return self._history

    @property
    def x_time(self):
        return self._time_history()[0]

    @property
    def f_time(self):
        return self._time_history()[1]

    def _parameter_column(self, parameter):
        for index, name in enumerate(self._local_projection.parameters):
            matches = (
                name == parameter
                if isinstance(parameter, str)
                else self.force.getfrom(name) is parameter
            )
            if matches:
                return self._force_indices.numel() + index
        raise ValueError("use a supported scalar force parameter or its current tensor")

    def _force_tensor(self, values):
        return self.f_freq.new_tensor(values)

    def _assemble_jacobian(self, jacobian, parameter_column=None):
        # S 选取局部自由度，位移切线装配为 Sᵀ J_local S。
        # The selection S maps global coefficients to active DOFs, so J = Sᵀ J_local S.
        size = self._force_indices.numel()
        local = self._force_tensor(jacobian[:, :size]).unsqueeze(0)
        rows = local.new_zeros(1, size, self.f_freq.numel())
        rows = rows.index_copy(2, self._force_indices, local)
        if parameter_column is not None:
            column = self._force_tensor(jacobian[:, parameter_column]).reshape(1, size, 1)
            rows = torch.cat((rows, column), dim=2)
        return self._scatter_force(rows)

    def _local_jacobian_direction(self, vec=None, parameter_column=None, change=0.0):
        size = self._force_indices.numel()
        direction = np.zeros(size + len(self._local_projection.parameters))
        if vec is not None:
            if vec.numel() != self.f_freq.numel():
                raise ValueError("the coefficient-space direction has an incompatible size")
            direction[:size] = (
                vec.detach().reshape(-1).index_select(0, self._force_indices).cpu().numpy()
            )
        if parameter_column is not None:
            direction[parameter_column] = change
        return self._local_projection.directional(direction)

    def get_vector(self, var=None):
        if var is None:
            return self.f_freq
        variables = var if isinstance(var, (list, tuple)) else (var,)
        stage = "aft.parameter_first" if len(variables) == 1 else "aft.parameter_higher"
        with measure(self.timing_hook, stage):
            if len(variables) == 1:
                column = self._local_projection.jacobian[:, self._parameter_column(variables[0])]
            elif len(variables) == 2:
                derivative = self._local_jacobian_direction(
                    parameter_column=self._parameter_column(variables[1]), change=1.0
                )
                column = derivative[:, self._parameter_column(variables[0])]
            else:
                raise ValueError("analytic force derivatives support one or two parameter names")
            return self._scatter_force(self._force_tensor(column).reshape(1, -1))

    def get_jacobian(self, vec1=None, vec2=None):
        if vec1 is not None:
            raise ValueError("use get_parameter_jacobian(var) for a mixed force derivative")
        if vec2 is not None:
            with measure(self.timing_hook, "aft.directional_derivative"):
                return self._assemble_jacobian(self._local_jacobian_direction(vec2))
        if self.dFdX is None:
            with measure(self.timing_hook, "aft.jacobian"):
                self.dFdX = self._assemble_jacobian(self._local_projection.jacobian)
        return self.dFdX

    @timed("aft.mixed_derivative")
    def get_parameter_jacobian(self, var):
        derivative = self._local_jacobian_direction(
            parameter_column=self._parameter_column(var), change=1.0
        )
        return self._assemble_jacobian(derivative)

    def _directional_jacobian(self, vec, var=None, change=0.0):
        parameter_column = None if var is None else self._parameter_column(var)
        derivative = self._local_jacobian_direction(vec, parameter_column, change)
        return self._assemble_jacobian(derivative, parameter_column)

    @timed("aft.directional_derivative")
    def get_directional_jacobian(self, vec, var=None, change=0.0):
        """沿 (vec, change) 求 [F_X, F_p] 的方向导数。

        Return D_(vec,change) [F_X, F_p]. With no var, return only D_vec F_X.
        """
        return self._directional_jacobian(vec, var, change)

    @timed("aft.hessian_row")
    def get_hessian_row(self, multiplier, direction, var=None):
        # 交换光滑区的混合偏导后，收缩 λᵀ D_v [F_X, F_p]。
        # Smooth mixed partials give ∂(λᵀ F_X v)/∂[X, p] = λᵀ D_v [F_X, F_p].
        derivative = self._directional_jacobian(direction, var)
        row = (multiplier.unsqueeze(1) @ derivative).squeeze(1)
        return (row,) if var is None else (row[:, :-1], row[:, -1:])
