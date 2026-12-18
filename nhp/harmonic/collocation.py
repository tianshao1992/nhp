"""定频时域配点 / Odd-grid, high-dimensional harmonic balance (HDHB)."""

from math import pi, tau
from numbers import Integral

import torch

from ..loads import HarmonicLoad
from ..timing import timed
from .fourier import analyze, synthesize
from .model import Model


class TimeCollocation:
    """以各相位位移为未知量 / Solve for displacements on Nt = 2H + 1 phases.

    NewtonSolver(problem).solve_w_X(w) returns one flat row in phase-major order.
    Use history(X) for (Nt, Nf) samples and to_fourier(X) for the usual HB layout.
    The minimal grid aliases unresolved harmonics. Check convergence by increasing H.
    仅用于定频、无记忆力。事件积分、峰值和延拓使用原有谐波平衡路径。
    Custom laws with memory must declare history_dependent = True.
    """

    def __init__(self, model, fl, fn=None, *, harmonics=3, timing_hook=None):
        if type(model) is not Model or type(fl) is not HarmonicLoad:
            raise TypeError("TimeCollocation requires constant Model matrices and HarmonicLoad")
        if isinstance(harmonics, bool) or not isinstance(harmonics, Integral) or harmonics < 1:
            raise ValueError("harmonics must be a positive integer")
        if getattr(fn, "history_dependent", False) or getattr(fn, "integration", "aft") != "aft":
            raise ValueError("TimeCollocation requires sampled memoryless forces")
        if fn is not None and (not hasattr(fn, "DOF") or not callable(getattr(fn, "get_f", None))):
            raise TypeError("a sampled force must define DOF and get_f(x, dx, d2x)")

        self.model, self.fn, self.timing_hook = model, fn, timing_hook
        self.Nt, self.Nf = 2 * int(harmonics) + 1, model.Nf
        self.size = self.Nt * self.Nf
        if model.max_matrix_bytes is not None and 8 * self.size**2 > model.max_matrix_bytes:
            raise MemoryError("Project the model before building the dense collocation matrix")
        self.fl = fl.bind(2, self.Nf, model.device)
        index = torch.arange(self.Nt, device=model.device)
        self.phase = index.to(torch.float64) * (tau / self.Nt)

        # 奇数网格的相位微分 / D_ij = (-1)^(i-j) / [2 sin(π(i-j)/Nt)], D_ii = 0.
        delta = index[:, None] - index
        sine = torch.sin(delta.to(torch.float64) * (pi / self.Nt))
        self.D = ((0.5 - delta.remainder(2).double()) / sine.fill_diagonal_(1)).fill_diagonal_(0)
        self.D2 = self.D @ self.D
        if fn is not None:
            dofs = torch.as_tensor(fn.DOF, device=model.device).reshape(-1)
            if (
                dofs.dtype == torch.bool
                or dofs.is_floating_point()
                or dofs.is_complex()
                or not len(dofs)
                or dofs.min() < 0
                or dofs.max() >= self.Nf
                or dofs.unique().numel() != len(dofs)
            ):
                raise ValueError("require distinct integer force DOFs in [0, Nf)")
            self._slots = (index[:, None] * self.Nf + dofs.long()).flatten()

    def scalar(self, value):
        return (
            torch.as_tensor(value, dtype=torch.float64, device=self.model.device)
            .detach()
            .reshape(1)
        )

    def coefficients(self, X):
        """Newton 初值 / Accept one row or an array of displacement samples."""
        q = torch.as_tensor(X, dtype=torch.float64, device=self.model.device).detach()
        if (
            q.shape not in ((self.size,), (1, self.size), (self.Nt, self.Nf))
            or not torch.isfinite(q).all()
        ):
            raise ValueError("provide one finite sample per phase and physical DOF")
        return q.reshape(1, -1)

    def history(self, X):
        return self.coefficients(X).reshape(self.Nt, self.Nf)

    def to_fourier(self, X):
        return analyze(self.history(X).T).reshape(1, -1)

    @torch.no_grad()
    def forcing(self, w):
        pairs = self.fl.get_f(w).reshape(2, 2, self.Nf)
        return synthesize(pairs, self.Nt).T.reshape(1, -1)

    @timed("solver.linear_model")
    @torch.no_grad()
    def matrix(self, w):
        """时间微分 / dx/dt = ω D x, d²x/dt² = ω² D² x."""
        m = self.model
        eye = torch.eye(self.Nt, dtype=m.K.dtype, device=m.device)
        a = torch.kron(eye, m.K.contiguous())
        a += torch.kron(w * self.D, m.C.contiguous())
        a += torch.kron(w * w * self.D2, m.M.contiguous())
        return a.unsqueeze(0)

    @timed("solver.equilibrium")
    def equilibrium(self, q, w, jacobian, *, matrix=None, forcing=None):
        """R = A X + f(X, ω D X, ω² D² X) - F. Differentiate only active DOFs."""
        a = self.matrix(w) if matrix is None else matrix
        f = self.forcing(w) if forcing is None else forcing
        residual = (a @ q.unsqueeze(-1)).squeeze(-1) - f
        if self.fn is None:
            return residual, a if jacobian else None

        def local_force(samples):
            x = samples.reshape(self.Nt, -1)
            y = self.fn.get_f(x.T, (w * (self.D @ x)).T, (w * w * (self.D2 @ x)).T)
            if y.shape != x.T.shape:
                raise ValueError("get_f must return one force per active DOF and phase")
            return y.T.flatten()

        slots = self._slots
        local = q[0, slots]
        # 只对局部位移求导 / Do not retain parameter graphs across solver iterations.
        with torch.no_grad():
            residual[0, slots] += local_force(local)
        if not jacobian:
            return residual, None
        tangent = a.clone()
        tangent[0, slots[:, None], slots] += torch.autograd.functional.jacobian(
            local_force, local, vectorize=True
        )
        return residual, tangent
