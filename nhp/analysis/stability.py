"""周期轨道的 Hill 稳定性 / Hill stability along a periodic orbit."""

import numpy as np
import torch
from scipy.linalg import eig

from ..timing import timed
from .sensitivity import _force_parameters


class StabilitySolver:
    """从截断 Hill 谱选取物理模态 / Select physical Hill exponents.

    δx(t) = exp(λt) u(ωt),  μ = exp(λT),  T = 2π/ω.
    任一物理指数 Re(λ) > 0 时失稳。All Re(λ) < 0 gives exponential stability.
    要求力切线由瞬时位移决定。Stick-slip memory requires an extended
    time-domain return map. Check harmonic and grid refinement near transitions.
    """

    def __init__(self, problem):
        self.problem = problem
        self.linear = problem.linear
        self.aft = problem.aft
        self.timing_hook = problem.timing_hook
        self.Nf, self.Nh = problem.Nf, problem.Nh
        # 直流正弦项恒为零 / Drop the zero-harmonic sine slot from the pencil.
        self._physical = np.r_[np.arange(self.Nf), np.arange(2 * self.Nf, 2 * self.Nh * self.Nf)]

    def _check_force(self):
        if getattr(self.problem.fn, "history_dependent", False):
            raise NotImplementedError(
                "Hill stability does not include internal force history; use a time-domain return map"
            )

    def _blocks(self, w, X):
        self.aft.process(X)
        B0 = (self.linear.get_A(w) + self.aft.get_jacobian()).detach().squeeze(0)
        B1, B2 = self.linear.get_B(w)
        return B0, B1, B2

    def _physical_block(self, block):
        matrix = block.detach().cpu().numpy()
        return matrix[np.ix_(self._physical, self._physical)]

    def _pencil(self, B0, B1, B2):
        """把 Hill 二次特征值方程线性化 / Linearize the quadratic Hill problem.

        (B₀ + λB₁ + λ²B₂)v = 0,  B₀ = A + ∂F_N/∂X.
        With r = [v; λv], the linearized equation is A r = λ B r.
        """
        B0, B1, B2 = (self._physical_block(block) for block in (B0, B1, B2))
        identity = np.eye(len(B0), dtype=B0.dtype)
        zero = np.zeros_like(identity)
        A = np.block([[zero, identity], [B0, B1]])
        B = np.block([[identity, zero], [zero, -B2]])
        return A, B

    @timed("stability.eigenproblem")
    def _eigenproblem(self, A, B, *, left=False):
        return eig(A, B, left=left)

    @timed("stability.hill")
    def solve(self, w, X):
        """Return 2*Nf exponent pairs [Re, Im] and matching eigenvector columns."""
        self._check_force()
        X = X.detach().reshape(1, -1).requires_grad_(True)
        A, B = self._pencil(*self._blocks(w, X))
        la, vec = self._eigenproblem(A, B)
        omega = float(w.detach()) if torch.is_tensor(w) else float(w)
        la_r, la_i, index = self.pick_omega(la, vec, mode="mode_abs", omega=omega)
        d = 2 * self.Nh * self.Nf
        rows = np.r_[self._physical, d + self._physical]
        vectors = np.zeros((2 * d, len(index)), dtype=vec.dtype)
        vectors[rows] = vec[:, index]
        return np.column_stack((la_r, la_i)), vectors

    @timed("stability.sensitivity")
    def solve_sensitive(self, w, p, X, name):
        """沿平衡支求简单 Hill 特征值的导数 / Sensitivity of a simple exponent.

        λ_p = lᴴ(A_p - λ B_p)r / (lᴴBr),  B_p = 0 for fixed mass.
        lᴴ 为左特征向量的共轭转置，r 为右特征向量。The derivatives follow
        the equilibrium, so B₀,p includes the change in X.
        """
        self._check_force()
        X = X.detach().reshape(1, -1).requires_grad_(True)
        parameters_to_set = () if name == "w" else (name,)
        with _force_parameters(self.problem, parameters_to_set, X, {name: p}) as parameters:
            B0, B1, B2 = self._blocks(w, X)
            A, B = self._pencil(B0, B1, B2)
            la, left, right = self._eigenproblem(A, B, left=True)
            omega = float(w.detach()) if torch.is_tensor(w) else float(w)
            _, _, index = self.pick_omega(la, right, mode="mode_abs", omega=omega)

            if name == "w":
                dA = self.linear.get_DADw(w).detach().squeeze(0)
                # 外激励经 X_ω 影响切线 / B₀,ω includes F_XX X_ω.
                partial = dA @ X.T.detach() - self.problem.fl.get_dfdw(w).detach().reshape(-1, 1)
                dB1 = self.linear.get_DBDw(w)
            else:
                dFdp = self.aft.get_vector(parameters[name])
                partial = dFdp.detach().T
                dA = self.aft.get_parameter_jacobian(parameters[name]).detach().squeeze(0)
                dB1 = torch.zeros_like(B1)

            dXdp = torch.linalg.solve(B0, -partial).T
            dB0 = dA + self.aft.get_jacobian(vec2=dXdp).detach().squeeze(0)

        dB0, dB1 = self._physical_block(dB0), self._physical_block(dB1)
        zero = np.zeros_like(dB0)
        d_pencil = np.block([[zero, zero], [dB0, dB1]])
        derivatives = []
        for i in index:
            pencil_vector = B @ right[:, i]
            denominator = np.vdot(left[:, i], pencil_vector)
            scale = np.linalg.norm(left[:, i]) * np.linalg.norm(pencil_vector)
            if abs(denominator) <= 100 * np.finfo(float).eps * scale:
                raise np.linalg.LinAlgError("Ill-conditioned Hill exponent derivative")
            derivatives.append(np.vdot(left[:, i], d_pencil @ right[:, i]) / denominator)
        dladp = np.asarray(derivatives)
        return np.column_stack((dladp.real, dladp.imag))

    def _signed_fourier_modes(self, vec):
        """实基转为正负阶复 Fourier 系数 / Convert real pairs to signed harmonics.

        c_{±h} = (aₕ ∓ i bₕ)/2.  λ → λ + imω transfers energy between harmonics.
        """
        rows = vec.shape[0] // 2
        coefficients = vec[:rows]
        full = np.zeros((2 * self.Nh * self.Nf, vec.shape[1]), dtype=vec.dtype)
        if len(coefficients) == len(self._physical):
            full[self._physical] = coefficients
        else:
            full[self._physical] = coefficients[self._physical]
        full = full.reshape(self.Nh, 2, self.Nf, -1)
        positive = (full[1:, 0] - 1j * full[1:, 1]) / 2
        negative = (full[1:, 0] + 1j * full[1:, 1]) / 2
        return np.concatenate((negative[::-1], full[0, 0][None], positive), axis=0)

    def pick_omega(self, la, vec, mode="imag_abs", *, omega=None):
        """Order a raw spectrum, or select 2*Nf representatives when omega is given."""
        if mode not in ("imag_abs", "mode_abs"):
            raise ValueError(f"Unknown Hill spectrum ordering {mode!r}")
        if omega is None:
            index = np.argsort(np.abs(la.imag))
            return la[index].real, la[index].imag, index
        if not np.isfinite(omega) or omega <= 0:
            raise ValueError("Hill stability requires a positive, finite angular frequency")

        harmonics = np.arange(1 - self.Nh, self.Nh)
        signed = self._signed_fourier_modes(vec)
        energy = np.sum(np.abs(signed) ** 2, axis=1)
        total_energy = energy.sum(axis=0)
        valid = np.isfinite(la) & (total_energy > np.finfo(float).tiny)
        order = np.flatnonzero(valid)
        # 优先低阶能量集中的模态 / Favor modes concentrated near h = 0.
        score = harmonics**2 @ energy[:, order] / total_energy[order]
        order = order[np.lexsort((np.abs(la[order].imag), score))]

        def shifted_copy(i, j):
            difference = la[i] - la[j]
            shift = int(np.rint(difference.imag / omega))
            if shift == 0 or abs(shift) >= len(harmonics):
                return False
            # Truncation can split the two copies of a real negative multiplier.
            if abs(difference - 1j * shift * omega) > 5e-3 * omega:
                return False
            if shift > 0:
                first, second = signed[:-shift, :, i], signed[shift:, :, j]
            else:
                first, second = signed[-shift:, :, i], signed[:shift, :, j]
            overlap = abs(np.vdot(first, second)) / np.sqrt(total_energy[i] * total_energy[j])
            return overlap > 0.98

        selected = []
        for i in order:
            if not any(shifted_copy(i, j) for j in selected):
                selected.append(i)
            if len(selected) == 2 * self.Nf:
                break
        if len(selected) != 2 * self.Nf:
            raise np.linalg.LinAlgError("Could not separate the physical Hill spectrum")
        index = np.asarray(selected)
        index = index[np.lexsort((la[index].imag, np.abs(la[index].imag)))]
        return la[index].real, la[index].imag, index
