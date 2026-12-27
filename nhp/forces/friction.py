import math

import torch

from .base import Force


class Friction(Force):
    """周期 Jenkins 摩擦元件。Periodic Jenkins slider.

    法向接触力 N = max(N₀ + k_y y, 0)，指定法向载荷时用 a₀ sin(θ+φ) 替换 k_y y。
    N = max(N₀ + k_y y, 0), with a₀ sin(θ+φ) replacing k_y y for a prescribed load.
    """

    history_dependent = True

    parameters = ("kx", "ky", "n0", "mu", "a0")

    def __init__(
        self,
        DOF,
        kx,
        ky,
        n0,
        mu,
        a0=None,
        device=torch.device("cpu"),
        *,
        integration="aft",
        phase=0.0,
    ):
        if integration not in ("aft", "event"):
            raise ValueError("integration must be 'aft' or 'event'")
        self.integration = integration
        self.DOF = DOF
        self.kx = kx
        self.ky = ky
        self.n0 = n0
        self.mu = mu
        # 固定相位差（弧度）/ Offset of prescribed normal force relative to sin θ.
        if not math.isfinite(phase) or (a0 is None and phase != 0):
            raise ValueError("phase must be finite and applies only to a prescribed normal force")
        self.phase = float(phase)
        self.a0 = a0
        self.device = device

    @staticmethod
    def _scalar(value, reference):
        return torch.as_tensor(value, dtype=reference.dtype, device=reference.device).reshape(())

    def normal_basis(self):
        """sin(θ+φ) = sin φ cos θ + cos φ sin θ."""
        return math.sin(self.phase), math.cos(self.phase)

    def _normal_trial(self, u):
        preload = self._scalar(self.n0, u)
        if self.a0 is not None:
            phase = torch.arange(u.shape[-1], dtype=u.dtype, device=u.device)
            phase = phase * (math.tau / u.shape[-1])
            amplitude = self._scalar(self.a0, u)
            return preload + amplitude * torch.sin(phase + self.phase), preload
        return preload + self._scalar(self.ky, u) * u[1], preload

    def get_f(self, u, du, d2u):
        trial, preload = self._normal_trial(u)
        normal = torch.relu(trial).reshape(-1)
        shear = self._tangential_force(u[0], normal)
        if self.a0 is not None:
            return shear.unsqueeze(0)
        return torch.stack((shear, normal - torch.relu(preload)))

    def project_fourier(self, pairs):
        """Project the Jenkins force on continuous normal and slip intervals."""
        if self.integration != "event":
            return None
        from .auto.friction import _project

        prescribed = self.a0 is not None
        if pairs.shape[-1] != (1 if prescribed else 2):
            raise ValueError(
                "event friction needs a tangential DOF and, for coupled load, a normal DOF"
            )
        preload = self._scalar(self.n0, pairs)
        tangential_stiffness = self._scalar(self.kx, pairs)
        coefficient = self._scalar(self.mu, pairs)
        tangential = pairs[..., 0]
        zero = pairs.new_zeros(())
        if prescribed:
            # Keep the prescribed first harmonic even in a DC-only response.
            if len(tangential) == 1:
                tangential = torch.cat((tangential, pairs.new_zeros((1, 2))), dim=0)
            amplitude = self._scalar(self.a0, pairs)
            cosine, sine = self.normal_basis()
            normal = torch.stack((preload, zero, amplitude * cosine, amplitude * sine)).reshape(
                2, 2
            )
            normal = torch.cat((normal, tangential.new_zeros((len(tangential) - 2, 2))), dim=0)
        else:
            vertical = pairs[..., 1] * self._scalar(self.ky, pairs)
            normal_dc = torch.stack((vertical[0, 0] + preload, zero))
            normal = torch.cat((normal_dc.unsqueeze(0), vertical[1:]), dim=0)

        shear, reaction, whole = _project(
            tangential, normal, tangential_stiffness, coefficient, 0.5
        )
        if prescribed:
            return shear[: len(pairs)].unsqueeze(-1)
        # 法向平衡使用相对预载 N - max(N₀, 0)。Only the DC coefficient is shifted.
        dc = (
            vertical[0, 0]
            if whole and preload.detach() > 0
            else reaction[0, 0] - torch.relu(preload)
        )
        reaction_dc = torch.stack((dc, zero))
        reaction = torch.cat((reaction_dc.unsqueeze(0), reaction[1:]), dim=0)
        return torch.stack((shear, reaction), dim=-1)

    def _tangential_force(self, x, normal):
        shear, limit, _ = self._sampled_shear(x, normal)
        return torch.clamp(shear, min=-limit, max=limit)

    def _sampled_shear(self, x, normal):
        """返回夹紧前的切力、摩擦极限和历史索引。Return the sampled stick state."""
        # T = E + c，E = kx(x - x₀)。每个采样点把 c 投影到 [-μN - E, μN - E]。
        # Each sample clips the retained stick offset c to its Coulomb interval.
        stiffness = self._scalar(self.kx, x)
        coefficient = self._scalar(self.mu, x)
        limit = (coefficient * normal).reshape(-1)
        origin = stiffness * (x - x[0])
        bounds = torch.cat((-limit - origin, limit - origin)).detach().tolist()
        samples = x.numel()
        lower, upper = 0, samples

        # 一周期投影的固定区间给出周期摩擦历史，全粘时取区间中点。
        # The period map is an interval projection. Select its midpoint in all-stick motion.
        for i in range(1, samples):
            left, right = bounds[i], bounds[samples + i]
            if bounds[lower] < left:
                lower = i
            elif bounds[lower] > right:
                lower = samples + i
            if bounds[upper] < left:
                upper = i
            elif bounds[upper] > right:
                upper = samples + i

        offset = 0.5 * bounds[lower] + 0.5 * bounds[upper]
        first, second = [], []
        for i in range(samples):
            if offset <= bounds[i]:
                lower = upper = i
                offset = bounds[lower]
            elif offset >= bounds[samples + i]:
                lower = upper = samples + i
                offset = bounds[upper]
            first.append(lower)
            second.append(upper)

        # 活跃样本索引在求导图外确定，随后由张量重建分支公式。
        # Reconstruct Tᵢ = kx(xᵢ - x_ref) ± μN_ref for each retained offset bound.
        edges = torch.as_tensor((first, second), dtype=torch.long, device=x.device)
        reference = edges.remainder(samples)
        signed_limit = torch.where(edges < samples, -limit[reference], limit[reference])
        shear = (stiffness * (x - x[reference]) + signed_limit).mean(dim=0)
        return shear, limit, edges
