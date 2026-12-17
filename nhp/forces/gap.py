import torch

from .base import Force


class Gap(Force):
    """单侧间隙弹簧。Unilateral spring with f = max(k(x - g), 0)."""

    parameters = ("g", "k")

    def __init__(self, DOF, g, k, *, integration="aft"):
        if integration not in ("aft", "event"):
            raise ValueError("integration must be 'aft' or 'event'")
        self.g = g
        self.k = k
        self.DOF = DOF
        self.integration = integration

    def get_f(self, x, dx, d2x):
        if self.integration == "event":
            stiffness, gap = self._event_parameters(x, x.shape[0])
            return torch.relu(stiffness[:, None] * (x - gap[:, None]))
        return torch.relu(self.k * (x - self.g))

    def _event_parameters(self, reference, width):
        stiffness = torch.as_tensor(self.k, dtype=reference.dtype, device=reference.device).reshape(
            -1
        )
        gap = torch.as_tensor(self.g, dtype=reference.dtype, device=reference.device).reshape(-1)
        return stiffness.expand(width), gap.expand(width)

    def project_fourier(self, pairs):
        if self.integration != "event":
            return None
        from .auto.gap import project_gap

        stiffness, gap = self._event_parameters(pairs, pairs.shape[-1])
        return torch.stack(
            [
                project_gap(local, k, gap=g)
                for local, k, g in zip(pairs.unbind(dim=-1), stiffness, gap)
            ],
            dim=-1,
        )


class DoubleGap(Force):
    """对称双侧间隙。Symmetric stops with f = k[max(x - g, 0) - max(-x - g, 0)]."""

    parameters = ("g", "k")

    def __init__(self, DOF, g, k):
        self.g = g
        self.k = k
        self.DOF = DOF

    def get_f(self, x, dx, d2x):
        return self.k * torch.relu(x - self.g) - self.k * torch.relu(-x - self.g)
