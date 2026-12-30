import torch

from .base import Force


class _GapLaw(Force):
    """Shared scalar or per-channel data for gap event projections."""

    parameters = ("g", "k")

    def __init__(self, DOF, g, k, *, integration="aft"):
        if integration not in ("aft", "event"):
            raise ValueError("integration must be 'aft' or 'event'")
        self.g = g
        self.k = k
        self.DOF = DOF
        self.integration = integration

    def _event_parameters(self, reference, width):
        stiffness = torch.as_tensor(self.k, dtype=reference.dtype, device=reference.device).reshape(
            -1
        )
        gap = torch.as_tensor(self.g, dtype=reference.dtype, device=reference.device).reshape(-1)
        if not (torch.isfinite(stiffness).all() and torch.isfinite(gap).all()):
            raise ValueError("Event stiffness and gap must be finite")
        return stiffness.expand(width), gap.expand(width)


class Gap(_GapLaw):
    """单侧间隙弹簧。Unilateral spring with f = max(k(x - g), 0)."""

    def get_f(self, x, dx, d2x):
        if self.integration == "event":
            stiffness, gap = self._event_parameters(x, x.shape[0])
            return torch.relu(stiffness[:, None] * (x - gap[:, None]))
        return torch.relu(self.k * (x - self.g))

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


class DoubleGap(_GapLaw):
    """Symmetric stops with f = k[max(x - g, 0) - max(-x - g, 0)].

    Default to sampled AFT. Set integration="event" to integrate each
    contact interval on the Fourier orbit, independent of the sample grid.
    """

    integration = "aft"  # Instances saved before the option have no instance attribute.

    def get_f(self, x, dx, d2x):
        if self.integration != "event":
            return self.k * torch.relu(x - self.g) - self.k * torch.relu(-x - self.g)
        stiffness, gap = self._event_parameters(x, x.shape[0] if x.ndim else 1)
        shape = x.shape[:1] + (1,) * (x.ndim - 1)
        k, g = stiffness.reshape(shape), gap.reshape(shape)
        profile = torch.relu(x - g) - torch.relu(-x - g)
        return k * torch.where((g == 0) & (x == 0), x, profile)

    def project_fourier(self, pairs):
        if self.integration != "event":
            return None
        from .auto.gap import penetration_coefficients, project_gap

        def profile(local, g):
            if g.detach().item() == 0:
                coeff = penetration_coefficients(local, 0.0)
                if not g.requires_grad or not coeff.detach().any():
                    # At rest each separate ReLU chooses zero slope, but
                    # the two coincident stops together give f = k x.
                    return coeff

                # Subtract the same profile with fixed g. This retains gap
                # derivatives while making the linear limit exact in value.
                def stops(value):
                    return project_gap(local, 1.0, gap=value) - project_gap(-local, 1.0, gap=value)

                return coeff + (stops(g) - stops(g.detach()))
            return project_gap(local, 1.0, gap=g) - project_gap(-local, 1.0, gap=g)

        stiffness, gap = self._event_parameters(pairs, pairs.shape[-1])
        # Unlike Gap, the stiffness multiplies the positive parts from outside.
        return torch.stack(
            [
                k * profile(local, g)
                for local, k, g in zip(pairs.unbind(dim=-1), stiffness, gap, strict=True)
            ],
            dim=-1,
        )
