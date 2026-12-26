"""定频界面方程 / Harmonic balance using precomputed linear receptances."""

import numpy as np
import torch


def solve_receptance(G, g, force, config, *, initial=None, max_err=1e-10):
    """Solve d + G F(d) = g. Return displacement and force in the same port order.

    G[h] maps a port force to displacement, g[h] is the free linear response.
    Inputs have shapes (H+1, n, n) and (H+1, n), using a − i b and a real DC row.
    直接用柔度，不求逆。A blocked harmonic may have G[h] = 0.
    The dense CPU LM tolerance is absolute in displacement units.
    """
    from ..forces.projection import projection_for
    from ..local import solve_lm

    nh = config.harmonics + 1
    G, g = np.asarray(G, complex), np.asarray(g, complex)
    if g.ndim != 2 or len(g) != nh or not g.shape[1] or G.shape != (*g.shape, g.shape[1]):
        raise ValueError("Expected (H+1,n,n) receptances and an (H+1,n) linear response")
    n = g.shape[1]
    dofs = np.asarray(force.DOF).reshape(-1)
    if (
        not dofs.size
        or dofs.dtype.kind not in "iu"
        or dofs.min() < 0
        or dofs.max() >= n
        or np.unique(dofs).size != dofs.size
    ):
        raise ValueError("Expected distinct force DOFs within the port coordinates")
    seed = g if initial is None else np.asarray(initial, complex)
    if seed.shape != g.shape:
        raise ValueError("Initial coefficients must have the same shape as g")
    if any(not np.isfinite(z).all() or z[0].imag.any() for z in (G, g, seed)):
        raise ValueError("Coefficients must be finite with real DC terms")

    def pairs(z):
        return np.stack((z.real, -z.imag), axis=1).ravel()

    def phasor(x):
        a, b = x.reshape(nh, 2, n).transpose(1, 0, 2)
        return a - 1j * b

    aft = projection_for(config.derivatives)(nh, config.samples, n, force)
    free = pairs(g)
    # 每阶独立左乘，避免显式构造大块对角矩阵。Apply each harmonic block separately.
    blocks = np.block([[G.real, G.imag], [-G.imag, G.real]])

    def reaction(x):
        aft.process(torch.tensor(x, dtype=torch.float64).reshape(1, -1))
        return aft.get_vector().detach().numpy().ravel()

    def residual(x):
        f = reaction(x).reshape(nh, 2 * n, 1)
        return x + (blocks @ f).ravel() - free

    def jacobian(x):
        reaction(x)
        tangent = aft.get_jacobian().detach().numpy().reshape(nh, 2 * n, x.size)
        return np.eye(x.size) + (blocks @ tangent).reshape(x.size, x.size)

    x = solve_lm(residual, jacobian, pairs(seed), max_err=max_err)
    x[n : 2 * n] = 0.0  # sin(0θ) is a dummy slot, even under LM roundoff.
    return phasor(x), phasor(reaction(x))
