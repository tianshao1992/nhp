"""热态材料灵敏度 / Directional derivative of the static Hencky residual."""

import numpy as np

from papers.disk import factor
from research.mistuning.prestress import stress


def _t(a):
    return a.swapaxes(-2, -1)


def _configuration(elements, u, thermal):
    """Current gradients, volume and Cauchy stress at the same Gauss points."""
    if (
        elements.law != "log"
        or np.shape(u) != elements.x.shape
        or np.iscomplexobj(u)
        or not np.isfinite(u).all()
        or not np.isfinite(thermal)
    ):
        raise ValueError("Expected real displacements and log-strain elements")
    young, poisson = elements.material[:2]
    for nodes, g, dv in elements.blocks:
        F = np.eye(3) + _t(u[nodes])[:, None] @ g
        jac = np.linalg.det(F)
        if not np.all(jac > 0):
            raise ValueError("Nonpositive deformation Jacobian")
        beta, U = np.linalg.eigh(F @ _t(F))
        if not np.all(beta > 0):
            raise ValueError("Nonpositive principal stretch")
        strain = (U * (0.5 * np.log(beta))[..., None, :]) @ _t(U)
        sigma = stress(strain - thermal * np.eye(3), young, poisson)
        yield nodes, g @ np.linalg.inv(F), (dv * jac)[..., None, None], sigma, beta, U


def force(elements, u, thermal):
    """内力向量 / Omit assembly of the stiffness matrix when evaluating residuals."""
    f = np.zeros_like(elements.x)
    for nodes, g, dv, sigma, _, _ in _configuration(elements, u, thermal):
        np.add.at(f, nodes, (g @ (sigma * dv)).sum(1))
    return f.ravel()


def _log_divided_difference(beta):
    """(log x − log y)/(x − y), with limit 1/y at equal squared stretches."""
    x, y = beta[..., :, None], beta[..., None, :]
    # Order the pair first. Computing (small - large) / large may round to -1.
    lo = np.minimum(x, y)
    delta = np.abs(x - y)
    return np.divide(np.log1p(delta / lo), delta, out=1 / lo, where=delta != 0)


class Derivative:
    """Exact derivative of the internal force. Keep the symmetric vibration tangent separate."""

    def __init__(self, elements, u, thermal):
        self.material = elements.material[:2]
        self.shape = elements.x.shape
        self.blocks = []
        for nodes, g, dv, sigma, beta, U in _configuration(elements, u, thermal):
            # δB = L B + B Lᵀ, so form only the first term before symmetrizing.
            weights = 0.5 * _log_divided_difference(beta) * beta[..., None, :]
            self.blocks.append((nodes, g, dv, sigma, weights, U))

    def __call__(self, v):
        """Complex-linear extension of a real Jacobian action for one spatial wave."""
        field = np.asarray(v).reshape(self.shape)
        out = np.zeros_like(field, dtype=np.result_type(field, float))
        for nodes, g, dv, sigma, weights, U in self.blocks:
            L = _t(field[nodes])[:, None] @ g
            H = weights * (_t(U) @ L @ U)
            strain = U @ (H + _t(H)) @ _t(U)
            ds = stress(strain, *self.material)
            # δ(g σ dv) = g [δσ + tr(L) σ − L σ] dv.
            ds += np.trace(L, axis1=-2, axis2=-1)[..., None, None] * sigma - L @ sigma
            np.add.at(out, nodes, (g @ (ds * dv)).sum(1))
        return out.ravel()


def correction(sector, rhs, apply, solver="scipy", *, inverse=None, tol=1e-8, limit=8):
    """Real ring load → displacement. Only one tuned static wave factor lives at a time.

    rhs acts on independent coordinates. apply acts on a single physical sector.
    The symmetric tangent preconditions the nonsymmetric static derivative.
    Supply a precomputed inverse of the real ring to reuse existing factors.
    """
    rhs = np.asarray(rhs)
    if (
        rhs.ndim != 2
        or rhs.shape[0] != sector.t0.shape[1]
        or not rhs.shape[1]
        or np.iscomplexobj(rhs)
        or not np.isfinite(rhs).all()
        or not 0 < tol < 1
        or not isinstance(limit, (int, np.integer))
        or limit < 0
    ):
        raise ValueError("Expected finite real sector loads, 0 < tol < 1 and a nonnegative limit")
    n = rhs.shape[1]
    data = np.fft.rfft(rhs, axis=1)
    if inverse is not None:
        # Real-space updates, Fourier-space checks at every independent wave.
        scale = np.linalg.norm(data, axis=0)
        if not scale.max():
            return np.zeros_like(rhs, dtype=float), [[0.0] for _ in scale]
        # Each FFT bin inherits roundoff from the entire real ring, even unloaded bins.
        # Require ||r_j|| <= tol ||b_j|| + 64 ε max_k ||b_k||.
        scale += (64 * np.finfo(float).eps / tol) * scale.max()
        q = inverse(rhs)
        history = []
        for i in range(limit + 1):
            action = np.column_stack([apply(v) for v in sector.expand(q).T])
            r = rhs - sector.assemble(action)
            error = np.linalg.norm(np.fft.rfft(r, axis=1), axis=0) / scale
            history.append(error)
            if np.all(error <= tol):
                return q, np.asarray(history).T.tolist()
            if i == limit or not np.isfinite(error).all():
                raise ArithmeticError(f"Unresolved ring derivative: {error.max()}")
            q += inverse(r)
    history = []
    for j, load in enumerate(data.T):
        # rfft synthesis has positive phase, so the local trace uses −j.
        real = j == 0 or 2 * j == n
        trace = sector.trace(j if real else -j, n)
        left = trace.conj().T
        if real:
            load = load.real
        size = np.linalg.norm(load)
        if size == 0:
            history.append([0.0])
            continue
        with factor(left @ sector.k @ trace, solver) as solve:
            z = solve(load)
            residuals = []
            for i in range(limit + 1):
                r = load - left @ apply(trace @ z)
                error = np.linalg.norm(r) / size
                residuals.append(float(error))
                if error <= tol:
                    break
                if i == limit or not np.isfinite(error):
                    raise ArithmeticError(f"Unresolved static wave {j}: {residuals}")
                z = z + solve(r)
        history.append(residuals)
        data[:, j] = z
    return np.fft.irfft(data, n=n, axis=1), history


def apply_pattern(impulse, delta):
    """Circular convolution of the tuned displacement derivative with blade changes.

    For one pattern, impulse can contain all independent DOFs. For many patterns
    select only the sensor rows needed and use a leading batch axis on delta.
    """
    impulse, delta = np.asarray(impulse), np.asarray(delta)
    if (
        impulse.ndim != 2
        or delta.ndim not in (1, 2)
        or not impulse.shape[-1]
        or impulse.shape[-1] != delta.shape[-1]
        or any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (impulse, delta))
    ):
        raise ValueError("Expected real response rows and one column per sector")
    return np.fft.irfft(np.fft.rfft(impulse) * np.fft.rfft(delta)[..., None, :], n=delta.shape[-1])
