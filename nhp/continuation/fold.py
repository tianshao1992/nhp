"""折返定位 / Frequency folds and bracketed turns in scaled coordinates."""

import numpy as np
import torch
from scipy.optimize import brentq, root

from ..harmonic import solve_linear
from ..local.newton import _newton
from .arclength import _tangent


def turn_gradient(jacobian, tangent, partials, *, tol=1e-7):
    """Derivative of the stationary last coordinate at a smooth, simple turn.

    For R(z,p)=0 pass R_z (n,n+1), a null tangent (n+1,) and R_p (n,m).
    All tensors are real double, in the same coordinates as the corrected turn.
    仅求折返值的导数，不求折返状态的导数。调用方须先确认光滑、孤立的极值。
    """
    if (
        jacobian.ndim != 2
        or jacobian.shape[0] < 1
        or jacobian.shape[1] != jacobian.shape[0] + 1
        or tangent.shape != (jacobian.shape[1],)
        or partials.ndim != 2
        or partials.shape[0] != jacobian.shape[0]
        or not partials.shape[1]
        or not 0 < tol < 1
        or any(
            a.dtype != torch.float64 or a.device != jacobian.device or not torch.isfinite(a).all()
            for a in (jacobian, tangent, partials)
        )
    ):
        raise ValueError("Expected finite double R_z, tangent, R_p and a positive tolerance")
    length = torch.linalg.vector_norm(tangent)
    if not 0 < length < float("inf"):
        raise ValueError("Need a nonzero finite tangent")
    t = tangent / length
    scale = jacobian.abs().sum(dim=1)
    if abs(t[-1]) > tol or not ((jacobian @ t).abs() <= tol * scale).all():
        raise ArithmeticError("Expected a stationary null tangent")
    # tᵀ fixes the free tangential component. One adjoint serves every parameter.
    # 在折返处 t 的末分量为零，因此横截面的选择不改变极值的一阶导数。
    border = torch.vstack((jacobian, t))
    rhs = torch.zeros_like(t)
    rhs[-1] = 1
    try:
        w = solve_linear(border.T, rhs[:, None])
    except torch.linalg.LinAlgError as exc:
        raise ArithmeticError("Singular turn system") from exc
    gradient = -w[:-1] @ partials
    # 行缩放不改变此量。Large cancelling terms can leave a tiny residual.
    roundoff = torch.finfo(w.dtype).eps * (w[:-1].abs() @ scale)
    if not (
        torch.isfinite(gradient).all()
        and roundoff <= tol
        and abs(w[-1]) <= tol
        and (border.T @ w - rhs).abs().max() <= tol
    ):
        raise ArithmeticError("Unresolved turn adjoint")
    return gradient


def refine_turn(equations, left, right, *, tol=1e-12, slope_tol=1e-7):
    """Locate a smooth reversal of the last coordinate between two equilibria.

    Inputs are scaled (1, n) double tensors on the same short arc. equations(z, True)
    returns (R, J) with n−1 rows, equations(z, False) returns (R, None).
    Returns the corrected state and unit tangent. A single transverse chart and
    a sign change are required. Two nested probes reject unresolved jumps
    in slope. This local check does not prove smoothness or classify bifurcations.

    以两点连线作局部坐标。在每个截面重解平衡，再对定向切线的末分量求零点。
    """
    return turn_sections(equations, left, right, tol=tol, slope_tol=slope_tol)[1]


def turn_sections(equations, left, right, *, tol=1e-12, slope_tol=1e-7):
    """Correct two nearby predictors and return (state, tangent) on both sides and at the turn.

    允许两端由前一阶平衡解与切线预测。每个截面都重新求解平衡方程。
    The three returned sections are ordered left, stationary, right.
    """
    if (
        left.ndim != 2
        or left.shape != right.shape
        or left.shape[0] != 1
        or left.shape[1] < 2
        or left.dtype != torch.float64
        or right.dtype != left.dtype
        or left.device != right.device
        or not 0 < tol < 1
        or not 0 < slope_tol < 1
    ):
        raise ValueError("Expected (1,n) double endpoints and positive tolerances below one")
    chord = right - left
    length = torch.linalg.vector_norm(chord).item()
    if not 0 < length < np.inf:
        raise ValueError("Distinct finite endpoints required")
    e = chord / length
    scale = torch.ones_like(left)
    scale[:, -1] = length
    cache = {}

    def section(u):
        if u in cache:
            delta, tangent = cache[u]
            return left + delta, tangent

        # Work with increments so a short section does not subtract large coordinates.
        def augmented(delta, jacobian):
            r, j = equations(left + delta, jacobian)
            plane = ((delta - u * chord) * e).sum(dim=1, keepdim=True)
            if jacobian:
                j = torch.cat((j, e.unsqueeze(1)), dim=1)
            return torch.cat((r, plane), dim=1), j

        guess = u * chord
        if cache:
            v = min(cache, key=lambda x: abs(x - u))
            if abs(u - v) < 0.5:
                # dz/du = length · t/(eᵀt). 只复用已收敛的邻近截面。
                d, t = cache[v]
                guess = d + (u - v) * length * t / (e * t).sum()
        delta, _, _, status = _newton(guess, augmented, scale, tol, 12, lambda _: True, None)
        if status != "converged" or torch.linalg.vector_norm(delta - u * chord) > 0.5 * length:
            raise ArithmeticError("Turn correction left the local chart")
        z = left + delta
        r, j = equations(z, True)
        try:
            t = _tangent(j, e)
        except torch.linalg.LinAlgError as exc:
            raise ArithmeticError("Cannot resolve the local tangent") from exc
        if not (torch.max(abs(r)) <= tol and (t * e).sum() > 0.5):
            raise ArithmeticError("Invalid equilibrium or tangent on the chord")
        cache[u] = delta, t
        return z, t

    def slope(u):
        return section(u)[1][0, -1].item()

    if not slope(0.0) * slope(1.0) < 0:
        raise ValueError("A turn needs opposite endpoint slopes")
    u, result = brentq(slope, 0.0, 1.0, xtol=1e-10, maxiter=50, full_output=True, disp=False)
    if not result.converged:
        raise ArithmeticError("Stationary tangent search exhausted the step budget")
    z, t = section(u)
    if not abs(t[0, -1].item()) <= slope_tol:
        raise ArithmeticError("Sign change without a resolved stationary tangent")
    # abs'(0) may be reported as zero at a corner. 光滑折返的双侧斜率随间距缩小。
    du = min(1e-3, u, 1 - u)
    if du <= 1e-10:
        raise ArithmeticError("Turn too close to an endpoint to check both sides")
    outer = max(abs(slope(u - du)), abs(slope(u + du)))
    if outer > 8 * slope_tol:
        inner = max(abs(slope(u - du / 4)), abs(slope(u + du / 4)))
        if not inner < 0.75 * outer:
            raise ArithmeticError("Unresolved jump around a stationary tangent")
    return section(0.0), (z, t), section(1.0)


def correct_fold(problem, w, q):
    """校正光滑的简单折点 / Solve R = 0, Jv = 0, vᵀv = 1 near a frequency reversal."""
    n = problem.size
    q = problem.coefficients(q)
    omega = problem.scalar(w)
    _, j = problem.equilibrium(q, omega, True)
    # 排除直流正弦占位 / The dummy block can dominate the smallest singular value.
    active = np.r_[: problem.Nf, 2 * problem.Nf : n]
    v = np.zeros(n)
    v[active] = np.linalg.svd(j.cpu().numpy()[0][np.ix_(active, active)])[2][-1]
    # Use force units for R and Jv, including micrometre-scale oscillations.
    scale = max(1.0, problem.forcing(omega).abs().max().item())
    length = torch.linalg.vector_norm(q).item()
    if length == 0:
        raise ValueError("a fold needs a nonzero response seed")

    def equations(z):
        omega = problem.scalar(z[n])
        v = z[n + 1 :]
        r, tangent = problem.equilibrium(problem.coefficients(z[:n]), omega, True, frequency=True)
        tangent = tangent.cpu().numpy()[0]
        j = tangent[:, :n]
        residual = np.r_[r.cpu().numpy()[0] / scale, (length / scale) * (j @ v), v @ v - 1]
        # D_q(Jv) 只需 Hessian 的方向导数 / Contract the Hessian with v.
        jac = np.zeros((2 * n + 1, 2 * n + 1))
        jac[:n, : n + 1] = tangent / scale
        h = problem.aft.get_jacobian(vec2=problem.coefficients(v))
        jac[n:-1, :n] = h.detach().cpu().numpy()[0]
        jac[n:-1, n] = problem.linear.get_DADw(omega).cpu().numpy()[0] @ v
        jac[n:-1, n + 1 :] = j
        jac[n:-1] *= length / scale
        jac[-1, n + 1 :] = 2 * v
        return residual, jac

    result = root(equations, np.r_[q.cpu().numpy()[0], omega.item(), v], jac=True, tol=1e-11)
    if not result.success or not result.x[n] > 0 or not np.linalg.norm(result.fun, np.inf) <= 1e-8:
        raise RuntimeError(f"fold correction failed at {w}: {result.message}")
    return result.x[n], result.x[:n]
