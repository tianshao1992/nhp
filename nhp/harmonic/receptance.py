"""定频界面方程 / Harmonic balance using precomputed linear receptances."""

import warnings
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np
import torch
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve

from ..timing import measure


def _inputs(G, g, force, config):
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
    if any(not np.isfinite(z).all() or z[0].imag.any() for z in (G, g)):
        raise ValueError("Coefficients must be finite with real DC terms")
    return G, g


def _pairs(z):
    return np.stack((z.real, -z.imag), axis=1).ravel()


class _PortEquation:
    """One force state for the residual and its real, cross-harmonic tangent."""

    def __init__(self, G, g, force, config, reuse_state, timing_hook):
        from ..forces.projection import projection_for

        self.nh, self.n = g.shape
        self.aft = projection_for(config.derivatives)(
            self.nh, config.samples, self.n, force, timing_hook=timing_hook
        )
        self.timing_hook = timing_hook
        self.reuse_state = reuse_state
        self.last = None
        self.free = _pairs(g)
        # 每阶独立左乘，避免显式构造大块对角矩阵。Phasors use a − i b.
        self.blocks = np.block([[G.real, G.imag], [-G.imag, G.real]])

    def phasor(self, x):
        a, b = x.reshape(self.nh, 2, self.n).transpose(1, 0, 2)
        return a - 1j * b

    def reaction(self, x):
        hit = self.last is not None and np.array_equal(x, self.last)
        with measure(self.timing_hook, "port.hit" if hit else "port.force"):
            if not hit:
                self.aft.process(torch.tensor(x, dtype=torch.float64).reshape(1, -1))
                if self.reuse_state:
                    # LM can overwrite its input buffer between callbacks.
                    self.last = x.copy()
            return self.aft.get_vector().detach().numpy().ravel()

    def residual(self, x):
        f = self.reaction(x).reshape(self.nh, 2 * self.n, 1)
        return x + (self.blocks @ f).ravel() - self.free

    def jacobian(self, x, *, right=False):
        self.reaction(x)
        with measure(self.timing_hook, "port.tangent"):
            tangent = self.aft.get_jacobian().detach().numpy().reshape(self.nh, 2 * self.n, x.size)
        if right:
            # 力坐标 r−F(g−Gr) / Apply G to the columns before the force derivative.
            rows = tangent.reshape(x.size, self.nh, 1, 2 * self.n)
            return np.eye(x.size) + (rows @ self.blocks).reshape(x.size, x.size)
        return np.eye(x.size) + (self.blocks @ tangent).reshape(x.size, x.size)

    def factor(self, x):
        """Factor once for both trial corrections of an omitted-band probe."""
        tangent = self.jacobian(x)
        if not np.isfinite(tangent).all():
            raise ArithmeticError("Non-finite port tangent")
        with warnings.catch_warnings():
            warnings.simplefilter("error", LinAlgWarning)
            factor = lu_factor(tangent)
        return lambda r: lu_solve(factor, r)


def solve_receptance(
    G,
    g,
    force,
    config,
    *,
    initial=None,
    seed_order=None,
    max_err=1e-10,
    reuse_state=False,
    polish=False,
    krylov_order=None,
    warp_device=None,
    timing_hook=None,
):
    """Solve d + G F(d) = g. Return displacement and force in the same port order.

    G[h] maps a port force to displacement, g[h] is the free linear response.
    Inputs have shapes (H+1, n, n) and (H+1, n), using a − i b and a real DC row.
    直接用柔度，不求逆。A blocked harmonic may have G[h] = 0.
    The dense CPU LM tolerance is absolute in displacement units.
    seed_order solves a smaller port problem by dense LM first, then zero-pads its displacement.
    仅初值截断高阶激励。最终求解仍使用全部阶次，不能同时指定 initial。
    reuse_state requires a fixed deterministic force law during this call.
    仅在连续两次请求的系数完全一致时复用本轮的力投影和微分图。
    polish optionally corrects a failed LM small-step exit without relaxing max_err.
    For analytic event Gap, DoubleGap or coupled friction, krylov_order=q uses local
    Newton–GMRES with a q-order preconditioner (0 disables preconditioning).
    Its event state is always reused. polish applies only to dense LM.
    warp_device selects Warp Newton–GMRES for one sampled analytic (x,y) slider.
    Give a nearby initial solution. Unsupported combinations raise without fallback.
    """
    from ..local import solve_lm

    G, g = _inputs(G, g, force, config)
    seed = g if initial is None else np.asarray(initial, complex)
    if seed.shape != g.shape:
        raise ValueError("Initial coefficients must have the same shape as g")
    if not np.isfinite(seed).all() or seed[0].imag.any():
        raise ValueError("Coefficients must be finite with real DC terms")
    if warp_device is not None:
        if seed_order is not None or krylov_order is not None or polish:
            raise ValueError("Warp requires a direct initial state without LM or event options")
        from .warp_contact import WarpContact

        with measure(timing_hook, "port.warp"):
            return WarpContact([force], config, device=warp_device).solve(
                G, g, initial=seed, max_err=max_err
            )
    if seed_order is not None:
        if initial is not None:
            raise ValueError("Choose initial or seed_order, not both")
        if (
            isinstance(seed_order, bool)
            or not isinstance(seed_order, Integral)
            or not 1 <= seed_order < config.harmonics
        ):
            raise ValueError("Expected 1 <= seed_order < harmonics")
        # Restrict the existing receptance blocks. No extra full-system solves.
        stop = seed_order + 1
        seed = np.zeros_like(g)
        seed[:stop], _ = solve_receptance(
            G[:stop],
            g[:stop],
            force,
            replace(config, harmonics=seed_order),
            max_err=max_err,
            reuse_state=reuse_state,
            polish=polish,
            timing_hook=timing_hook,
        )

    if krylov_order is None:
        eq = _PortEquation(G, g, force, config, reuse_state, timing_hook)
        x = solve_lm(eq.residual, eq.jacobian, _pairs(seed), max_err=max_err, polish=polish)
    else:
        from .contact_krylov import KrylovContact

        eq = KrylovContact(G, g, force, config, krylov_order, timing_hook)
        x = eq.solve(_pairs(seed), max_err)
    x[eq.n : 2 * eq.n] = 0.0  # sin(0θ) is a dummy slot, even under LM roundoff.
    return eq.phasor(x), eq.phasor(eq.reaction(x))


def newton_seed(G, g, force, config, initial):
    """One dense Newton prediction at new parameters. Always correct and verify later.

    d₁ = d₀ − (I + G F′(d₀))⁻¹ (d₀ + G F(d₀) − g).
    初值可以不满足平衡。切线奇异时由调用方回退，不放宽求解容差。
    """
    G, g = _inputs(G, g, force, config)
    d = np.asarray(initial, complex)
    if d.shape != g.shape or not np.isfinite(d).all() or d[0].imag.any():
        raise ValueError("Expected finite initial coefficients matching g with real DC")
    eq = _PortEquation(G, g, force, config, True, None)
    x = _pairs(d)
    try:
        trial = x - eq.factor(x)(eq.residual(x))
    except (np.linalg.LinAlgError, LinAlgWarning) as exc:
        raise ArithmeticError("Singular predictor tangent") from exc
    trial[eq.n : 2 * eq.n] = 0.0
    if not np.isfinite(trial).all():
        raise ArithmeticError("Non-finite predictor")
    return eq.phasor(trial)


def refine_reaction(
    G, g, force, config, reaction, *, force_tol, motion_tol, max_nfev=8, timing_hook=None
):
    """在力坐标中做局部校正 / Polish a port solution using r − F(g − G r).

    Start from the reaction returned by solve_receptance. Keep the corrected
    reaction as an independent unknown. Replacing it by F(d) can reintroduce
    the very roundoff being corrected. Check both r − F(d) and d + G F(d) − g
    in real Fourier coordinates. Tolerances are absolute, in their own units.
    This is a dense local corrector. Check changes of branch separately.
    """
    from ..local import solve_lm

    G, g = _inputs(G, g, force, config)
    seed = np.asarray(reaction, complex)
    if seed.shape != g.shape or not np.isfinite(seed).all() or seed[0].imag.any():
        raise ValueError("Expected finite port reactions with real DC matching g")
    if not 0 < motion_tol < np.inf:
        raise ValueError("Expected a positive finite motion tolerance")
    eq = _PortEquation(G, g, force, config, True, timing_hook)

    def motion(r):
        d = eq.free - (eq.blocks @ r.reshape(eq.nh, 2 * eq.n, 1)).ravel()
        d[eq.n : 2 * eq.n] = 0.0
        return d

    def residual(r):
        return r - eq.reaction(motion(r))

    def tangent(r):
        j = eq.jacobian(motion(r), right=True)
        j[:, eq.n : 2 * eq.n] = 0
        ids = np.arange(eq.n, 2 * eq.n)
        j[ids, ids] = 1
        return j

    r = solve_lm(residual, tangent, _pairs(seed), max_err=force_tol, max_nfev=max_nfev, polish=True)
    r[eq.n : 2 * eq.n] = 0.0
    x = motion(r)
    if not np.max(abs(residual(r))) <= force_tol or not np.max(abs(eq.residual(x))) <= motion_tol:
        raise ArithmeticError("Corrected port reaction fails the force or motion check")
    return eq.phasor(x), eq.phasor(r)


@dataclass(frozen=True)
class PortPrediction:
    """Force at the enriched input, trial displacements and port residual norms."""

    reaction: np.ndarray
    frozen: np.ndarray
    newton: np.ndarray | None
    retained_error: float
    initial_error: float
    frozen_error: float
    newton_error: float | None
    tangent_error: str | None
    refined: np.ndarray | None = None
    refined_error: float | None = None


def predict_receptance(
    G, g, force, config, displacement, *, refine=False, krylov_order=None, timing_hook=None
):
    """Probe omitted harmonics without iterating to a new root.

    Zero-pad a shorter (H+1,n) displacement. Reproject at the target order K.
    R = d + GF(d) − g. Compare d − R and d − (I + G F')⁻¹ R in real coordinates.
    Errors are maximum absolute residual components, in displacement units.
    refine reuses the initial tangent factor for one more residual correction.
    低阶残差单列。每次试探都重新投影验算，不代表高阶平衡解或误差界。
    """
    G, g = _inputs(G, g, force, config)
    d = np.asarray(displacement, complex)
    if (
        d.ndim != 2
        or d.shape[1] != g.shape[1]
        or not 0 < len(d) < len(g)
        or not np.isfinite(d).all()
        or d[0].imag.any()
    ):
        raise ValueError("Expected a shorter finite port displacement with real DC")

    if krylov_order is None:
        eq = _PortEquation(G, g, force, config, True, timing_hook)
    else:
        from .contact_krylov import KrylovContact

        eq = KrylovContact(G, g, force, config, krylov_order, timing_hook)
    x = _pairs(np.pad(d, ((0, len(g) - len(d)), (0, 0))))
    r = eq.residual(x)
    reaction = eq.phasor(eq.reaction(x))
    dummy = slice(eq.n, 2 * eq.n)
    frozen = x - r
    frozen[dummy] = 0.0

    def error(v):
        if not np.isfinite(v).all():
            raise ArithmeticError("Non-finite port residual")
        return float(np.max(abs(v)))

    def correct(factor, state, residual):
        trial = state - factor(residual)
        trial[dummy] = 0.0
        if not np.isfinite(trial).all():
            raise ArithmeticError("Non-finite port correction")
        return trial, eq.residual(trial)

    # F' mixes retained and new harmonics. A singular tangent need not erase
    # the independent frozen-force prediction. 不对奇异切线做隐式正则化。
    initial_error = error(r)
    retained_error = error(r[: 2 * eq.n * len(d)])
    newton = newton_error = failure = None
    refined = refined_error = None
    try:
        factor = eq.factor(x)
        trial, defect = correct(factor, x, r)
        newton_error = error(defect)
        newton = eq.phasor(trial)
        if refine:
            # 复用初始切线，更新右端。Keep both trials even if the residual grows.
            second, defect = correct(factor, trial, defect)
            refined_error = error(defect)
            refined = eq.phasor(second)
    except (np.linalg.LinAlgError, LinAlgWarning, ArithmeticError) as exc:
        failure = str(exc)
    return PortPrediction(
        reaction,
        eq.phasor(frozen),
        newton,
        retained_error,
        initial_error,
        error(eq.residual(frozen)),
        newton_error,
        failure,
        refined,
        refined_error,
    )
