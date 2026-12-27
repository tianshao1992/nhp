"""静态法向接触 / Frictionless installation of independent unilateral springs."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import nnls


def _scaled_factor(g, k):
    """D A D = L Lᵀ, A = G + diag(1/k). Compare patches in their own units."""
    a = g + np.diag(1 / k)
    scale = 1 / np.sqrt(a.diagonal())
    scaled = scale[:, None] * a * scale
    eigenvalues = np.linalg.eigvalsh(scaled)
    # A small force residual cannot resolve two almost coincident stiff springs.
    if eigenvalues[0] <= 1e-10 * eigenvalues[-1]:
        raise ArithmeticError("Cannot resolve individual contact loads in double precision")
    return scale, cholesky(scaled, lower=True)


@dataclass(frozen=True)
class NormalState:
    """Positive load is compression. All forces already include the patch area."""

    load: np.ndarray
    compression: np.ndarray
    stiffness: np.ndarray
    flexibility: np.ndarray

    @property
    def gap(self):
        return np.maximum(-self.compression, 0)

    def derivative(self, change, *, tolerance=1e-10):
        """dN for a change in free overlap at fixed stiffness and contact set.

        change may be a vector or a matrix of column directions. tolerance is
        measured in free overlap, varying one patch at a time.
        """
        d = np.asarray(change)
        if (
            d.ndim not in (1, 2)
            or d.shape[0] != len(self.load)
            or np.iscomplexobj(d)
            or not np.isfinite(d).all()
            or not 0 <= tolerance < np.inf
        ):
            raise ValueError("Expected finite real overlap directions and tolerance")
        closed = self.load > 0
        if np.any(self.gap[~closed] <= tolerance):
            raise ArithmeticError("Undefined contact derivative at a switching point")
        result = np.zeros_like(d, dtype=float)
        if np.any(closed):
            scale, L = _scaled_factor(
                self.flexibility[np.ix_(closed, closed)], self.stiffness[closed]
            )
            # N_i / (A_CC⁻¹)_ii is the local distance to loss of pressure.
            if tolerance:
                inv = solve_triangular(L, np.diag(scale), lower=True)
                if np.any(self.load[closed] <= tolerance * np.sum(inv**2, axis=0)):
                    raise ArithmeticError("Undefined contact derivative at a switching point")
            weight = scale if d.ndim == 1 else scale[:, None]
            result[closed] = weight * cho_solve((L, True), weight * d[closed])
        return result

    def step_limit(self, direction):
        """Distance to the nearest static switch along either sign of δ + t d."""
        d = np.asarray(direction)
        if d.ndim != 1:
            raise ValueError("Expected one real overlap direction")
        dn = self.derivative(d)
        closed = self.load > 0
        # Active loads and inactive gaps are affine up to the first switch.
        margin = np.where(closed, self.load, self.gap)
        rate = np.where(closed, dn, self.flexibility @ dn - d)
        moving = rate != 0
        return np.min(margin[moving] / abs(rate[moving]), initial=np.inf)

    def pullback(self, load_gradient, gap_gradient):
        """dJ/dδ from derivatives w.r.t. patch loads and positive clearances.

        Only open patches contribute to dg = G dN − dδ. The closed-set
        compliance inverse dN/dδ is symmetric. One solve handles every patch.
        """
        force, gap = map(np.asarray, (load_gradient, gap_gradient))
        if any(
            a.shape != self.load.shape or np.iscomplexobj(a) or not np.isfinite(a).all()
            for a in (force, gap)
        ):
            raise ValueError("Expected two real gradient vectors, one value per patch")
        active = np.where(self.load > 0, 0.0, gap)
        return self.derivative(force + self.flexibility @ active) - active


def normal_contact(flexibility, stiffness, overlap):
    """Solve N=k[δ−G N]₊ in small port space, independent of the FE driver.

    G is the symmetric static normal flexibility. k contains each actual spring
    stiffness (including area). δ includes free deformation and installation.
    All inputs must use consistent units. The returned compression is signed.
    """
    g, k, delta = map(np.asarray, (flexibility, stiffness, overlap))
    if (
        delta.ndim != 1
        or not delta.size
        or k.shape != delta.shape
        or g.shape != (delta.size, delta.size)
        or any(np.iscomplexobj(x) or not np.all(np.isfinite(x)) for x in (g, k, delta))
        or not np.all(k > 0)
    ):
        raise ValueError("Expected real square flexibility, positive stiffnesses and overlaps")
    g, k, delta = (np.array(x, dtype=float, copy=True) for x in (g, k, delta))
    scale = np.max(abs(g))
    if np.max(abs(g - g.T)) > 1e-9 * scale:
        raise ValueError("Expected a reciprocal normal flexibility")
    g = (g + g.T) / 2
    if np.linalg.eigvalsh(g)[0] < -1e-10 * scale:
        raise ValueError("Static flexibility must be positive semidefinite")

    # min ½Nᵀ(G+k⁻¹)N − δᵀN, N≥0. Solve for y≥0 with N = D y.
    load = np.zeros_like(delta)
    if np.any(delta > 0):
        scale, L = _scaled_factor(g, k)
        b = solve_triangular(L, scale * delta, lower=True)
        y, _ = nnls(L.T, b)
        # NNLS selects the active set. Re-solve its equations without mixing RHS scales.
        active = y > 0
        if not np.any(active):
            raise ArithmeticError("Static contact active set is unresolved")
        if not np.all(active):
            scale, L = _scaled_factor(g[np.ix_(active, active)], k[active])
        load[active] = scale * cho_solve((L, True), scale * delta[active])
        if not np.all(load[active] > 0):
            raise ArithmeticError("Static contact active set is unresolved")

    # 闭合处用 N/k，避免两个大位移相减。Check complementarity in displacement units.
    approach = delta - g @ load
    compression = np.where(load > 0, load / k, np.minimum(approach, 0))
    rounding = 64 * len(k) * np.finfo(float).eps * (abs(delta) + abs(g) @ load)
    if not np.all(abs(approach - compression) <= 1e-9 * abs(compression) + rounding):
        raise ArithmeticError("Static contact law failed its displacement check")
    for array in (load, compression, k, g):
        array.setflags(write=False)
    return NormalState(load, compression, k, g)
