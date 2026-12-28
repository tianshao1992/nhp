"""叶片刚度失谐 / Coupled travelling waves of a stationary, mass-normalized ring."""

from dataclasses import dataclass
from numbers import Integral
from warnings import warn

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import brentq


def _real(values, name):
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite real {name}")
    return a.astype(float, copy=False)


def _hermitian(a):
    if not np.isfinite(a).all() or np.linalg.norm(a - a.conj().T) > 1e-9 * np.linalg.norm(a):
        raise ValueError("Expected a finite Hermitian stiffness")
    return (a + a.conj().T) * 0.5


@dataclass(frozen=True)
class WaveBasis:
    """扇区低阶模态 / One row per spatial order, all sectors in local Cartesian axes."""

    lam: np.ndarray
    blade: np.ndarray
    drive: np.ndarray
    tip: np.ndarray

    @classmethod
    def project(cls, lam, shapes, blade, load, tip):
        """Project with physical sector shapes including both periodic traces.

        lam[n,k] has units rad²/s². shapes[n,dof,k] are mass-normalized within
        one sector. blade is only the stiffness of the part that varies.
        """
        lam = _real(lam, "squared frequencies")
        shapes = np.asarray(shapes)
        load = np.asarray(load)
        if lam.ndim != 2 or min(lam.shape) < 1 or (lam <= 0).any():
            raise ValueError("Expected positive squared frequencies for every wave and mode")
        n, k = lam.shape
        if load.ndim != 1 or shapes.shape != (n, len(load), k) or blade.shape != (len(load),) * 2:
            raise ValueError("Incompatible shapes, load or blade matrix")
        if (
            isinstance(tip, bool)
            or not isinstance(tip, Integral)
            or not 0 <= tip < len(load)
            or not np.isfinite(load).all()
        ):
            raise ValueError("Invalid observation index or load")
        v = np.concatenate(shapes, axis=1)
        # 同一个材料变化作用于全部空间阶次 / A local change couples all wave pairs.
        energy = _hermitian(v.conj().T @ (blade @ v))
        return cls(lam, energy, (v.conj().T @ load).reshape(n, k), shapes[:, tip, :].copy())

    def system(self, delta, eo, *, modes=None):
        """Return K, f, output for relative blade stiffness changes and signed engine order."""
        n, k = self.lam.shape
        delta = _real(delta, "relative stiffness changes")
        if delta.shape != (n,) or np.any(delta <= -1):
            raise ValueError("Expected one relative stiffness change > -1 per blade")
        count = k if modes is None else modes
        if (
            isinstance(eo, bool)
            or isinstance(count, bool)
            or not isinstance(eo, Integral)
            or not isinstance(count, Integral)
            or not 1 <= count <= k
        ):
            raise ValueError("Expected an integer engine order and a valid number of modes")
        ids = np.arange(n * k).reshape(n, k)[:, :count].ravel()
        wave = ids // k
        # u_j = sum_n exp(-2πinj/N) ψ_n q_n / sqrt(N)
        coupling = np.fft.fft(delta)[(wave[None, :] - wave[:, None]) % n] / n
        blade = self.blade if count == k else self.blade[np.ix_(ids, ids)]
        stiffness = coupling * blade
        stiffness.flat[:: len(ids) + 1] += self.lam.ravel()[ids]
        drive = np.zeros((n, count), complex)
        drive[eo % n] = np.sqrt(n) * self.drive[eo % n, :count]
        fourier = np.fft.fft(np.eye(n), norm="ortho")
        output = fourier[:, wave] * self.tip.ravel()[ids]
        return stiffness, drive.ravel(), output


def sweep(stiffness, drive, output, hz, loss, *, feedback=None, direct=False):
    """频响 [Hz index, output] / Unit modal mass, constant structural loss and load.

    Solve ((1 + i loss) K + A − ω² I) q = drive, K Hermitian positive definite.
    A is an optional *constant* complex feedback. For a nearly defective pencil
    use the direct path, which does not compute or check eigenvalues.
    """
    k = np.asarray(stiffness)
    f, b = np.asarray(drive), np.asarray(output)
    hz, loss = _real(hz, "frequencies"), _real(loss, "loss factor")
    if hz.ndim != 1 or not len(hz) or np.any(hz < 0) or loss.ndim or loss <= 0:
        raise ValueError("Expected nonnegative frequencies in Hz and positive structural loss")
    if k.ndim != 2 or not len(k) or k.shape != (len(k),) * 2 or f.shape != (len(k),):
        raise ValueError("Expected a square stiffness matrix and one load vector")
    if b.ndim != 2 or b.shape[1] != len(k) or not np.isfinite(b).all() or not np.isfinite(f).all():
        raise ValueError("Expected finite output rows and load")
    k = _hermitian(k)
    w2 = (2 * np.pi * hz) ** 2
    z = 1 + 1j * loss
    dynamic = z * k
    if feedback is not None:
        a = np.asarray(feedback)
        if a.shape != k.shape or not np.isfinite(a).all():
            raise ValueError("Expected a finite constant feedback matrix matching K")
        dynamic += a
        if not direct:
            # 非正规系统的左投影 / V⁻¹ f, not Vᴴ f.
            poles, v = np.linalg.eig(dynamic)
            if np.linalg.cond(v) > 1e6:
                warn(
                    "Ill-conditioned eigenvectors, using direct solves",
                    RuntimeWarning,
                    stacklevel=2,
                )
                direct = True
            else:
                residues = (b @ v) * np.linalg.solve(v, f)
    if direct:
        diagonal = dynamic.diagonal().copy()
        y = np.empty((len(hz), len(b)), complex)
        for i, shift in enumerate(w2):
            np.fill_diagonal(dynamic, diagonal - shift)
            y[i] = b @ np.linalg.solve(dynamic, f)
        return y

    if feedback is None:
        lam, v = np.linalg.eigh(k)
        if lam[0] <= 0:
            raise ValueError("Expected a positive definite stiffness")
        poles = z * lam
        residues = (b @ v) * (v.conj().T @ f)
    denominator = poles - w2[:, None]
    if np.any(denominator == 0):
        raise np.linalg.LinAlgError("Frequency on an undamped pole")
    return (1 / denominator) @ residues.T


@dataclass(frozen=True)
class BladePeak:
    """A local maximum on one blade. Derivatives are per unit relative stiffness."""

    hz: float
    amplitude: float
    dhz: np.ndarray
    damplitude: np.ndarray


def blade_peak(basis, delta, eo, loss, blade, bracket, *, feedback=None):
    """Refine a single interior peak of one blade on a mass-normalized pencil.

    叶片从 0 编号，频率用 Hz。固定基底、损耗和反馈，仅改变各叶片的刚度系数。
    Pass a positive pair bracketing a smooth maximum or a previously located
    scalar frequency. In both cases check the slope and curvature on this blade.
    """
    n, k = basis.lam.shape
    bounds = _real(bracket, "frequency bracket")
    loss = _real(loss, "loss factor")
    if (
        isinstance(blade, bool)
        or not isinstance(blade, Integral)
        or not 0 <= blade < n
        or not (
            (bounds.ndim == 0 and bounds > 0)
            or (bounds.shape == (2,) and 0 < bounds[0] < bounds[1])
        )
        or loss.ndim
        or loss <= 0
    ):
        raise ValueError("Need a valid blade, positive loss and frequency or bracket in Hz")
    stiffness, force, output = basis.system(delta, eo)
    c = output[blade]
    factor = 1 + 1j * loss
    d = factor * _hermitian(stiffness)
    if feedback is not None:
        a = np.asarray(feedback)
        if a.shape != d.shape or not np.isfinite(a).all():
            raise ValueError("Expected a finite feedback matrix matching K")
        d += a
    diagonal = d.diagonal().copy()
    beta = 8 * np.pi**2

    def response(hz):
        np.fill_diagonal(d, diagonal - (2 * np.pi * hz) ** 2)
        lu = lu_factor(d)
        x = lu_solve(lu, force)
        xf = lu_solve(lu, beta * hz * x)
        return lu, x, xf

    def slope(hz):
        _, x, xf = response(hz)
        return ((c @ x).conj() * (c @ xf)).real

    if bounds.ndim == 0:
        hz = float(bounds)
    else:
        if not slope(bounds[0]) > 0 > slope(bounds[1]):
            raise ValueError("Bracket must straddle a rising and a falling slope")
        hz = brentq(slope, *bounds, xtol=1e-12)
    lu, x, xf = response(hz)
    xff = lu_solve(lu, beta * (x + 2 * hz * xf))
    y, yf, yff = c @ x, c @ xf, c @ xff
    curvature = abs(yf) ** 2 + (y.conj() * yff).real
    if not (curvature < 0 and abs(y) > 0 and abs((y.conj() * yf).real / curvature) < 1e-8):
        raise ArithmeticError("Unresolved or degenerate peak")

    # 所有叶片共用一个分解。K_j v = U_jᴴ B U_j v, j indexes physical sectors.
    waves = np.repeat(np.fft.fft(np.eye(n), norm="ortho"), k, axis=0)

    def columns(v):
        return factor * waves.conj() * (basis.blade @ (waves * v[:, None]))

    dx = lu_solve(lu, -columns(x))
    dxf = lu_solve(lu, beta * hz * dx - columns(xf))
    dy = c @ dx
    mixed = (dy.conj() * yf + y.conj() * (c @ dxf)).real
    return BladePeak(hz, abs(y), -mixed / curvature, (y.conj() * dy).real / abs(y))
