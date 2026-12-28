"""TD-45 单叶气动复刚度 / First cantilever mode only, with optional Fig. 45.21 check."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.spatial import cKDTree

from research.full_annulus import td45
from research.mistuning import prestress, rotor67
from research.sector_mesh.h20 import assemble_h20

# Signed ND in the cyclic input's IBPA order. Missing ±5, ±7, ±9 are interpolated.
ND = np.r_[0:11, -11:0]
CFD = np.array([0, 1, 2, 3, 4, 6, 8, 10, -11, -10, -8, -6, -4, -3, -2, -1])
SCALE = 5.44 / 0.0005  # prescribed in the deck, not re-fitted to the plot
SPEED = 1680.0  # rad/s


@dataclass(frozen=True)
class Feedback:
    """单模态气动反馈 / Positive ND means exp(+i·ND·θ) in physical sector order."""

    coefficients: np.ndarray  # complex modal stiffness [s⁻²], APDL index = signed ND mod 22
    coordinate: np.ndarray  # q = coordinate @ u_sector, including blade-root DOFs

    def __post_init__(self):
        if (
            self.coordinate.ndim != 1
            or np.iscomplexobj(self.coordinate)
            or self.coefficients.ndim != 1
            or not self.coefficients.size
            or not np.isfinite(self.coordinate).all()
            or not np.isfinite(self.coefficients).all()
        ):
            raise ValueError("Expected a real mode coordinate and finite ND coefficients")

    def apply(self, u):
        """Physical nodal forces for the full ring, columns in increasing sector order."""
        if u.shape != (len(self.coordinate), len(self.coefficients)):
            raise ValueError("Inconsistent blade size or sector count")
        q = self.coordinate @ u
        force = np.fft.ifft(self.coefficients * np.fft.fft(q))
        return self.coordinate[:, None] * force

    def project(self, sector, free):
        """One rank-one block per NHP wave. Its phase is exp(−i·n·θ)."""
        n, _, m = free.shape
        if n != len(self.coefficients):
            raise ValueError("Expected a feedback coefficient per sector")
        matrix = np.zeros((n * m, n * m), complex)
        for j, v in enumerate(free):
            row = (self.coordinate @ sector.trace(j, n)) @ v
            block = slice(j * m, (j + 1) * m)
            matrix[block, block] = self.coefficients[-j] * np.outer(row.conj(), row)
        return matrix


@dataclass(frozen=True)
class Aero(Feedback):
    mode: np.ndarray  # sector xyz, zero off the blade, phi.T @ M @ phi = 1
    frequency: float  # Hz, fixed-interface mode, not an assembled-disk frequency
    static_residual: float
    modal_residual: float


def _pressures(archive):
    """The 16 ND profiles share one initial mesh. The EO2 excitation is not included."""
    points, columns = None, []
    for nd in CFD:
        key = str(nd).replace("-", "neg")
        raw = td45.read_member(archive, f"ND_{key}.csv").decode("ascii")
        header, body = raw.split("[Data]")
        if "534.649597 [Hz]" not in header or "Engine Order" in header:
            raise ValueError("Expected the TD-45 motion-induced pressure frequency")
        values = np.loadtxt(body.strip().splitlines()[1:], delimiter=",")
        if values.shape != (23585, 5) or not np.isfinite(values).all():
            raise ValueError("Invalid motion-induced pressure data")
        if points is None:
            points = values[:, :3].copy()
        elif not np.array_equal(values[:, :3], points):
            raise ValueError("Inconsistent CFX mesh or point ordering")
        columns.append(values[:, 3] + 1j * values[:, 4])
    return points, np.column_stack(columns)


def work_weights(x, panels, mode, points, *, order=3, neighbors=4):
    """Adjoint Q8 pressure mapping. One weight per CFX point, work = weights @ pressure."""
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Expected a positive quadrature order")
    if not isinstance(neighbors, (int, np.integer)) or not 1 <= neighbors <= len(points):
        raise ValueError("Invalid neighbor count")
    if mode.shape != (x.size,) or np.iscomplexobj(mode) or not np.isfinite(mode).all():
        raise ValueError("Expected a real nodal mode")
    q, w = np.polynomial.legendre.leggauss(order)
    uv = np.stack(np.meshgrid(q, q), axis=-1).reshape(-1, 2)
    n, du, dv = td45.shape(uv)
    xyz = x[panels]
    area = np.cross(du @ xyz, dv @ xyz) * np.outer(w, w).reshape(-1, 1)
    # 正压沿外法向的反向。Move quadrature and IDW interpolation to the test vector.
    work = -(area * (n @ mode.reshape(x.shape)[panels])).sum(-1)
    dist, idx = cKDTree(points).query(n @ xyz, k=list(range(1, neighbors + 1)))
    interp = np.maximum(dist, 1e-15) ** -2
    interp /= interp.sum(-1, keepdims=True)
    return np.bincount(idx.ravel(), (work[..., None] * interp).ravel(), minlength=len(points))


def coefficients(work):
    """CFX pressure convention and right-to-left transfer. Output ordered by APDL IBPA."""
    work = np.asarray(work)
    if work.shape != CFD.shape or not np.isfinite(work).all():
        raise ValueError("Expected one finite modal work for each of the 16 supplied NDs")
    order = np.argsort(CFD)
    # −i for the CFX phasor, then −1 when moving the pressure force to the left.
    return np.interp(ND, CFD[order], 1j * SCALE * work[order])


def _first_mode(k, m, trace, tip, solver):
    """Fixed-interface mode and Craig–Bampton coordinate (Theory Reference 14–297)."""
    kr, mr = (trace.T @ a @ trace for a in (k, m))
    with prestress.factor(kr, solver) as solve:
        inv = LinearOperator(kr.shape, matvec=solve, dtype=kr.dtype)
        lam, vec = eigsh(kr, 2, mr, sigma=0, OPinv=inv, v0=np.ones(kr.shape[0]), tol=1e-10)
    if lam[0] <= 0 or lam[1] < (1 + 1e-6) * lam[0]:
        raise ValueError("Expected an isolated positive first mode")
    v = vec[:, 0]
    phi = trace @ v
    if abs(phi[tip]) < 1e-8 * np.linalg.norm(phi):
        raise ValueError("Tip too close to a modal node to anchor the sign")
    phi *= np.sign(phi[tip]) / np.sqrt(phi @ (m @ phi))
    residual = np.linalg.norm(kr @ v - lam[0] * (mr @ v)) / np.linalg.norm(kr @ v)
    if not residual < 1e-7:
        raise ArithmeticError(f"Unresolved cantilever eigenpair: {residual:g}")
    # 保留根部反力行。This removes the static constraint-mode motion of a moving root.
    coordinate = (k @ phi) / lam[0]
    np.testing.assert_allclose(coordinate @ phi, 1, rtol=1e-7)
    return phi, coordinate, np.sqrt(lam[0]) / (2 * np.pi), residual


def study(
    path=td45.DEFAULT, *, solver="scipy", softening=False, order=3, neighbors=4, shared=False
):
    """Linear centrifugal preload of a clamped blade. No thermal load or disk in this solve."""
    x, cells, faces, _, panels, _, tip, _ = rotor67.inputs(path)
    with ZipFile(path) as archive:
        deck = td45.read_member(archive, "sector_FE_model.dat").decode("latin1").replace("\r", "")
        root = td45.component(deck, "BLADE_INTERFACE")
        points, pressure = _pressures(archive)
    np.testing.assert_array_equal(np.sort(root), np.unique(faces[0]))
    cells = cells[:1140]
    nodes = np.unique(cells)
    np.testing.assert_array_equal(nodes, np.arange(len(nodes)))
    blade = x[: len(nodes)]
    free = (3 * np.setdiff1d(nodes, root)[:, None] + np.arange(3)).ravel()
    trace = sparse.eye(blade.size, format="csr")[:, free]
    mat = assemble_h20(blade, cells, young=220e9, density=7840)
    state = prestress.preload(blade, mat.K, mat.M, trace, SPEED * 30 / np.pi, solver)
    k = mat.K + prestress.geometric(blade, cells, state.displacement, young=220e9, poisson=0.3)
    if softening:
        k -= SPEED**2 * mat.M @ sparse.diags(np.tile([1.0, 1.0, 0.0], len(blade)))
    phi, coord, hz, residual = _first_mode(k, mat.M, trace, tip, solver)
    if shared:
        from research.mistuning.pressure import METHODS, labels_from_distance, partition

        labels, distances = partition(blade, cells, panels, points)
        side = labels_from_distance(distances, METHODS["shared"][1])
        weights = np.zeros(len(points))
        for i in (0, 1):
            mask = (side == i) | (side == -1)
            weights[mask] += work_weights(
                blade, panels[labels == i], phi, points[mask], order=order, neighbors=neighbors
            )
    else:
        weights = work_weights(blade, panels, phi, points, order=order, neighbors=neighbors)
    pad = x.size - blade.size
    return Aero(
        coefficients(weights @ pressure),
        np.pad(coord, (0, pad)),
        np.pad(phi, (0, pad)),
        hz,
        state.residual,
        residual,
    )


def reference():
    """Optional, in-memory read of the official 2025 R1 Fig. 45.21. No image is cached."""
    from PIL import Image

    url = (
        "https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/"
        "graphics/gtec_mistuning_23.png"
    )
    with urlopen(
        Request(url, headers={"User-Agent": "NHP/1.0 (+https://github.com/tianshao1992/nhp)"}),
        timeout=60,
    ) as response:
        data = response.read(100_000)
    if (
        sha256(data).hexdigest()
        != "61be82252c4156c1d4d578f339404751075ee7904a27a1a786a05416204aac50"
    ):
        raise ValueError("Figure changed. Check the axes and marker geometry before digitizing.")
    rgb = np.asarray(Image.open(BytesIO(data)).convert("RGB"))
    return _markers(rgb)


def _markers(rgb):
    """Black triangles and squares. Fixed pixel axes on the original 540×371 image."""
    if rgb.shape != (371, 540, 3):
        raise ValueError("Unexpected figure size")
    dark = (rgb < 100).all(-1)
    values = np.empty(22, complex)
    for nd, x in zip(range(-11, 11), np.rint(np.linspace(93, 473, 22)).astype(int), strict=True):
        rows = np.flatnonzero(dark[31:301, x - 2 : x + 3].sum(1) >= 2) + 31
        groups = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
        if len(groups) != 2 or any(not 2 <= len(g) <= 8 for g in groups):
            raise ValueError("Expected two distinct marker centres per nodal diameter")
        loss, stiffness = [(259 - g.mean()) * 40000 / 28.5 for g in groups]
        values[nd % 22] = stiffness + 1j * loss
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=td45.DEFAULT)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--softening", action="store_true")
    parser.add_argument("--shared", action="store_true", help="Use both sides near a thin edge")
    parser.add_argument("--order", type=int, default=3, help="Gauss points per face direction")
    parser.add_argument("--reference", action="store_true", help="Read the vendor plot online")
    args = parser.parse_args()
    result = study(
        args.file,
        solver=args.solver,
        softening=args.softening,
        order=args.order,
        shared=args.shared,
    )
    print("First blade mode [Hz]", result.frequency)
    print(
        "Max norm of mass-normalized mode", np.linalg.norm(result.mode.reshape(-1, 3), axis=1).max()
    )
    print("Static / modal residual", result.static_residual, result.modal_residual)
    print("Signed ND, predicted real and imaginary [s^-2], * interpolated")
    for n, value in zip(ND, result.coefficients, strict=True):
        print(f"{n:3} {' ' if n in CFD else '*'} {value.real:10.0f} {value.imag:10.0f}")
    if args.reference:
        ref = reference()
        for mask in (np.isin(ND, CFD), ~np.isin(ND, CFD)):
            delta = result.coefficients[mask] - ref[mask]
            print(
                mask.sum(),
                "points: relative L2 / max component differences [s^-2]",
                np.linalg.norm(delta) / np.linalg.norm(ref[mask]),
                abs(delta.real).max(),
                abs(delta.imag).max(),
            )
        a = result.coefficients
        print("Real-part sign differences, ND", ND[np.sign(a.real) != np.sign(ref.real)])
        for label, trial in (
            ("Nominal", a),
            ("Opposite mode sign", -a),
            ("Opposite ND", a[-ND]),
            ("Conjugated", a.conj()),
            ("Missing CFX phase rotation", -1j * a),
        ):
            print(label, "relative L2", np.linalg.norm(trial - ref) / np.linalg.norm(ref))


if __name__ == "__main__":
    main()
