"""弱模态、实体近零空间和弹簧内力 / Small checks without external datasets."""

import numpy as np
from numpy.linalg import norm
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve

from nhp.fem import PCG, PortUpdate, assemble_h8, rigid_body_modes
from nhp.tools.Results import write_csv
from research.sparse_solvers.run import record
from research.sparse_solvers.systems import weak_mode


def solid(nx, width, poisson):
    """Unit H8 cubes before imposing supports. 尚未约束刚体运动。"""
    nodes = np.indices((nx + 1, width + 1, width + 1)).reshape(3, -1).T
    grid = np.arange(len(nodes)).reshape(nx + 1, width + 1, width + 1)
    origins = grid[:-1, :-1, :-1].ravel()
    face = grid[[0, 1, 1, 0], [0, 0, 1, 1], 0]
    cells = origins[:, None] + np.r_[face, face + 1]
    fe = assemble_h8(nodes, cells, young=1.0, poisson=poisson, density=1.0)
    return fe, nodes


def cantilever(nx=24, width=4, *, poisson=0.3):
    """Dimensionless unit cubes, clamped at x=0. 末节点为自由端的一个角点。"""
    fe, nodes = solid(nx, width, poisson)
    free = np.flatnonzero(np.repeat(nodes[:, 0] > 0, 3))
    return fe.restrict(free).K, rigid_body_modes(nodes)[free]


def iterative(a, modes, side=50):
    """Known exact soft direction versus six approximate elasticity candidates."""
    model = weak_mode(side)
    u = np.sin(np.arange(1, side + 1) * np.pi / (side + 1))
    first = np.outer(u, u).ravel()
    tip = np.zeros(a.shape[0])
    tip[-1] = 1.0
    ref = spsolve(a, tip)
    cases = [
        ("weak", model.a, model.b[:, 0], model.reference[:, 0], {}),
        ("weak+mode", model.a, model.b[:, 0], model.reference[:, 0], dict(coarse=first)),
        ("H8", a, tip, ref, {}),
        ("H8+V", a, tip, ref, dict(preconditioner="amg")),
        ("H8+V+rigid", a, tip, ref, dict(preconditioner="amg", candidates=modes)),
    ]
    for name, matrix, b, reference, options in cases:
        result = PCG(matrix, **options).solve(b, maxiter=2000)
        yield dict(
            case=name,
            n=len(b),
            steps=result.steps,
            residual=result.residual,
            scaled_residual=result.scaled_residual,
            converged=result.converged,
            forward=norm(result.x - reference) / norm(reference),
        )


def springs(k):
    """Two copies of the beam with two tip springs. Signed force from a saddle system."""
    n = k.shape[0]
    a = sparse.block_diag([k, k], format="csc")
    tip = sparse.eye(n, format="csr")[-2:].T
    ports = sparse.vstack([tip, -tip], format="csr")
    loads = np.vstack([tip.toarray(), np.zeros((n, 2))])
    update = PortUpdate(splu(a).solve, ports)
    cases = [np.array([s, 2 * s]) for s in (0.0, 1.0, 1e8, 1e14, 1e20)]
    for stiffness, (x, f) in zip(cases, update.sweep(loads, cases), strict=True):
        # Independent augmented solve. Remove disabled springs, never compute 1/0.
        if stiffness[0]:
            saddle = sparse.bmat(
                [[a, ports], [ports.T, -sparse.diags(1 / stiffness)]], format="csc"
            )
            ref = spsolve(saddle, np.vstack([loads, np.zeros((2, 2))]))
            x_ref, f_ref = ref[:-2], ref[-2:]
        else:
            x_ref, f_ref = spsolve(a, loads), np.zeros_like(f)
        yield dict(
            stiffness=stiffness[0],
            displacement=norm(x - x_ref) / norm(x_ref),
            force_abs=norm(f - f_ref),
            recovered_force_abs=norm(stiffness[:, None] * (ports.T @ x) - f_ref),
            equilibrium=norm(a @ x + ports @ f - loads) / norm(loads),
        )


if __name__ == "__main__":
    with record("verification", dict(nx=24, width=4, side=50)) as folder:
        a, modes = cantilever()
        for name, cases in (("pcg", iterative(a, modes)), ("ports", springs(a))):
            rows = list(cases)
            write_csv(folder / f"{name}.csv", rows)
            for row in rows:
                print(row)
