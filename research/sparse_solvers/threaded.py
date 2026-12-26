"""多线程 CPU 基线 / Jacobi PCG with PyTorch CSR matrix-vector products."""

from contextlib import contextmanager
from math import isfinite

import numpy as np
import torch


@contextmanager
def threaded(a, threads=8):
    """Use a full real SPD matrix. The caller checks the final true residual.

    线程数是进程级设置。Run sequential solves in this scope, without other Torch work.
    """
    n = a.shape[0]
    if a.format != "csr" or a.shape != (n, n) or a.dtype != np.float64:
        raise ValueError("Expected a square float64 CSR matrix")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        matrix = torch.sparse_csr_tensor(
            *map(torch.from_numpy, (a.indptr, a.indices, a.data)),
            size=a.shape,
            check_invariants=True,
        )
        diagonal = torch.from_numpy(a.diagonal())
        if not (diagonal > 0).all():
            raise ValueError("Jacobi PCG requires a positive diagonal")
        inverse = diagonal.reciprocal()
        p, q, z = (torch.empty_like(inverse) for _ in range(3))

        def solve(b, rtol, maxiter):
            if np.shape(b) != (n,) or np.iscomplexobj(b) or not 0 < rtol < 1 or maxiter < 1:
                raise ValueError("Expected a real vector, 0 < rtol < 1 and positive maxiter")
            # 零初值 / r₀ = b, zₖ = diag(A)⁻¹ rₖ, ρₖ = rₖᵀ zₖ.
            r = torch.from_numpy(np.array(b, dtype=np.float64, copy=True))
            x = torch.zeros_like(r)
            target = rtol * r.norm().item()
            if target == 0:
                return x.numpy(), 0
            torch.mul(inverse, r, out=p)
            rho = r.dot(p).item()
            for step in range(1, maxiter + 1):
                torch.mv(matrix, p, out=q)
                curvature = p.dot(q).item()
                if not (0 < curvature and isfinite(curvature) and 0 < rho and isfinite(rho)):
                    raise ArithmeticError("PCG breakdown: check scaling and positive definiteness")
                alpha = rho / curvature
                x.add_(p, alpha=alpha)
                r.add_(q, alpha=-alpha)
                if r.norm().item() <= target or step == maxiter:
                    return x.numpy(), step
                torch.mul(inverse, r, out=z)
                updated = r.dot(z).item()
                p.mul_(updated / rho).add_(z)
                rho = updated

        yield solve
    finally:
        torch.set_num_threads(previous)
