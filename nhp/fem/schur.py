"""子域内稀疏分解，界面上迭代 / Matrix-free Schur PCG for real SPD systems."""

from copy import copy
from dataclasses import dataclass, replace
from numbers import Integral
from statistics import median
from time import perf_counter

import numpy as np
from scipy.linalg import norm
from scipy.sparse import coo_matrix, csr_matrix, issparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import LinearOperator, SuperLU, cg, splu

from .pcg import _coarse
from .residual import _checked_residual, _column_norms

_BATCH = 24


def layer_partition(graph, parts, *, seed=0, peripheral=True):
    """Cut whole distance layers of a connected, undirected sparse graph.

    Each vertex gets one label. Repeat node labels for all their DOFs before
    passing them to SchurPCG. Include every coupling, even across components.
    从远端重新分层，按累计顶点数近似等分。层宽不均时不保证均衡。
    """
    if not issparse(graph) or graph.ndim != 2 or graph.shape[0] != graph.shape[1]:
        raise ValueError("Expected a square sparse graph")
    n = graph.shape[0]
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (parts, seed)):
        raise ValueError("Expected integer parts and seed")
    if not 0 <= seed < n or not 2 <= parts <= (n + 1) // 2:
        raise ValueError("Expected a valid seed and enough vertices for distinct interiors")
    # Treat either orientation as an edge, regardless of sign or units.
    edges = csr_matrix(graph, dtype=bool, copy=True)
    edges.eliminate_zeros()
    distance = dijkstra(edges, directed=False, indices=seed, unweighted=True)
    if not np.isfinite(distance).all():
        raise ValueError("Expected a connected graph")
    if peripheral:
        distance = dijkstra(edges, directed=False, indices=distance.argmax(), unweighted=True)
    layer = distance.astype(np.intp)
    counts = np.bincount(layer)
    if len(counts) < 2 * parts - 1:
        raise ValueError("Too few layers for nonempty interiors. Use fewer parts or another seed")

    # Pick the layer whose population midpoint is nearest each quantile.
    # Reserve one layer per remaining cut and one per remaining interior.
    mid = np.cumsum(counts) - 0.5 * counts
    cuts = np.searchsorted((mid[:-1] + mid[1:]) / 2, np.arange(1, parts) * (n / parts))
    lower = 1
    for i, cut in enumerate(cuts):
        upper = len(counts) - 2 * (parts - i - 1)
        cuts[i] = min(max(cut, lower), upper)
        lower = cuts[i] + 2
    # Every edge spans at most one layer. No edge jumps over a separator.
    labels = np.searchsorted(cuts, np.arange(len(counts)))
    labels[cuts] = -1
    return labels[layer]


@dataclass(frozen=True)
class SchurResult:
    """x has the input shape. All diagnostics are per RHS, including vectors."""

    x: np.ndarray
    steps: np.ndarray
    residual: np.ndarray
    scaled_residual: np.ndarray
    restarts: np.ndarray
    converged: bool


@dataclass(frozen=True)
class _Domain:
    interior: np.ndarray
    trace: np.ndarray
    coupling: csr_matrix
    factor: SuperLU
    condensed: np.ndarray | None = None

    def action(self, v):
        """Apply Bᵀ Aᵢᵢ⁻¹ B to local trace columns. 共用同一局部算子。"""
        if self.condensed is not None:
            return self.condensed @ (v.toarray() if issparse(v) else v)
        rhs = self.coupling @ v
        if issparse(rhs):
            rhs = rhs.toarray(order="F")
        return self.coupling.T @ self.factor.solve(rhs)

    def panel(self, cols):
        """Form a few columns of Bᵀ Aᵢᵢ⁻¹ B for calibration or storage."""
        rhs = self.coupling[:, cols].toarray(order="F")
        return self.coupling.T @ self.factor.solve(rhs)

    def condense(self):
        """Cache one symmetric trace block without materializing all interior responses."""
        n = len(self.trace)
        c = np.empty((n, n))
        for j in range(0, n, _BATCH):
            stop = min(j + _BATCH, n)
            cols = slice(j, stop)
            c[:, cols] = self.panel(cols)
            # Only the leading square is complete. 分批配对，避免再复制整个稠密块。
            lower, upper = c[cols, :stop], c[:stop, cols].T
            if not np.isfinite(c[:, cols]).all() or norm(lower - upper) > 1e-10 * norm(lower):
                raise ArithmeticError("Non-finite or asymmetric local Schur correction")
            lower[:] = 0.5 * lower + 0.5 * upper
            upper[:] = lower
        return replace(self, condensed=c)


def _costs(part, batch_size=1):
    """Estimate seconds per backsolve action, dense action and complete local build."""
    m = len(part.trace)
    v = np.linspace(0.5, 1.5, m)
    if batch_size > 1:
        v = np.tile(v[:, None], (1, batch_size))

    def elapsed(fn):
        start = perf_counter()
        fn()
        return perf_counter() - start

    sparse = median(elapsed(lambda: part.action(v)) for _ in range(3))
    # Time a real panel, then release it. Sample at most 8 MiB of dense rows.
    width = min(m, _BATCH)
    panel = elapsed(lambda: part.panel(slice(0, width)))
    rows = min(m, max(1, (1 << 20) // m))
    sample = np.ones((rows, m))
    dense = median(elapsed(lambda: sample @ v) for _ in range(3)) * m / rows
    return sparse, dense, panel * m / width


def _select_cache(domains, budget, actions, batch_size=1):
    """Compare positive savings per byte with the best single affordable block."""
    choices = []
    for i, part in enumerate(domains):
        m = len(part.trace)
        size = 8 * m**2
        if not 0 < size <= budget or actions * batch_size <= (m + _BATCH - 1) // _BATCH:
            continue
        sparse, dense, build = _costs(part, batch_size)
        # 留出估算余量。This is a timing heuristic, not a guarantee.
        saving = 0.8 * actions * (sparse - dense) - build
        if saving > 0:
            choices.append((i, size, saving))
    if not choices:
        return []
    best, _, gain = max(choices, key=lambda item: item[2])
    selected, total = [], 0.0
    for i, size, saving in sorted(choices, key=lambda item: -item[2] / item[1]):
        if size <= budget:
            selected.append(i)
            total += saving
            budget -= size
    return selected if total >= gain else [best]


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"Expected a nonnegative integer {name}")
    return int(value)


def _factor(a, *, pivot_floor=0.0):
    """Symmetric permutations and positive pivots for each SPD principal block."""
    try:
        lu = splu(
            a.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0,
            options={"SymmetricMode": True, "Equil": False},
        )
    except RuntimeError as error:
        raise ArithmeticError("Singular subdomain or interface block") from error
    pivots = lu.U.diagonal()
    if (
        not np.array_equal(lu.perm_r, lu.perm_c)
        or not np.isfinite(pivots).all()
        or np.any(pivots <= pivot_floor)
    ):
        raise ArithmeticError("Expected positive definite principal blocks")
    return lu


def _domains(a, labels, interface):
    """Extract only active trace columns, even for many small subdomains."""
    ids = np.flatnonzero(labels >= 0)
    ids = ids[np.argsort(labels[ids], kind="stable")]
    cuts = np.flatnonzero(np.diff(labels[ids])) + 1
    for interior in np.split(ids, cuts):
        # 局部行只允许连接同一子域或界面 / No hidden cross-domain edges.
        local = a[interior].tocoo()
        neighbors = labels[local.col]
        boundary = neighbors == -1
        if np.any((neighbors != labels[interior[0]]) & ~boundary):
            raise ValueError("An edge crosses interiors. Move separator DOFs to the interface")
        trace, col = np.unique(local.col[boundary], return_inverse=True)
        coupling = csr_matrix(
            (local.data[boundary], (local.row[boundary], col)),
            shape=(len(interior), len(trace)),
        )
        inside = ~boundary
        col = np.searchsorted(interior, local.col[inside])
        diagonal = csr_matrix(
            (local.data[inside], (local.row[inside], col)),
            shape=(len(interior), len(interior)),
        )
        yield _Domain(interior, np.searchsorted(interface, trace), coupling, _factor(diagonal))


def _sparse_coarse(boundary, domains, basis):
    """Form W = SZ using only columns supported on each subdomain trace."""
    n, k = basis.shape if basis.ndim == 2 else (0, 0)
    if n != boundary.shape[0] or not 0 < k <= n or basis.dtype.kind not in "iuf":
        raise ValueError("Expected real sparse interface modes of shape (n, k)")
    z = csr_matrix(basis, dtype=float, copy=True)
    z.sum_duplicates()
    z.eliminate_zeros()
    if not np.isfinite(z.data).all():
        raise ValueError("Expected finite sparse interface modes")

    # COO sums overlapping interface contributions, even for nonlocal bases.
    rows, columns, values = [], [], []
    for part in domains:
        t = part.trace
        local = z[t]
        active = np.unique(local.indices)
        for j in range(0, len(active), _BATCH):
            cols = active[j : j + _BATCH]
            block = part.action(local[:, cols])
            i, j_local = np.nonzero(block)
            rows.append(t[i])
            columns.append(cols[j_local])
            values.append(block[i, j_local])
    w = boundary @ z
    if values:
        correction = coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=z.shape,
        )
        w = w - correction.tocsr()
    # Scale Z and W together so the reduced matrix has unit diagonal.
    gram = (z.T @ w).tocsr()
    diagonal = gram.diagonal()
    if not np.isfinite(gram.data).all() or np.any(diagonal <= 0):
        raise ValueError("Expected positive energy for each sparse coarse vector")
    scale = 1 / np.sqrt(diagonal)
    gram = gram.multiply(scale).multiply(scale[:, None]).tocsr()
    if norm((gram - gram.T).data) > 1e-10 * norm(gram.data):
        raise ArithmeticError("Asymmetric coarse energy after scaling")
    factor = _factor((gram + gram.T) * 0.5, pivot_floor=1e-12)
    return z.multiply(scale).tocsr(), w.multiply(scale).tocsr(), factor


class SchurPCG:
    """Factor the interiors once, solve each new load on the interface Γ.

    labels[i] is -1 on Γ and a nonnegative subdomain ID elsewhere. No edges
    may cross two distinct interiors. Supply a real SPD matrix after eliminating
    constraints. The local pivots and observed curvature do not certify global SPD.

    界面默认用 A_ΓΓ 的对角预条件，principal 改用该主块的稀疏分解。
    coarse 可选少量界面模态，按升序排列的界面自由度逐行给出。
    Dense columns are energy-orthonormalized. A sparse basis retains its
    local support and uses a sparse solve with the scaled Gram matrix.
    No global Schur assembly. cache_bytes optionally stores local Bᵀ Aᵢᵢ⁻¹ B
    blocks, shortest traces first. 上限只计常驻凝聚块，因子和临时工作区另计。
    Interior factors are still needed to condense loads and recover displacements.
    """

    def __init__(self, a, labels, *, preconditioner="jacobi", coarse=None, cache_bytes=0):
        if (
            not issparse(a)
            or a.ndim != 2
            or not a.shape[0]
            or a.shape[0] != a.shape[1]
            or np.iscomplexobj(a)
        ):
            raise ValueError("Expected a nonempty real square sparse matrix")
        labels = np.asarray(labels)
        if labels.shape != (a.shape[0],) or labels.dtype.kind != "i" or np.any(labels < -1):
            raise ValueError("Expected one signed integer label >= -1 per row")
        g = self.interface = np.flatnonzero(labels == -1)
        if not 0 < len(g) < len(labels):
            raise ValueError("Expected both interior and interface DOFs")
        if preconditioner not in ("jacobi", "principal"):
            raise ValueError("Choose jacobi or principal")
        cache_bytes = _nonnegative(cache_bytes, "cache_bytes")

        a = csr_matrix(a, dtype=float, copy=True)
        a.sum_duplicates()
        a.eliminate_zeros()
        d = a.diagonal()
        if not np.isfinite(a.data).all() or np.any(d <= 0):
            raise ValueError("Expected finite coefficients and positive diagonal")
        self.host = a
        self.scale = 1 / np.sqrt(d)
        # Bound both raw and diagonal-weighted dot products for ordinary loads.
        bounds = np.finfo(float)
        high = max(1.0, self.scale.max())
        self._lower = np.sqrt(bounds.tiny) / min(1.0, self.scale.min()) * high
        self._upper = np.sqrt(bounds.max / len(d)) / high
        defect = a - a.T
        if defect.nnz:
            if norm(defect.data) > 1e-12 * norm(a.data):
                raise ValueError("Expected symmetric positive definite input")
            a = (a + a.T) * 0.5
            a.eliminate_zeros()
        del defect

        self.domains = list(_domains(a, labels, g))
        self.calibration_seconds = 0.0
        if cache_bytes:
            # Prefer short traces, breaking ties by factor size. Keep the original sum order.
            remaining = cache_bytes
            order = sorted(
                enumerate(self.domains), key=lambda item: (len(item[1].trace), -item[1].factor.nnz)
            )
            for index, part in order:
                size = 8 * len(part.trace) ** 2
                if size > remaining:
                    break
                if size:
                    self.domains[index] = part.condense()
                    remaining -= size
        self.boundary = a[g][:, g].tocsr()
        self.factor_nnz = sum(part.factor.nnz for part in self.domains)
        if preconditioner == "principal":
            lu = _factor(self.boundary)
            self.factor_nnz += lu.nnz
            self._base = lu.solve
        else:
            inverse = 1 / d[g]
            self._base = lambda r: (inverse if r.ndim == 1 else inverse[:, None]) * r
        self._t = self._gram = None
        if issparse(coarse):
            self._t, self._st, self._gram = _sparse_coarse(self.boundary, self.domains, coarse)
        elif coarse is not None:
            self._t, self._st = _coarse(self.operator, coarse)

    def with_cache(self, cache_bytes, *, actions, batch_size=1):
        """Return a solver sharing factors, with selected local corrections cached.

        Call between solves on an uncached solver. Estimate the remaining number
        of Schur products at the indicated batch width. Count each panel once,
        not once per column. Selection depends on
        local timings. The original solver and coarse preconditioner stay fixed.
        仅限制持久凝聚块。校准与分批构造另需临时内存。
        """
        budget = _nonnegative(cache_bytes, "cache_bytes")
        count = _nonnegative(actions, "actions")
        width = _nonnegative(batch_size, "batch_size")
        if not width:
            raise ValueError("Expected a positive batch_size")
        if self.cached_bytes:
            raise ValueError("Start from an uncached solver")
        tuned = copy(self)
        tuned.domains = self.domains.copy()
        start = perf_counter()
        selected = _select_cache(self.domains, budget, count, width)
        tuned.calibration_seconds = perf_counter() - start
        for i in selected:
            tuned.domains[i] = self.domains[i].condense()
        return tuned

    @property
    def cached_bytes(self):
        """Actual storage of dense local corrections only. 仅统计已选中的界面块。"""
        return sum(p.condensed.nbytes for p in self.domains if p.condensed is not None)

    @property
    def trace_bytes(self):
        """Resident T and ST array bytes only. 不含 LU、输入基与临时工作区。"""
        if self._t is None:
            return 0
        return sum(
            m.data.nbytes + m.indices.nbytes + m.indptr.nbytes if issparse(m) else m.nbytes
            for m in (self._t, self._st)
        )

    @property
    def coarse_factor_nnz(self):
        """SuperLU storage count for the sparse coarse solve only."""
        return self._gram.nnz if self._gram is not None else 0

    @property
    def operator(self):
        """S v = A_ΓΓ v − Σ Bᵢᵀ Aᵢᵢ⁻¹ (Bᵢ v), Bᵢ = AᵢΓ."""
        return LinearOperator(
            self.boundary.shape, matvec=self._action, matmat=self._action, dtype=float
        )

    def _action(self, v):
        y = self.boundary @ v
        for part in self.domains:
            t = part.trace
            if len(t):
                y[t] -= part.action(v[t])
        if v.ndim == 1 and v.any() and not 0 < v @ y < np.inf:
            raise ArithmeticError("Nonpositive or non-finite Schur curvature")
        return y

    def _coefficients(self, rhs):
        # For dense orthonormalized modes the Gram matrix is the identity.
        return rhs if self._gram is None else self._gram.solve(rhs)

    def _precondition(self, r):
        # Q = T(TᵀST)⁻¹Tᵀ. 双侧投影保持对称 / Q + (I−QS) M⁻¹ (I−SQ).
        if self._t is None:
            return self._base(r)
        c = self._coefficients(self._t.T @ r)
        z = self._base(r - self._st @ c)
        return z + self._t @ (c - self._coefficients(self._st.T @ z))

    def _condense(self, residual):
        f = residual[self.interface]
        for part in self.domains:
            if len(part.trace):
                f[part.trace] -= part.coupling.T @ part.factor.solve(residual[part.interior])
        return f

    def _working(self, b, rtol):
        """Scale risky columns by exact powers of two within a single panel."""
        peak = np.maximum(abs(b.min(axis=0)), abs(b.max(axis=0)))
        with np.errstate(under="ignore"):
            risky = (peak > 0) & ((peak * rtol <= self._lower) | (peak >= self._upper))
        if not np.any(risky):
            return b, None
        exponent = np.where(risky, np.frexp(peak)[1], 0)
        with np.errstate(under="ignore"):
            work = np.ldexp(b, -exponent)
            if not np.array_equal(np.ldexp(work, exponent), b):
                raise ArithmeticError("Rescale the load: lost a component within one column")
        return work, exponent

    def _restore(self, b, exponent, result, rtol):
        if exponent is None:
            return result
        x, steps, raw, scaled, restarts = result
        with np.errstate(over="ignore", under="ignore"):
            physical = np.ldexp(x, exponent)
            returned = np.ldexp(physical, -exponent)
        if not np.isfinite(returned).all():
            raise ArithmeticError("Rescale the load: solution outside the finite range")
        # Exact inverse scaling preserves both relative residuals. If rounding
        # altered the returned field, check that field in the working units.
        if not np.array_equal(x, returned):
            weight = self.scale if b.ndim == 1 else self.scale[:, None]
            _, raw, scaled = self._check(
                b, returned, rtol, _column_norms(b), _column_norms(weight * b)
            )
        return physical, steps, raw, scaled, restarts

    def _start(self, b, rtol, nb, ns):
        """Compute the initial trace and condensed residual after coarse correction."""
        target = rtol * np.minimum(nb, ns / self.scale[self.interface].max())
        bounds = np.finfo(float)
        if not np.all((target > np.sqrt(bounds.tiny)) & (target < np.sqrt(bounds.max))):
            raise ArithmeticError("Rescale the load before solving")
        r = self._condense(b)
        if self._t is None:
            u = np.zeros_like(r)
        else:
            u = self._t @ self._coefficients(self._t.T @ r)
            r -= self._action(u)
        return u, r, target

    def _iterate(self, u, r, target, maxiter):
        """Independent CG recurrences sharing matrix products and triangular solves."""

        def dot(x, y):
            return np.einsum("ij,ij->j", x, y)

        steps = np.zeros(len(target), dtype=int)
        active = np.arange(len(target))
        # Column norms and conjugacy coefficients are independent, even for repeated loads.
        # 收敛列退出，避免零方向和秩亏。最终在原方程上复核。
        p = rho = None
        for _ in range(maxiter):
            keep = _column_norms(r) > target[active]
            if not keep.all():
                active, r = active[keep], r[:, keep]
                if not len(active):
                    break
                if p is not None:
                    p, rho = p[:, keep], rho[keep]
            z = self._precondition(r)
            new = dot(r, z)
            p = z if p is None else z + p * (new / rho)
            rho = new
            q = self._action(p)
            curvature = dot(p, q)
            if not np.all((rho > 0) & np.isfinite(rho) & (curvature > 0) & np.isfinite(curvature)):
                raise ArithmeticError("Nonpositive or non-finite Schur curvature")
            alpha = rho / curvature
            u[:, active] += p * alpha
            r -= q * alpha
            steps[active] += 1
        return u, steps

    def _recover(self, b, u):
        """Recover xᵢ = Aᵢᵢ⁻¹(bᵢ − Bᵢ u) for a vector or a narrow load panel."""
        x = np.empty_like(b)
        x[self.interface] = u
        for part in self.domains:
            i = part.interior
            x[i] = part.factor.solve(b[i] - part.coupling @ u[part.trace])
        return x

    def _check(self, b, x, rtol, nb, ns):
        """Check nonzero loads on the original system, compensating risky columns."""
        residual = _checked_residual(self.host, x, b, self.scale, rtol * nb, rtol * ns)
        scale = self.scale if b.ndim == 1 else self.scale[:, None]
        if not np.isfinite([nb, ns]).all():
            raise ArithmeticError("Non-finite load norm")
        raw = _column_norms(residual) / nb
        scaled = _column_norms(scale * residual) / ns
        if not np.isfinite([raw, scaled]).all():
            raise ArithmeticError("Non-finite true residual")
        return residual, raw, scaled

    def _column(self, b, rtol, maxiter, retry=None):
        """Solve a single load or continue a failed panel column with its remaining budget."""
        if not b.any():
            return np.zeros_like(b), 0, 0.0, 0.0, 0
        g = self.interface
        nb, ns = norm(b), norm(self.scale * b)
        # 保守绝对容差 / Bound both full residuals assuming exact local recovery.
        atol = rtol * min(nb, ns / self.scale[g].max())
        if not np.sqrt(np.finfo(float).tiny) < atol < np.sqrt(np.finfo(float).max):
            raise ArithmeticError("Rescale the load before solving")

        if retry is None:
            residual, steps, restarts = b, 0, 0
        else:
            x, residual, steps, raw, scaled = retry
            restarts = 1

        def count(_):
            nonlocal steps
            steps += 1

        op = self.operator
        pre = LinearOperator(op.shape, matvec=self._precondition, dtype=float)
        while True:
            previous = steps
            f = self._condense(residual)
            start = None if self._t is None else self._t @ self._coefficients(self._t.T @ f)
            target = min(atol, 0.1 * norm(f)) if restarts else atol
            du, info = cg(
                op,
                f,
                x0=start,
                M=pre,
                atol=target,
                rtol=0,
                maxiter=maxiter - steps,
                callback=count,
            )
            if info < 0:
                raise ArithmeticError(f"Schur PCG breakdown {info}")
            update = self._recover(residual, du)
            if restarts:
                update += x
                if np.array_equal(update, x):
                    return x, steps, raw, scaled, restarts
            x = update
            residual, raw, scaled = self._check(b, x, rtol, nb, ns)
            # 无界面迭代时至多再作一次缺陷校正，避免舍入误差导致空转。
            if max(raw, scaled) <= rtol or steps >= maxiter or (previous == steps and restarts):
                return x, steps, raw, scaled, restarts
            restarts += 1

    def _batch(self, b, rtol, maxiter):
        """Recover once per domain. 只对未通过复核且尚有预算的列做缺陷校正。"""
        nb = _column_norms(b)
        ns = _column_norms(self.scale[:, None] * b)
        u, r, target = self._start(b, rtol, nb, ns)
        u, steps = self._iterate(u, r, target, maxiter)
        return self._finish(b, u, steps, rtol, maxiter, nb, ns)

    def _finish(self, b, u, steps, rtol, maxiter, nb, ns):
        x = self._recover(b, u)
        residual, raw, scaled = self._check(b, x, rtol, nb, ns)
        restarts = np.zeros_like(steps)
        for j in np.flatnonzero((np.maximum(raw, scaled) > rtol) & (steps < maxiter)):
            retry = x[:, j], residual[:, j], int(steps[j]), raw[j], scaled[j]
            x[:, j], steps[j], raw[j], scaled[j], restarts[j] = self._column(
                b[:, j], rtol, maxiter, retry
            )
        return x, steps, raw, scaled, restarts

    def _packed(self, rhs, rtol, maxiter, width, select=None):
        """Condense once, group live interface loads and scatter to their input columns.

        The private selector is for experiments between verified batches.
        全场工作区限于每批，另为所有载荷保存凝聚后的界面残差。
        """
        count = rhs.shape[1]
        g = self.interface
        x = np.zeros_like(rhs)
        steps, restarts = np.zeros((2, count), dtype=int)
        raw, scaled = np.zeros((2, count))
        cols = np.flatnonzero(rhs.any(axis=0))
        residual = np.empty((len(g), count), order="F")
        nb, ns, target, size = np.zeros((4, count))
        for j in range(0, len(cols), width):
            ids = cols[j : j + width]
            b, _ = self._working(rhs[:, ids], rtol)
            nb[ids], ns[ids] = _column_norms(b), _column_norms(self.scale[:, None] * b)
            u, r, target[ids] = self._start(b, rtol, nb[ids], ns[ids])
            x[np.ix_(g, ids)] = u
            residual[:, ids] = r
            size[ids] = _column_norms(r)
        active = size[cols] > target[cols]
        live, idle = cols[active], cols[~active]
        # Fill the last live batch with idle columns so recovery remains batched.
        order = np.concatenate((live, idle))
        solver = self
        for j in range(0, len(order), width):
            ids = order[j : j + width]
            u = x[np.ix_(g, ids)]
            used = np.zeros(len(ids), dtype=int)
            if j < len(live):
                u, used = solver._iterate(u, residual[:, ids], target[ids], maxiter)
            b, exponent = self._working(rhs[:, ids], rtol)
            block = solver._finish(b, u, used, rtol, maxiter, nb[ids], ns[ids])
            x[:, ids], steps[ids], raw[ids], scaled[ids], restarts[ids] = self._restore(
                b, exponent, block, rtol
            )
            if j == 0 and select is not None and len(live) > width:
                # Only spend a cache budget after full-system acceptance of the pilot.
                if not restarts[ids].any() and np.maximum(raw[ids], scaled[ids]).max() <= rtol:
                    solver = select(steps[ids], len(live) - width)
        return SchurResult(
            x, steps, raw, scaled, restarts, bool(max(raw.max(), scaled.max()) <= rtol)
        )

    def _loads(self, b, rtol, maxiter, batch_size):
        b = np.asarray(b)
        if (
            b.ndim not in (1, 2)
            or len(b) != self.host.shape[0]
            or not b.size
            or b.dtype.kind not in "iuf"
            or not np.isfinite(b).all()
        ):
            raise ValueError("Expected finite real loads of shape (n,) or (n, m)")
        if (
            not 0 < rtol < 1
            or isinstance(maxiter, bool)
            or not isinstance(maxiter, Integral)
            or maxiter < 1
        ):
            raise ValueError("Expected 0 < rtol < 1 and a positive iteration budget")
        width = _nonnegative(batch_size, "batch_size")
        if not width:
            raise ValueError("Expected a positive batch_size")
        return np.asarray(b, dtype=float), width

    def solve(self, b, *, rtol=1e-8, maxiter=1500, batch_size=1, pack=False):
        """Share interface work across up to batch_size independent loads.

        pack=True regroups columns by their actual need for interface iterations.
        It stores an additional interface by load array. 零界面载荷仍恢复内点。
        Extreme loads are rescaled independently inside each panel. Reject
        columns that cannot be scaled without losing a component.
        内点恢复与原方程复核共享多列乘法，必要的缺陷校正仍按列处理。
        """
        b, width = self._loads(b, rtol, maxiter, batch_size)
        rhs = b.reshape(len(b), -1)
        if not isinstance(pack, bool):
            raise ValueError("Expected a boolean pack flag")
        if pack and rhs.shape[1] > width:
            return self._packed(rhs, rtol, maxiter, width)
        x = np.zeros_like(rhs)
        steps, restarts = np.zeros((2, rhs.shape[1]), dtype=int)
        raw, scaled = np.zeros((2, rhs.shape[1]))
        for start in range(0, rhs.shape[1], width):
            panel = rhs[:, start : start + width]
            if panel.shape[1] == 1:
                ids, solve = start, self._column
            else:
                live = np.flatnonzero(panel.any(axis=0))
                if not len(live):
                    continue
                ids = (
                    slice(start, start + len(live)) if len(live) == panel.shape[1] else start + live
                )
                solve = self._batch
            load, exponent = self._working(rhs[:, ids], rtol)
            result = solve(load, rtol, maxiter)
            x[:, ids], steps[ids], raw[ids], scaled[ids], restarts[ids] = self._restore(
                load, exponent, result, rtol
            )
        passed = bool(max(raw.max(), scaled.max()) <= rtol)
        return SchurResult(x.reshape(b.shape), steps, raw, scaled, restarts, passed)
