# 稀疏求解复用与非线性校正

[有限元接口](fem.md) · [端口谐波平衡](contact_krylov.md) · [扫频算法](algorithms.md) · [稀疏配对脚本](../research/sparse_solvers/reuse_benchmark.py) · [叶冠离散与调度](warp_distributed.md)

## 什么时候可以共用一次分解

考虑一根轴向等截面的杆，离散成相邻的 $L$ 层，首尾绝热。截面刚度 $A$ 实对称正定，层间耦合 $D$ 是半正定对角阵。每层满足

$$
A x_i + D\sum_{j\in\mathcal N(i)}(x_i-x_j)=b_i.
$$

首尾只各有一个邻层。一般情形下，正交 DCT-II 将链式耦合对角化。第 $j$ 个模态的矩阵是 $A+4\sin^2(j\pi/(2L))D$，$j=0,\ldots,L-1$。相同稀疏结构允许复用符号分析，各模态的数值分解通常不同。[solve_layers](../nhp/fem/layers.py) 在两个可证明的条件下进一步复用数值分解。

| 工况 | 原路径 | 当前路径 | 必须复核 |
|---|---|---|---|
| $D=0$，各层载荷不同 | 变换后重复分解相同截面 | 分解一次，按最多 16 列分组回代 | 每个独立载荷的相对误差 |
| 载荷逐层完全相同 | 分解所有模态 | 只解常量模态并复制结果 | 两端通量和所有相邻层位移差 |
| 非零耦合且异载 | DCT 和各阶分解 | 保留原算法 | 每层平衡和全场偏差 |

即使各层载荷只相差一点，也不能把差异置零。无耦合时，对截面 $A=[1]$、载荷 $[1,10^{17},0,10^{-13}]^T$，逐层解必须再现输入。经过正逆 DCT，大分量的舍入会淹没小分量。只看全场相对范数很容易漏检。对应回归见 [test_layers](../tests/test_layers.py)。

~~~python
import numpy as np
from scipy import sparse
from nhp.fem import solve_layers

b = np.array([[1.0], [1e17], [0.0], [1e-13]])
x = solve_layers(sparse.eye(1), [0.0], b)
np.testing.assert_allclose(x, b, rtol=1e-15, atol=0)
~~~

## 改变数值后，GPU 能沿用什么

载荷变、矩阵不变时，已有分解可以直接回代。刚度变、稀疏模式不变时，旧因子一般不能再用。此时可以节省排序、符号分析和反复申请工作区的开销。用 [cudss_sequence](../nhp/fem/_cudss.py) 在一条 CUDA 流上保留 CSR 坐标、数值缓冲和右端工作区。初始分析一次，后续将新数值复制到原地址，每次都重新执行 `FACTORIZATION`。Warp 装配与这里的 cuDSS 直接求解可以独立选择。

~~~python
import numpy as np
from scipy.sparse import diags
from nhp.fem import cudss_sequence

A = diags([-1., 3., -1.], [-1, 0, 1], shape=(40, 40), format="csr")
B = np.column_stack((np.ones(40), np.linspace(-1., 1., 40)))
A1 = A.copy()
A1.setdiag(A.diagonal() + 0.1)
with cudss_sequence(A, width=2) as solve:
    X = solve(B)
    solve.refactor(A1)
    Y = solve(B)
np.testing.assert_allclose(A @ X, B, atol=1e-12)
np.testing.assert_allclose(A1 @ Y, B, atol=1e-12)
~~~

要求 cuDSS 1.x、CuPy 与 nvmath。输入为主机端完整双精度实正定 CSR。合并重复坐标后检查整套行指针和列号，包含显式零。相同非零元个数并不能保证可以复用。右端形状可取 `(n,)`、`(n, 1)` 或 `(n, width)`，解返回主机。仅在创建时的线程和设备上使用。更新失败后退出上下文并重新创建，防止误用旧因子。正对角只是必要条件，仍须检查分解状态和逐列真残差。复动刚度、不定系统及接触状态引起的模式变化都超出适用范围。

[序列实验](../research/sparse_solvers/sequence_benchmark.py)以 $K_j=K+\alpha_j\operatorname{diag}(K)$ 表示原矩阵加对角扰动，$\alpha_j$ 依次为 $0,10^{-5},10^{-3},10^{-2}$。每个矩阵共用八列载荷。对每列分别检查 $\|K_j x-b\|_2/\|b\|_2$、相对独立 SuperLU 解的差及两条路径的解差，原矩阵另有一列已知制造解。验收阈值为 $10^{-9}$。计时从主机输入到主机输出，含四次数值分解、回代、传输和释放，独立参考与精度检查另计。

[八层实验](../research/sparse_solvers/layered.py)对非均匀热源用 `solve_layers(A, d, b, cuda=True)`。正逆余弦变换和移位矩阵形成留在 CPU，GPU 逐模态分解和回代。默认路径用 SuperLU。`pardiso_threads` 启用 CPU PARDISO，不能同时指定 `cuda=True`。无耦合时，最后不足整块的多列右端补零回代，再只取原列。回到完整耦合方程检查原始与对角缩放残差，独立核对六个测点。轴向热流在求和时抵消，横向散热 $Q$ 应等于总输入。用 $|Q-\sum b_i|/\sum |b_i|$ 避免热源与热汇相抵时除零，全零输入单列为无效基准。

| 同机对照，提交 `34a1e71` | 基线 | 改动 | RTX 5090 Laptop | A40 | RTX 3090 |
|---|---|---|---:|---:|---:|
| Rail 79,841，四个矩阵 | cuDSS 每次分析 | cuDSS 分析一次 | 3.43 倍 | 3.58 倍 | 3.52 倍 |
| 相同序列，CPU | PARDISO 每次分析 | PARDISO 分析一次 | 1.84 倍 | 1.67 倍 | 1.98 倍 |
| 派生八层，638,728 自由度 | PARDISO 分析一次 | cuDSS 分析一次 | 1.92 倍 | 2.20 倍 | 1.81 倍 |

每列对应一台主机，CPU 与 BLAS 限一线程。预热后轮换次序四轮，取两组中位耗时之比。首行各轮比值合计范围 3.27–3.59，最后一行 1.80–2.22。八层使用公开截面和七个循环热源，人为指定轴向耦合，完整方程相对残差低于 $6\times10^{-13}$，测点相对差低于 $2\times10^{-13}$。不同平台第五列渐变载荷和耦合系数的浮点末位有差异，仅作同机比较。小问题上即便 GPU 复用有收益，CPU 也可能更快。没有测多线程 CPU 最优值和峰值显存。

按[公开数据说明](../research/sparse_solvers/README.md)准备缓存。无公开数据时可先将序列的 `--case` 改为 `tridiagonal`。序列输出 JSON，`layered.csv` 记录各轮残差、热平衡与测点差。复核 [GPU 状态和变模式反例](../tests/test_cudss_sequence.py)及[基准失效处理](../tests/test_sequence_benchmark.py)时，须单列缺少后端导致的跳过。

~~~bash
python -m unittest tests.test_cudss_sequence tests.test_layers tests.test_sequence_benchmark
python -m research.sparse_solvers.sequence_benchmark --backend cudss --case rail79841 --repeat 4
python -m research.sparse_solvers.sequence_benchmark --backend pardiso --case rail79841 --repeat 4
python -m research.sparse_solvers.layered --section 79841 --layers 8 --strength 1 --threads 1 --methods DCT-cuDSS --repeat 4 --rtol 1e-8
~~~

### 两个容易改变分层结果的细节

**热交换是否还存在。** [派生钢轨](../research/sparse_solvers/layered.py)取集总质量向量 $m$ 和正的无量纲强度 $s$，令 $d_i=s\,m_i \sum_{uv}K_{uv}/\sum_j m_j$。扩散项正负相消，剩下的边界散热可能很小。取

$$
K=\begin{bmatrix}1&t&-1\\t&1&-1\\-1&-1&2\end{bmatrix},\qquad t=2^{-54}.
$$

顺序主子式为 $1,1-t^2,2t(1-t)$，均为正。先逐行求和再相加可能把 $2t$ 舍入为零，意外转入完全无耦合路径。用 `math.fsum` 直接累加 CSR 存储值和集总质量，再用 `frexp` 与 `ldexp` 单独传递二进制指数，防止仅改变质量单位就让中间比值溢出。分母、散热和各层耦合必须有限且为正。先前装配已舍去的系数无法恢复，极端病态例只用于核对耦合构造，不要求用双精度完成求逆。

本机对 Rail 79,841 用输入二进制数的精确整数累加作对照。原求和比正确舍入结果低 210 个相邻浮点间隔，新求和精确吻合。代价是一次性耦合准备中位耗时从约 0.60 ms 增至 17.25 ms，单线程预热后交替八轮。该成本不在上述分解计时内。可运行 `python -m unittest tests.test_layers.RailCouplingTests`，其中还包括退化散热、质量单位和不可表示的最终系数。

**排序能改变分解的填充量。** `solve_layers` 默认仍用 SuperLU 的 `MMD_AT_PLUS_A`。仅在 SuperLU 路径上可通过 `superlu_order` 显式选择 `COLAMD`、`MMD_ATA`、`MMD_AT_PLUS_A` 或 `NATURAL`，涵盖普通模态、完全等载和无耦合三条路径。对于新网格，应先在较小截面上检查内存和残差。下面的复算需要已缓存的 Rail 截面。

~~~python
import numpy as np
from nhp.fem import solve_layers
from research.sparse_solvers.layered import inputs, coupled

K, d, b, sensors = inputs(79841, 2, 1.0)
X = solve_layers(K, d, b, superlu_order="COLAMD")
r = coupled(K, d, 2) @ X.ravel() - b.ravel()
assert np.linalg.norm(r) < 1e-9 * np.linalg.norm(b)
Y = sensors @ X.T
~~~

同一提交 `201b450` 的两层派生模型有 159,682 个自由度。Windows 单线程、SciPy 1.17.1、每个新进程先用小矩阵预热。随后各做一次完整求解，含变换、分解和回代，不计数据加载与回代检查。先用 `COLAMD` 得到 0.914 s，再用 `MMD_AT_PLUS_A` 得到 80.533 s。两次完整方程相对残差分别为 $1.16\times10^{-12}$ 以内和 $8.72\times10^{-13}$ 以内。全场相对差约 $4.30\times10^{-14}$，六个测点相对差约 $1.59\times10^{-13}$。排序收益强烈依赖网格，单次观测不能替代多轮配对。

### 弱散热下，为什么残差很小还会有温度偏差

设两端绝热、截面刚度 $A$ 与层间导热 $D$ 恒定。将 $N$ 层倒序，DCT-II 的第 $j$ 个基函数变为原来的 $(-1)^j$ 倍。若逐节点满足 $b_{N-1-i}=b_i$，只需要偶数阶。若满足 $b_{N-1-i}=-b_i$，只需要奇数阶。于是只对受激阶求解

$$
(A+4\sin^2(j\pi/(2N))D)\hat x_j=\hat b_j .
$$

反对称时，常量模态没有热源。若将变换舍入产生的微小均值当成热源，再除以很小的截面散热系数，就会产生几乎不改变热平衡残差的整体温漂。现在按原始输入逐项比较，未受激阶直接置零。PARDISO 与 cuDSS 从第一个受激阶开始分解。同一截面每轮仍只分析一次稀疏模式。非均匀载荷只要有一个数不符合镜像关系，就保留全部模态。完全等载和零耦合仍走原来的单次分解路径。

下面以单自由度截面、七层、$D=1$ 为例。反对称解的中层为零，前三行因此构成独立的良态小系统。以此核验全场，避免拿两种同样含有直流误差的分解器互作标准。

~~~python
import numpy as np
from scipy import sparse
from nhp.fem import solve_layers
from research.sparse_solvers.layered import coupled

b = np.array([.1, .2, .3, 0., -.3, -.2, -.1])[:, None]
A = sparse.eye(1) * 2.0**-44
K = coupled(A, [1.0], len(b))
u = np.linalg.solve(K[:3, :3].toarray(), b[:3])
ref = np.vstack([u, [0.], -u[::-1]])
x = solve_layers(A, [1.0], b)
assert np.max(abs(x - ref)) < 1e-14
assert np.linalg.norm(K @ x - b) / np.linalg.norm(b) < 1e-14
~~~

| 七层，SuperLU | 数值分解次数 | 相对残差 | 全场最大绝对误差 |
|---|---:|---:|---:|
| 全部模态 | 7 | 8.29 × 10⁻¹⁶ | 1.40 × 10⁻⁴ |
| 只算奇数阶 | 3 | 7.31 × 10⁻¹⁶ | 3.33 × 10⁻¹⁶ |

Windows、SciPy 1.17.1 的一次复算。单线程 PARDISO 同样将最大误差从 1.40 × 10⁻⁴ 降至 2.23 × 10⁻¹⁶ 以下。误差大小与变换库的舍入有关。该修正不能消除真实均值受病态截面放大的风险。运行 `python -m unittest tests.test_layers`，可复核奇偶层数、整型取反溢出、相差一个浮点间隔的反例及三种后端。真实设备测试依赖 CUDA 和 cuDSS。

### 没有镜像关系的热源也能保持净热量吗

把原始平衡方程沿所有层相加，每一对相邻层之间的热流都正负相消。因此

$$
A\sum_i x_i=\sum_i b_i,\qquad
\widehat b_0=\frac{1}{\sqrt N}\sum_i b_i .
$$

若同一截面位置既有热源又有热汇，快速余弦变换的常量系数可能受抵消误差支配。这里保留原有的模态选择和全部非零阶变换。对混合正负号的列，浮点输入用 math.fsum，整数输入在转为浮点之前先以 Python 整数求和。只在需要求解常量模态时执行。按列分块，避免一次为整个截面创建 Python 对象。不按阈值判零，极小的真实输入也会影响平均温度。

取 $A=[2^{-44}]$、$D=1$ 和七层载荷 $(0.1,0.2,0.3,-0.1,-0.2,-0.3,\epsilon)$。七层并非反对称。独立参考解将完整矩阵的最后一行换为全 1，右端换为 $\sum b_i/2^{-44}$，按输入浮点数的精确分数求和。比较之前和之后的全场最大绝对误差。

| 末层输入 | 精确均温 | 直接用变换值 | 重算常量系数 |
|---|---:|---:|---:|
| 0 | 0 | $1.3951\times10^{-4}$ | $4.44\times10^{-16}$ |
| $2^{-57}$ | $2^{-13}/7$ | $1.5695\times10^{-4}$ | $5.55\times10^{-16}$ |

首行在修正前的原方程最大绝对残差只有 $3.33\times10^{-16}$，看不出均温偏差。两组都保留七个模态。用以下命令复核，同时覆盖严格镜像、跨块列序、大整数相消和单线程 PARDISO。CUDA 测试还会用相同的参考方程核验 cuDSS。

~~~bash
python -m unittest tests.test_layers tests.test_cudss_sequence
~~~

**代价。** Windows 上以单线程 PARDISO 求解八层、每层 79,841 个未知量的 Rail 截面，层间强度为 1。先预热一对，再交替顺序测六对，计入输入检查、正逆变换、组矩阵、分解和求解。采用 [分层算例](../research/sparse_solvers/layered.py) 的原始七种载荷循环时，混合符号列为零，两版中位时间为 826 和 838 ms。令后四层逐层取前四层的相反数，有 1,025 个混合符号列，两版分别为 812 和 826 ms，范围分别为 788 至 853 和 780 至 915 ms。两组全场和测点均与对照一致，最大相对残差小于 $5.2\times10^{-13}$。这两组没有稳定的速度收益。大量列同时正负交错时，应另测逐列求和的开销。此处的修正只针对轴向常量系数，截面内的病态方向和非零阶的舍入误差仍需核验。

## 复移位扫频共用 Krylov 空间

固定载荷及矩阵，令 $P=(K-\sigma_0 M)^{-1}$。把一个右预条件 Arnoldi 基扩展到 $j$ 列，记 $U_j=P V_j$，则

$$
(K-\sigma M)U_j=V_{j+1}\left[\bar I-(\sigma-\sigma_0)\bar H_j\right].
$$

[ShiftedKrylov.solve_many](../nhp/fem/shifted.py) 用小矩阵最小二乘残差预估各列所需基维度，分块执行 $U Y$ 和稀疏乘法。每列还需独立检查 $\|b-(K-\sigma M)x\|_2/\|b\|_2$。超过容差时回到逐列真残差检查，基耗尽时保留未收敛标志。先检查 converged 再使用 x。该方法要求单参数矩阵族、相同载荷和固定锚点。非比例阻尼一般不能吸收到一个复移位中。

~~~python
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from nhp.fem import ShiftedKrylov

k = sparse.diags([3., 4., 5.], format="csc")
m = sparse.eye(3, format="csc")
b = np.array([1., 2., 3.])
shifts = [0.1-0.02j, 0.2-0.02j, 0.1-0.02j]
lu = splu((k - shifts[0] * m).tocsc())
basis = ShiftedKrylov(k, m, b, shifts[0], lu.solve)
for s, r in zip(shifts, basis.solve_many(shifts, block=2, rtol=1e-10), strict=True):
    assert r.converged
    assert np.linalg.norm((k-s*m) @ r.x - b) <= 1e-10*np.linalg.norm(b)
~~~

两个复基上限为 $16n(2m+1)$ 字节，$m$ 为最大基维数。块宽为 $B$ 时大数组额外占用约 $3\times16nB$ 字节，另计分解因子和保留的输出。块内后续频点可能在首列交付前扩基。内存紧张时减小块宽或逐个消费生成器。

### 轻阻尼共振附近如何核验原方程

接近固有频率时，弹性力和惯性力都可能远大于外力。分开舍入 $Kx$ 与 $\sigma Mx$ 后再相减，残差可能恰好为零，也可能把正确的刚体平移判为失衡。预先组装 $K-\sigma M$ 同样会丢失乘积的低位。以一个单位质量振子为例，$K=3$、$b=1$、$\sigma=3-2^{-40}$ 时，双精度输入对应的精确位移是 $2^{40}$。这里可直接以 $|1-(3-\sigma)x|$ 独立检查。

~~~python
from scipy import sparse
from nhp.fem import ShiftedKrylov

s = 3.0 - 2.0**-40
for steps in (0, 1, 2):
    basis = ShiftedKrylov(sparse.eye(1) * 3, sparse.eye(1), [1.0], 0,
                          lambda v: v / 3, refine_steps=steps)
    result = basis.solve(s, rtol=1e-8)
    actual = abs(1 - (3 - s) * result.x[0])
    assert abs(actual - result.residual) <= 1e-15
    assert result.converged == (actual <= 1e-8)
    print(result.dimension, result.refinements, actual, result.converged)
~~~

| 复核与修正 | 对当次返回位移独立回代 | 是否接受 |
|---|---:|---|
| 先前只用普通稀疏乘法 | $1.22\times10^{-4}$ | 误报为零 |
| 补偿复核，禁止修正 | $1.22\times10^{-4}$ | 否 |
| 最多一次修正 | $1.49\times10^{-8}$ | 否 |
| 最多两次修正，当前默认 | $1.82\times10^{-12}$ | 是 |

**先判断舍入会不会改变结论。** 对整列先用稀疏矩阵的最大元素、最大行列宽度和解的范数估算。若相对残差与容差的距离落在估计误差内，再计算逐行量级。令 $w_{K,i}$ 与 $w_{M,i}$ 是两矩阵第 $i$ 行的存储项数，$\epsilon$ 为双精度机器精度。第二次估算采用

$$
e_i=8\epsilon\left[(w_{K,i}+4)(|K|\,|x|)_i+
|\sigma|(w_{M,i}+4)(|M|\,|x|)_i\right].
$$

按 $\|e\|_2/\|b\|_2+8\epsilon$ 筛选。绝对值按存储项取，避免重复下标先相消。第二级按需缓存两个绝对值矩阵和行权重。单个很硬的支座若几乎不动，其影响也很小。4,096 自由度合成三对角弹簧链，首节点刚度另加 $10^8$、首项零载荷时，八个移位的补偿复核从八次降到零次。配对的位移逐项相同，逐行有理数验收均通过。两节点强耦合弹簧的共同平移仍需补偿。

**有疑问时再计算乘积和。** [原方程复核](../nhp/fem/residual.py)将实虚部展开为双精度乘积与低位余项，在同一行内累加 $b-Kx+M(\sigma x)$。对至少 512 行的候选，可按块提取落在同一二进制网格上的高位，用整数有效位能容纳的宽度保证高位求和精确。再累加尾项并估算其舍入误差。若该误差可能改变验收，或达到残差的千分之一，则回退到逐行 `math.fsum`。分块按每个矩阵最多 65,536 个非零元规划，单行过宽会超出此数。各项应在正常指数范围内。上述筛选不能恢复装配时丢失的项，亦不能保证病态矩阵的位移误差与残差一样小。

**用原有基修正。** 可继续扩基时优先扩基。基耗尽且补偿复核仍超差时，用残差 $r$ 的投影 $V_{j+1}^*r$ 替换小最小二乘问题的右端，以 $x+U_j\delta y$ 为候选。若 Arnoldi 已精确终止，只用实际保存的向量。修正前后均逐行复核，只有残差严格下降才保留。`refinements` 记录实际保留次数。无需重新分解或回代锚点，但每次要重建全场和检查原方程。精确奇异、错误的锚点逆和无法表示的解仍可能不收敛。可运行 `python -m unittest tests.test_shifted tests.test_gyro_response tests.test_residual`。

### 真实结构扫频的核验代价

[陀螺仪算例](../research/sparse_solvers/gyro.py)采用 Oberwolfach/gyro 的 17,361 个自由度和 12 个检测通道。刚度比例阻尼 $\beta=10^{-6}$ s，激励为 $0.055$ 微牛，按 $e^{i\omega t}$ 约定取 $a=1+i\omega\beta$。下例需要已校验的 gyro.mat 和 PARDISO。用独立的复 SuperLU 逐频直接解验证全场和测点。

~~~python
import numpy as np
from scipy.sparse.linalg import splu
from nhp.fem import ShiftedKrylov, pardiso_sequence
from research.sparse_solvers.gyro import HZ, FORCE_N, BETA_S
from research.sparse_solvers.industrial_data import suite

p = suite("gyro")
K, aux = p["A"].tocsr(), p["aux"]
K.sort_indices()
M, C = aux["M"].tocsr(), aux["C"]
b = FORCE_N * aux["B"].toarray().ravel()
w = 2 * np.pi * np.array(HZ)
a = 1 + 1j * w * BETA_S
s = w**2 / a
with pardiso_sequence(K - s[0]*M, threads=1) as solve:
    basis = ShiftedKrylov(K, M, b, s[0], solve, max_basis=24)
    fields = [basis.solve(t, rtol=1e-8) for t in s]
for omega, factor, field in zip(w, a, fields, strict=True):
    Z = factor*K - omega**2*M
    x = field.x / factor
    ref = splu(Z.tocsc(), permc_spec="MMD_AT_PLUS_A").solve(b)
    assert field.converged and np.linalg.norm(Z@x-b) <= 1e-8*np.linalg.norm(b)
    assert np.linalg.norm(x-ref) < 1e-7*np.linalg.norm(ref)
    assert np.linalg.norm(C@(x-ref)) < 1e-7*np.linalg.norm(C@ref)
~~~

Windows 单线程，SciPy 1.17.1，逐点求解 1800、2300、2384、2398.8、2600 Hz。按正反顺序交替，预热一轮，正式四轮。每轮重建锚点分解和基并释放，独立验证在计时外。下表均启用补偿验收和最多两次校正。

| 实现 | 补偿调用次数 | 补偿中位耗时 | 五频总中位耗时及范围 |
|---|---:|---:|---:|
| 全局估计、逐行复核 | 10 | 6.691 s | 7.244 s（7.159–7.321） |
| 加逐行力估计 | 7 | 4.619 s | 5.174 s（5.122–5.306） |
| 再加高低位分块求和 | 7 | 0.552 s | 1.140 s（1.073–1.164） |

三组同频位移摘要一致，基最终为九维，没有触发修正。直接复动刚度相对残差最大约 $2.82\times10^{-9}$，全场相对差最大 $1.65\times10^{-8}$，通道向量相对差最大 $1.97\times10^{-8}$。这里比较同一精度策略的实现代价。要选择直接法、静刚度预条件 GMRES 或移位法，仍需在目标机器上对相同频带作端到端对照。

**合并同一批稀疏乘积的重复计算。** 同一非零元需要乘以实部、虚部和各自的低位。在一批 CSR 行内把相同因子只拆一次，实质量矩阵的每个元素由八次拆分减为一次。换批即释放，不跨求解缓存。设网格偏置为 $1.5\times 2^e$，间距为 $2^{e-52}$。若一组项的最大绝对值严格小于 $2^{e-53}$，它们的高位恒为零，仍按原顺序把这些值全部加入尾和。恰好半格时沿用原流程。临界残差仍回退逐行复核。

用上面代码复算，固定单线程 PARDISO，首频复锚，基上限 24，预热一轮，正式六轮交替。每次重建因子，分别记录七次补偿复核的时间之和与含分解、回代和释放的全程时间。表中列出同机中位数，括号内是全程最小值和最大值，单位为毫秒。两版为 `354d87c` 和 `c2f63a9`，均在主机上求解。

| 主机 CPU | 原复核 | 新复核 | 原五频全程 | 新五频全程 |
|---|---:|---:|---:|---:|
| Windows 笔记本 | 579.62 | 473.76 | 1204.08（1172.52–1317.05） | 1101.92（1057.12–1174.10） |
| EPYC 7642 | 526.36 | 406.81 | 1111.97（1102.28–1116.14） | 990.16（982.77–996.25） |
| Ryzen 9 5900X | 332.83 | 254.89 | 621.15（610.00–637.56） | 537.66（531.52–554.22） |

每台主机两版的五个位移向量与七次复核的残差向量逐次字节一致。三机直接回代相对残差均低于 $2.82\times10^{-9}$，测点向量相对差均低于 $1.97\times10^{-8}$。只比较该频带和分解策略。若几乎不触发补偿，或大多数时间花在逐行求和上，预期收益有限。可用 [test_shifted.py](../tests/test_shifted.py) 复核半格两侧、空行、含虚部的三因子乘积与阈值回退。

### 实刚度分解也能扫复频率

若 $K,M,b,\sigma_0$ 都为实数且参考逆保持实数，递推只需要实数基。目标 $\sigma$ 的虚部仍然进入小型最小二乘问题。用两次实数乘法分别恢复位移的实部和虚部，可以避免把整个基临时转为复数。`real_basis=True` 不会删去复载荷的相位。传入复数类型矩阵、非实载荷或非实锚点会报错，逆算子也必须返回实数数组。默认复数路径不变。

沿用上面陀螺仪的数据，以零为锚点。静刚度为实对称正定时，可以用单线程 PARDISO 或 cuDSS。cuDSS 在显卡上分解、回代静刚度，Arnoldi 正交化、复数小问题和全场核验仍在主机。保持同一锚点分解至整个扫描结束。

~~~python
from nhp.fem import cudss_sequence

for factorize in (lambda: pardiso_sequence(K, threads=1), lambda: cudss_sequence(K)):
    with factorize() as solve:
        space = ShiftedKrylov(K, M, b, 0, solve, max_basis=32, real_basis=True)
        answers = list(space.solve_many(s, block=5, rtol=3e-9))
    for omega, factor, answer in zip(w, a, answers, strict=True):
        Z = factor*K - omega**2*M
        x = answer.x / factor
        ref = splu(Z.tocsc(), permc_spec="MMD_AT_PLUS_A").solve(b)
        assert answer.converged and np.linalg.norm(Z@x-b) < 3e-9*np.linalg.norm(b)
        assert np.linalg.norm(C@(x-ref)) < 1e-7*np.linalg.norm(C@ref)
~~~

**先检查测点。** Windows 上，静刚度锚点以 $10^{-8}$ 为相对残差容差时，1800 Hz 只用了八维基。两种实分解的原方程残差都小于 $4\times10^{-9}$，但十二通道向量相对差约为 $1.11\times10^{-7}$ 和 $1.16\times10^{-7}$，均未达到独立设定的 $10^{-7}$ 目标。原来用复数存基并通过实部适配同样出现偏差。把容差收紧到 $3\times10^{-9}$ 后，本次五频点实数基结果的通道相对差都小于 $3.9\times10^{-8}$。这只给出当前输入的经验设置。换载荷、频带或观测位置时须重新核验。

**再比较基存储。** 对角为 3、上下对角为 −1 的 50,000 阶三对角阵，$M=I$，用 NumPy 的 `default_rng(108)` 生成标准正态向量 $u$，取 $b=Ku$。零锚点固定实 SuperLU，八个移位的实部在 0.05 到 0.75 间均匀分布，虚部均为 −0.03。两种存储使用相同实回代，复数基对照由实部适配回代。基上限 24，块宽 8，容差 $10^{-8}$。两组均实际扩展到 15 维，最大相对残差 $9.06\times10^{-9}$ 以内，位移相对差低于 $1.6\times10^{-15}$。两组大基数组的精确容量从 39.2 MB 降为 19.6 MB。分解、工作区和输出另计，整个求解进程的内存不会同比减半。

### 剩余力够小，检测信号也准确吗

[频响基准](../research/sparse_solvers/gyro.py)在计时外用复 SuperLU 逐频分解得到 $x_*$。另算全场相对差 $e_x=\|x-x_*\|_2/\|x_*\|_2$ 和测点向量相对差 $e_y=\|Cx-Cx_*\|_2/\|Cx_*\|_2$。只有参考场和检测向量的范数都非零才使用相对差。它们不约束单独一个近零通道的相位。求解器返回正常、原方程残差达标并且两个相对差均满足 response_rtol 时，频点才通过。

**独立反例。** 令 $\omega=2\pi\cdot1800$，取 $K=I_2$，$M=\operatorname{diag}(1/8,1)/\omega^2$，$B=(1,10^{-9})^T$，$C=(0,1)$。第二个振子的弹性与惯性恰好相抵，检测信号为 $10^{-9}F/(i\omega\beta)$。即使总剩余力很小，忽略微小的第二个力也会丢掉几乎整个信号。

| 静刚度预条件 GMRES | 迭代 | 力残差 | 全场相对差 | 测点相对差 | 原判定 / 联合判定 |
|---|---:|---:|---:|---:|---|
| 力容差 $10^{-8}$ | 1 | $1.00\times10^{-9}$ | $7.74\times10^{-8}$ | 0.999916 | 通过 / 拒绝 |
| 力容差 $10^{-12}$ | 2 | $1.20\times10^{-16}$ | $2.51\times10^{-23}$ | $3.24\times10^{-16}$ | 通过 / 通过 |

两行都要求 $e_x,e_y\le10^{-7}$，求解器状态均为零。运行 `python -m unittest tests.test_gyro_response` 可复算独立反例、终止状态、重复频率和基耗尽。真实模型保留相同的频率顺序与输出阈值。以下命令需要已校验的输入、PARDISO 和 cuDSS。

~~~bash
python -m research.sparse_solvers.gyro --methods Static-SuperLU Static-PARDISO-1 Static-PARDISO-8 Static-cuDSS --maxiter 32 --rtol 1e-8 --response-rtol 1e-7 --repeat 1
python -m research.sparse_solvers.gyro --methods Static-SuperLU Static-PARDISO-1 Static-PARDISO-8 Static-cuDSS --maxiter 32 --rtol 3e-9 --response-rtol 1e-7 --repeat 1
~~~

本机 `be4dfc7` 对每个后端预热一轮，正式一轮。四种实锚点方法逐点复用同一个实基，每轮共十次回代。力容差 $10^{-8}$ 时，正式 20 点中有 4 点因 1800 Hz 的测点相对差超过 $10^{-7}$ 被拒绝，力残差却均低于 $4\times10^{-9}$。改用 $3\times10^{-9}$ 后正式 20 点均通过。第 0 轮单列时同样为 16 和 20 点通过。该观测用于验证筛查，不适合排速度名次。实际选容差时要重新核验关心的输出。

**分解和回代次数不能代替计时。** 在提交 `7624fb3` 上比较同一五频序列，静刚度各分解一次。单线程 PARDISO 或 cuDSS 用作静刚度逆，GMRES 每次预条件用实虚两列，Static 用单列实基。两种方法的迭代都在 CPU。外部参考和测点复核不计入，内部原方程验收计入。每轮轮换方法顺序，预热一轮后取四轮全程中位数，单位毫秒。可把上面第二条命令的 methods 改为 `PARDISO-1 Static-PARDISO-1 cuDSS Static-cuDSS`，将 repeat 设为 4。

| 主机 | GMRES 配 PARDISO | 实基配 PARDISO | GMRES 配 cuDSS | 实基配 cuDSS |
|---|---:|---:|---:|---:|
| Windows 笔记本 | 1874.73 | 845.67 | 436.16 | 712.09 |
| A40 服务器 | 1904.95 | 715.77 | 361.45 | 587.45 |
| RTX 3090 服务器 | 454.27 | 431.96 | 230.62 | 388.11 |

正式轮共 240 个候选频点，全部通过联合验收。实基每轮只用十次回代，计时在三个 CPU 后端组合上均较短。cuDSS 的单次回代开销较低，这个频带反而是 GMRES 用时更短。这里比较整机求解路径，硬件、系统软件和主机内存带宽都可能影响结果。

### 块内后续频点能补足前面的基吗

同一载荷下，较早的移位可能在第 $j$ 列满足力残差，后续移位却需要 $m>j$ 列。默认保留前面的 $j$ 维投影。可选 `solve_many(..., enrich=True)` 在重建全场前，用已经生成的 $m$ 维小矩阵重新拟合这些早期列。每列多做一次小型最小二乘，保存原来的短系数，不为这次拟合增加锚点回代。若新解未通过原方程验收，还会重建原来短基对应的解并独立检查。若也失败，仍按常规规则尝试扩基。每个结果的 dimension 记录实际所用基维数。此选项不改变单点 solve 或前面的逐点计时。

~~~python
import numpy as np
from scipy import sparse
from nhp.fem import ShiftedKrylov

K2 = sparse.eye(2)
M2 = sparse.diags([0.125, 1.0])
b2 = np.array([1.0, 1e-9])
near = 1 / (1 + 0.0113j)
for enrich in (False, True):
    space = ShiftedKrylov(K2, M2, b2, 0, np.copy, real_basis=True)
    first, last = space.solve_many([near, 8 - 0.5j], block=2, enrich=enrich)
    assert first.converged and last.converged and space.dimension == 2
    error = abs(first.x[1] / (b2[1] / (1 - near)) - 1)
    assert (error < 1e-10) if enrich else (error > 0.99)
~~~

真实陀螺仪沿用上面的静刚度、单线程 PARDISO 和 cuDSS，力容差 $10^{-8}$，响应阈值 $10^{-7}$。以五个频率为一块，在每种顺序前重建基。下表是本机两种后端合计的首次通过数。

| 频率次序，Hz | 默认 | 块内重新投影 |
|---|---:|---:|
| 1800、2300、2384、2398.8、2600 | 8/10 | 10/10 |
| 2600、2398.8、2384、2300、1800 | 10/10 | 10/10 |
| 1800、2600、2300、2398.8、2384 | 8/10 | 10/10 |

默认策略下，1800 Hz 排在首位时使用八维基，后续才扩到十维。启用后直接利用十维基，达到检测目标。两组在已有基上再跑一遍均为 30/30。块宽为一时没有此机会。近似逆也可能让更大的基反而超差，见[短基回退测试](../tests/test_shifted.py)。即使力残差通过，仍应独立核验目标量。

### 将补偿复核放到 CUDA

靠近共振时，$Kx$ 和 $\sigma Mx$ 可能各自远大于外载荷。普通双精度先算出两个矩阵乘积再相减，可能看不到真实的不平衡力。例如两节点之间的弹簧刚度为 $2^{40}$，每个节点到地面的刚度为 1，外力都为 1，位移都取 $1+2^{-20}$。静力残差应为 $-2^{-20}$，普通 CSR 乘法在这个例子中给出零。

对固定实矩阵，可用 `ShiftedKrylov(..., cuda_replay=True)` 在普通检查判定有相消风险时启动[双精度设备筛查](../nhp/fem/_cuda_replay.py)。不要求锚点逆也在 GPU。首次筛查缓存实数 CSR 和载荷，此后每次送入一列复位移，取回复残差和逐分量绝对值和。基、正交化和最终范数仍在主机。矩阵与载荷在一次扫描中必须保持不变，切换设备前先结束本次扫描。默认关闭，启用需要 CuPy、支持双精度的 CUDA 设备及可用的运行时编译器。

每个线程处理一行，分别累计实部与虚部。对乘积 $p=\mathrm{fl}(uv)$ 用融合乘加恢复尾数 $uv-p$。质量项先拆 $\sigma x$ 的实乘积，再把各部分乘以质量系数并再次拆分。用 TwoSum 恢复每次求和的尾数并累积到低位。保留重复坐标的每一项。若两个矩阵的最大行宽分别为 $d_K,d_M$，则每个实分量至多 $N=1+2d_K+8d_M$ 项。设 $S$ 为各分量所有展开项绝对值之和，$t=\mathrm{rtol}\|b\|_2$，$q=\|\hat r\|_2$。低位本身约为原绝对项和的 $O(N\epsilon)$，再累加它的舍入误差是二阶项。用以下保守余量筛查，$\epsilon=2^{-52}$。

$$
E=8\epsilon^2(N+1)^2\|S\|_2+16(n+1)\epsilon\max(q,t),
\qquad E<\min(|q-t|,10^{-3}q).
$$

只有满足不等式才采纳结果。边界、恰好为零、$N>2^{20}$ 或输入的非零实分量超出 $[2^{-250},2^{250}]$ 的绝对值范围时，回到主机完整求和。校正步骤和基耗尽后要比较校正前后的情形始终在主机完整求和。数值回退不掩盖编译或运行错误。`cuda_checks` 和 `cuda_fallbacks` 分别累计采纳与数值回退的次数。前者为零时不能据此声称 GPU 加速了该次求解。

沿用上文的五频数据、$K,M,b,s$，预热后对照两种筛查策略。以下代码核实两遍都用相同的基。逐频仍须验证原动刚度、全场与检测向量。

~~~python
from nhp.fem import cudss_sequence

for device in (False, True):
    with cudss_sequence(K, width=1) as inverse:
        space = ShiftedKrylov(K, M, b, 0, inverse, max_basis=32,
                              real_basis=True, cuda_replay=device)
        for repetition in range(2):
            points = list(space.solve_many(s, rtol=1e-8, block=5, enrich=True))
            assert all(point.converged for point in points)
            assert space.dimension == 10
            print(repetition, space.cuda_checks, space.cuda_fallbacks)
~~~

以下为 `0a4f944` 五频实测，单线程主机，cuDSS 静刚度分解，开启块内重新投影。每轮计入分解、首遍十次回代、第二遍零回代、传输、内部验收与释放，外部参考另计。预热一次，四轮轮换顺序。表中每个中位数合并升频、降频和交错三种频率次序，共十二个样本，单位毫秒。分段中位数不要求相加等于全程。

| 主机 | 首遍主机复核 | 首遍设备复核 | 复用主机复核 | 复用设备复核 | 两遍全程主机复核 | 两遍全程设备复核 |
|---|---:|---:|---:|---:|---:|---:|
| Windows RTX 5090 Laptop | 351.61 | 74.66 | 328.87 | 34.51 | 774.53 | 198.58 |
| Linux A40 | 321.44 | 51.70 | 303.98 | 28.71 | 720.92 | 176.25 |
| Linux RTX 3090 | 211.58 | 41.05 | 198.48 | 21.11 | 481.79 | 133.58 |

三机同时比较 PARDISO 单线程与 cuDSS、两种复核及两种投影。开启重新投影的 1,440 个正式点均通过。关闭重新投影时有 96 个正式点在首遍 1800 Hz 检测向量超差，切换复核设备未改变这些判定。PARDISO 同机正式配对的 720 个位移摘要都相同。cuDSS 独立分解时摘要都不同，全场和检测向量的最大配对相对差分别小于 $1.45\times10^{-8}$ 和 $1.47\times10^{-8}$。另在本机固定同一批十个回代结果，三种频率次序和两种投影共 30 对位移逐项相同。不要把独立分解的差异归因于残差筛查。这组结果只覆盖当前频带，未计首次编译，不代表完整非线性计算的提速。

运行 `python -m unittest tests.test_cuda_replay tests.test_gyro_response` 检查乘积尾数、有理数参考、临界回退、空行、重复坐标、探测弱信号及基耗尽。[扫频命令](../research/sparse_solvers/README.md) 可选择逐点或分块，并保留实际复核计数。

## 谐波回代的量纲

全阶复核要同时检测由端口反力和由恢复位移重新投影的反力。对 $Z_h=K-(h\omega)^2M+i h\omega C$，残差指标为

$$
\eta = \frac{\left(\sum_h\|Z_h u_h+V f_h-L b_h\|_2^2\right)^{1/2}}
{\left(\sum_h\|L b_h\|_2^2\right)^{1/2}} .
$$

[ContactHarmonics](../nhp/fem/contact_harmonics.py) 每阶采用有缩放的向量范数，跨阶用 hypot 累积。总载荷为零才使用绝对误差。例取 $Z_1=1$、接触力等于位移，精确解 $u=b/2$。把零端口位移送入 recover 得到候选 $u=b$，重新投影后的真相对误差为 1。原先在 $b=10^{-175}$ 时误报为零，现会拒绝。另有 $10^{160}$ 大载荷掩盖次载荷错误的[反例](../tests/test_contact_harmonics.py)。切线求解先对扁平实向量归一化，再把解还原到原量纲并核对独立残差。超出双精度可表示范围时应先调整单位。

## 一个扫频点要做几次投影

[单侧间隙](../nhp/forces/analytic/gap.py)的解析事件积分会搜索过零点并计算区间矩。残差、切线和已经接受的步可能重复访问同一状态。仅当原始 Gap 使用 event、局部傅里叶系数和刚度、间隙的值及形状逐项相同时，才复用局部投影。每次重新装配全局力，按需用保存的参数重建诊断时程。原地改参数、改变积分方式或使用自定义子类时必须重新检查，见[缓存回归](../tests/test_gap_event_reuse.py)。90 点示例的预热后对照中，投影次数从 746 次降至 284 次，时程重建从 746 次降至 90 次。此项对照保持原来所有初值和容差。

## 终点校正与解支归属

[FrequencySweep](../nhp/continuation/frequency.py) 的起点、探测点和终点默认继承 max_err，显式 newton_options 仍优先。启用 endpoints 后，若最后两点严格夹住目标，就在全部系数上做弦线插值。设 $p$ 为频率或[延拓参数](../nhp/continuation/parameter.py)，$X_c$ 为预测值。

$$
t = \frac{p_*-p_0}{p_1-p_0},\qquad X_c=X_0+t(X_1-X_0),\qquad 0<t<1 .
$$

[校正器](../nhp/continuation/branch.py)先用 $X_c$ 做定频 Newton 校正。两端状态不同时，若 $\|X-X_c\|_2>\|X_1-X_0\|_2$，则校正已超过这一整步在系数空间中的距离。即便力残差已满足要求，也会和 Newton 失败一样触发一次重试。从 $p$ 更接近目标的端点出发，等距时取先经过的点，仍以 $X_c$ 衡量校正距离。两次都失败时明确返回失败诊断。已保存曲线的横截交点由 Sweep.crossings 采用同一方法复算，恰好落在截面上的样本直接以该点为初值。

步骤诊断的 section 首次为 `endpoint-chord`，重试为 `endpoint-nearest`，attempts 分别为 1 和 2。iterations 仍记录最后一次校正。下面验证一个有三个刚性限位的系统。

~~~python
from dataclasses import replace
from demo import stiff_stops

problem = stiff_stops.build()
sweep = replace(stiff_stops.continuation(), stop=72.0)
w, q, info = list(sweep.steps(problem))[-1]
assert float(w) == 72.0 and info.scaled_residual <= sweep.max_err
assert problem.equilibrium(q, w, False)[0].abs().max().item() < 1.5e-8
~~~

本例三个限位的刚度为 $10^{12}$ N/m，保留五阶谐波。原来先用过冲点，校正 35 步未收敛，换用弦线初值另用 5 步。现在首次直接从弦线出发，5 步收敛，独立回代残差约 $1.03\times10^{-9}$ N。三个基频幅值约为 0.966670、0.692555 和 0.297006 mm。只验证了这一个截面。

### 力平衡成立时也会选错周期解

复算 $\ddot x+0.4\dot x+40x+k x^3=10\sin(\omega t)$，默认 $k=2$，32 个时域采样点。由[单谐波幅值方程](algorithms.md)重建全部正根的相位和幅值。下表均为一阶截断，幅值按基频正弦和余弦系数合成。旧法用过冲点校正终点，截面查询一直用弦线。

| 操作 | 原幅值 | 采用距离检查和重试 | 核对对象 |
|---|---:|---:|---|
| 降频 7.1 到 7.09，弧长 0.7 | 2.048576 | 1.136233 | 低支 |
| 升频 7.4 到 7.41，弧长 0.5 | 3.241699 | 2.982162 | 中支 |
| 固定 7.2，刚度 2.6 到 3.67，探点 2.77 | 1.349293 | 1.153056 | 低支 |
| 升频 7.2 到 7.44，弧长 1.5 | 3.271304 | 3.271304 | 高支 |
| 高支 7.2 到 7.5207，查询 7.44 | 3.053628 | 3.271304 | 高支 |

最后两行也是反例。只把初值换成弦线时，7.44 的终点可能改落到中支，残差仍约 $2.1\times10^{-14}$。该候选的校正量约为整弦长的 1.026 倍，重试得到的高支约为 0.216 倍。距离条件只用于识别可疑结果，不证明解支唯一。强弯曲、多重折返和不同量纲混合的自由度都可能影响它。若未能校正，应缩短弧长、加密局部采样并独立核验。不要把中支的谐波平衡解直接解释为从静止可达的稳定响应。

~~~python
import numpy as np
from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Cubic

p = HarmonicBalance(
    Model(K=40, C=0.4, M=1), HarmonicLoad((0,), sine=10),
    Cubic((0,), k=2), HBConfig(7, 32, "analytic"),
)
for ds in (0.7, 0.02):
    curve = FrequencySweep(7.1, 7.09, arc_len=ds, endpoints=True).solve(p)
    assert curve.failure is None and curve.values[-1] == 7.09
    assert abs(curve.harmonic_amplitude()[-1] - 1.136873232016) < 1e-8
~~~

**离散与物理核验。** 单独用 DOP853 时域积分，从静止按 7.4、7.3、7.2、7.15、7.1、7.095、7.09 rad/s 依次降频。每个频率至少积分 120 周期，连续三周期首尾状态无穷范数差小于 $2\times10^{-11}$ 才取后续两周期。末周期用 1024 个等相位点投影。最大相位步长 $2\pi/40$，相对和绝对容差分别为 $2\times10^{-12}$ 和 $10^{-13}$。去掉 7.3、7.15、7.095 三点，将时间步长上限加倍、投影点数减半并分别放宽容差到 $10^{-10}$ 和 $10^{-11}$，终点基频幅值变化约 $9.3\times10^{-12}$。此路径只核验降频可达的低支。

| 终点 7.09 rad/s | H=1 | H=3 | H=5 | H=7 | 时域参考 |
|---|---:|---:|---:|---:|---:|
| 基频幅值 | 1.1362328635 | 1.1368732239 | 1.1368732320 | 1.1368732320 | 1.1368732320 |

H=7 原结果为 2.038483，较参考高约 79%。新结果在 H=5 后已接近时域复核的分辨率。完整相位、刚度扫描、截面与拒绝路径见[回归测试](../tests/test_sweep.py)。

## 对照命令与计时范围

~~~bash
python -m unittest tests.test_contact_harmonics tests.test_layers tests.test_shifted tests.test_reuse_benchmark
python -m unittest tests.test_gap_event_reuse tests.test_sweep tests.test_workflow
python -m research.sparse_solvers.reuse_benchmark --repeat 4
~~~

基准采用单线程 BLAS 与双精度，预热一次后正反次序交替四轮，比较两组中位耗时之比，也报告逐对速度比的中位数、最小值和最大值。分层参考包含同样的输入检查和 CSR 准备。每对计时均完成后才做外部回代。24 层、每层 $96^2$ 个未知量的合成问题计入截面分解和求解，另验逐层平衡。$144^2$ 自由度、96 个复移位的问题以 8 列为块，每轮重建基，公共锚点分解单列。只在所有列通过真残差和解差检查后给出速度比。首轮合成测试在无耦合和完全等载两组均明显受益，一般耦合异载没有稳定提速。复移位的收益受块宽和带宽影响。这些对照不包含网格装配、真实工业结构和非线性全程。
