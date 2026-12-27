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

## 谐波回代的量纲

全阶复核要同时检测由端口反力和由恢复位移重新投影的反力。对 $Z_h=K-(h\omega)^2M+i h\omega C$，残差指标为

$$
\eta = \frac{\left(\sum_h\|Z_h u_h+V f_h-L b_h\|_2^2\right)^{1/2}}
{\left(\sum_h\|L b_h\|_2^2\right)^{1/2}} .
$$

[ContactHarmonics](../nhp/fem/contact_harmonics.py) 每阶采用有缩放的向量范数，跨阶用 hypot 累积。总载荷为零才使用绝对误差。例取 $Z_1=1$、接触力等于位移，精确解 $u=b/2$。把零端口位移送入 recover 得到候选 $u=b$，重新投影后的真相对误差为 1。原先在 $b=10^{-175}$ 时误报为零，现会拒绝。另有 $10^{160}$ 大载荷掩盖次载荷错误的[反例](../tests/test_contact_harmonics.py)。切线求解先对扁平实向量归一化，再把解还原到原量纲并核对独立残差。超出双精度可表示范围时应先调整单位。

## 一个扫频点要做几次投影

[单侧间隙](../nhp/forces/analytic/gap.py)的解析事件积分会搜索过零点并计算区间矩。残差、切线和已经接受的步可能重复访问同一状态。仅当原始 Gap 使用 event、局部傅里叶系数和刚度、间隙的值及形状逐项相同时，才复用局部投影。每次重新装配全局力，按需用保存的参数重建诊断时程。原地改参数、改变积分方式或使用自定义子类时必须重新检查，见[缓存回归](../tests/test_gap_event_reuse.py)。90 点示例的预热后对照中，投影次数从 746 次降至 284 次，时程重建从 746 次降至 90 次。此项对照保持原来所有初值和容差。

[FrequencySweep](../nhp/continuation/frequency.py) 的起点、探测点和终点默认继承 max_err，显式 newton_options 仍优先。弧长步跨过目标后，先沿用过冲点校正。若 Newton 报求解失败，且最后两点严格夹住目标，则按下式对全部系数插值并以原容差重试一次。

$$
X_*^{(0)} = X_0 + (X_1-X_0)\frac{p_*-p_0}{p_1-p_0}.
$$

$p$ 可为频率或[延拓参数](../nhp/continuation/parameter.py)。此时 steps 返回的诊断标为 endpoint-chord，attempts 为 2，iterations 记录最后一次校正。两次都失败时保留失败信息，不把过冲点登记成目标解。固定谐波阶数下的终点残差不能证明收敛到唯一物理解。多解区仍需复算两侧起步、缩短弧长和增加谐波阶数。

~~~python
from dataclasses import replace
from demo import stiff_stops

problem = stiff_stops.build()
sweep = replace(stiff_stops.continuation(), stop=72.0)
w, q, info = list(sweep.steps(problem))[-1]
assert float(w) == 72.0 and info.scaled_residual <= sweep.max_err
assert problem.equilibrium(q, w, False)[0].abs().max().item() < 1.5e-8
~~~

本例三个限位的刚度为 $10^{12}$ N/m，保留五阶谐波。过冲点校正 35 步未收敛，弦线初值另用 5 步，独立回代残差约 $1.07\times10^{-9}$ N。三个基频幅值约为 0.966670、0.692555 和 0.297006 mm。只验证了这一个截面。

## 对照命令与计时范围

~~~bash
python -m unittest tests.test_contact_harmonics tests.test_layers tests.test_shifted tests.test_reuse_benchmark
python -m unittest tests.test_gap_event_reuse tests.test_sweep tests.test_workflow
python -m research.sparse_solvers.reuse_benchmark --repeat 4
~~~

基准采用单线程 BLAS 与双精度，预热一次后正反次序交替四轮，比较两组中位耗时之比，也报告逐对速度比的中位数、最小值和最大值。分层参考包含同样的输入检查和 CSR 准备。每对计时均完成后才做外部回代。24 层、每层 $96^2$ 个未知量的合成问题计入截面分解和求解，另验逐层平衡。$144^2$ 自由度、96 个复移位的问题以 8 列为块，每轮重建基，公共锚点分解单列。只在所有列通过真残差和解差检查后给出速度比。首轮合成测试在无耦合和完全等载两组均明显受益，一般耦合异载没有稳定提速。复移位的收益受块宽和带宽影响。这些对照不包含网格装配、真实工业结构和非线性全程。
