# 有限元矩阵如何接入谐波平衡

[主页](../README.md) · [设计](architecture.md) · [输入文件](../nhp/models/fem/) · [回归测试](../tests/test_fem.py)

Warp 可选求解路径 · [常驻块稀疏静力](warp_static.md) · [无矩阵 T4](warp_t4.md) · [单切向摩擦](warp_contact.md) · [双切向叶冠与伴随](warp_distributed.md)

[大型系统的三组验证](../research/benchmarks/gpu_validation/README.md)涵盖 `PCG(..., preconditioner="elastic", candidates=B)`、`SchurPCG` 与 `ContactHarmonics`。前两项限实正定问题，第三项对每个谐波的复动刚度做稀疏分解。

完整实正定矩阵在相同稀疏模式下改变系数时，`nhp.fem.cudss_sequence` 可复用符号分析。`solve_layers(..., cuda=True)` 也可用于变对角的分层系统。参见[输入条件、分解失效与复算](reuse_and_checks.md)。

分层模型还可用 `solve_layers(..., superlu_order="COLAMD")` 比较 SuperLU 排序。默认排序为 `MMD_AT_PLUS_A`，显式指定排序不能和 `cuda=True` 或 `pardiso_threads` 同用。见[层间耦合、镜像热源、精度和排序对照](reuse_and_checks.md)。

## 节点 AMG 的最细层

对消除刚体零模态后的实正定刚度阵，按完整 xyz 节点提供三列平移或六列刚体候选。三种选项复用相同的聚合规则。每个求解器对象可以服务多个载荷。

~~~python
from nhp.fem import PCG, rigid_body_modes

B = rigid_body_modes(free_nodes)
for method in ("elastic", "elastic-additive", "elastic-block"):
    solver = PCG(K, preconditioner=method, candidates=B)
    result = solver.solve(b, rtol=1e-9)
    print(method, result.converged, result.steps, result.residual, result.scaled_residual)
~~~

记 $P$ 为首层延拓，$M_c$ 为原对称粗层 V 循环，$W=\frac43\operatorname{diag}(|A|\mathbf 1)^{-1}$。原 `elastic` 的平滑和校正相乘，`elastic-additive` 只在最细层将对角逆与粗层校正相加。

$$
M_{\mathrm{V}}=2W-WAW+(I-WA)P M_c P^T(I-AW),
\qquad
M_{\mathrm{add}}=\operatorname{diag}(A)^{-1}+\tfrac12 P M_c P^T .
$$

对任意非零向量，正对角逆提供严格正的二次型。粗层校正的二次型非负，因此相加后仍可用于 PCG。固定的半权重用于限制两项在粗空间的叠加，不保证最优。加法每次预条件省去两次最细层矩阵乘法，外层 PCG 仍需乘刚度矩阵，迭代步数可能增加。只有一层时三种选项都直接解小矩阵。

### 节点三个方向耦合很强时

`elastic-block` 保留 $M_{\mathrm{V}}$，只将首层的 $W$ 换成[带阻尼的节点块逆](../nhp/fem/_nodal.py)。例如斜向支承同时约束三个分量，单独缩放各个分量会丢失节点内的软方向。对 $D_i=A_{ii}=L_i L_i^T$ 做三阶 Cholesky 分解，定义

$$
H_{ij}=L_i^{-1}A_{ij}L_j^{-T},\quad
\beta_i=1+\sum_{j\ne i}\|H_{ij}\|_F,\quad
W_i=\frac{4}{3\beta_i}D_i^{-1}.
$$

对角块 $H_{ii}=I$ 的谱范数为 1，其余块的谱范数用 Frobenius 范数从上方估计。用块对角矩阵 $L^T$ 做相似变换，$WA$ 变为按块行乘 $4/(3\beta_i)$ 的 $H$。在 $\max_i \|x_i\|_2$ 范数下算子范数至多为 $4/3$，所以 $2W-WAW$ 正定。独立使用的 `nodal3` 没有这个阻尼，也没有粗层。

正交改变节点分量基时，归一化块左右只差正交变换，$\beta_i$ 保持不变。这个性质只针对平滑器。完整迭代还受粗空间、舍入和逐分量缩放残差影响。分批计算权重需要额外建立时间，按[相同载荷的对照方案](../research/sparse_solvers/README.md)比较整次耗时、两种真实残差和测点误差。

## 从节点连接图生成 Schur 界面

对没有现成分区的连通结构，可从稀疏节点图构造 Schur 界面。图中必须包含所有非零耦合，任意两个节点之间只要有一个分量耦合就要连边。以下例子假设每个节点保留连续的三个位移分量。

~~~python
import numpy as np
from scipy.sparse import csr_matrix
from nhp.fem import SchurPCG, layer_partition

blocks = K.tobsr(blocksize=(3, 3))
n = K.shape[0] // 3
graph = csr_matrix((np.ones(len(blocks.indices), bool), blocks.indices, blocks.indptr), shape=(n, n))
tags = layer_partition(graph, parts=4, seed=0)
solver = SchurPCG(K, np.repeat(tags, 3), preconditioner="principal")
result = solver.solve(B, rtol=1e-8)
if not result.converged:
    raise ArithmeticError((result.residual, result.scaled_residual))
~~~

`layer_partition` 按无向图距离选整层为界面，返回原顶点顺序的标签，界面为 −1。默认从首轮最远点重新分层，`peripheral=False` 可直接使用指定起点。不连通或层数不足时会报错。若约束已消去部分分量，应按真实自由度映射标签。参见[气藏主子块的分区对照](../research/sparse_solvers/README.md)。

### 重复求解时，哪些界面值得缓存？

把子域 $i$ 实际接触的界面自由度抽取为 $v_i=R_i v$，内部刚度记为 $A_{ii}$，内部到该界面的耦合块记为 $B_i$。一次界面乘法可以写成

$$
Sv=A_{\Gamma\Gamma}v-\sum_i R_i^T C_i v_i,
\qquad C_i=B_i^T A_{ii}^{-1}B_i .
$$

默认每次利用稀疏分解回代。对同一矩阵的多次载荷，可在创建求解器时给出常驻凝聚块的字节预算，提前算好部分 $C_i$。界面较窄且需要多次回代时才可能有收益。内部恢复和载荷凝聚仍需保留所有局部因子。

~~~python
solver = SchurPCG(K, np.repeat(tags, 3), preconditioner="principal", cache_bytes=8 * 2**20)
print(solver.cached_bytes)
result = solver.solve(loads, rtol=1e-9)
print(result.converged, result.residual, result.scaled_residual)
~~~

每个 $m_i$ 阶局部界面需要 $8m_i^2$ 字节。按 $m_i$ 从小到大选择完整块，相同时优先选因子存储计数较大的子域。未选中的子域保留回代路径。每批最多计算 24 列，检查对称性并对称化，允许局部修正秩亏。预算不含局部因子、界面基和临时工作区。改变刚度、约束或分区后必须重建求解器。

### 已经解过一个载荷时

如果第一列对后续载荷有代表性，可用它的步数估计还需多少次界面矩阵向量乘法。先用无缓存版本求解第一列，保留结果，再在两次求解之间调用 `with_cache`。新的对象与原对象共享局部因子和已经构造好的粗空间，原对象仍可用于无缓存对照。以下示例假定每列载荷非零。

~~~python
base = SchurPCG(K, labels, preconditioner="principal")
pilot = base.solve(loads[:, 0])
if not pilot.converged:
    raise ArithmeticError("Check the first load")
x = np.empty_like(loads, dtype=float)
x[:, 0] = pilot.x
if loads.shape[1] > 1:
    actions = int(pilot.steps[0]) * (loads.shape[1] - 1)
    tuned = base.with_cache(8 * 2**20, actions=actions)
    tail = tuned.solve(loads[:, 1:])
    if not tail.converged:
        raise ArithmeticError("Check the remaining loads")
    x[:, 1:] = tail.x
~~~

设 $N$ 为预计剩余作用次数，$u_i$ 为一次局部稀疏回代作用的实测时间，$d_i$ 为缓存后稠密乘法的估计时间，$c_i$ 为从首批列估计的构造时间。只考虑能装入预算且 $N$ 大于构造批次数的子域。取

$$
g_i=0.8N(u_i-d_i)-c_i,\qquad b_i=8m_i^2 .
$$

用 $g_i/b_i$ 从高到低选择正收益块，装不下的块跳过。再与只选一个收益最高的块比较，保留预计收益更大的组合。0.8 是保守系数。稀疏和稠密乘法各计三次取中位数，稠密抽样最多使用约 8 MiB 的连续行。稠密矩阵超出处理器缓存、分批回代成本不均、首列载荷特殊或系统负载变化都会影响预测。这个选择依赖当前机器，不能保证每次相同。固定选择仍可用构造函数的 `cache_bytes`。

校准会消耗额外时间，未选中任何块时也可能产生开销。`tuned.calibration_seconds` 只包含探测与挑选，`with_cache` 的整次耗时还包括真正构造。用[相同载荷与同一字节上限](../research/sparse_solvers/README.md)比较逐次回代、预先缓存和首列校准的整批耗时，并分别检查每列的原方程残差。

### 一批载荷共用稀疏回代

若载荷矩阵已知，可以先不缓存凝聚块，试用 `solver.solve(loads, batch_size=8)`。默认 `batch_size=1` 仍逐列运行。分批时令 $P$ 为当前搜索方向组成的矩阵，将各子域原来多次单列求解合并为一次多列回代

$$
Y_i=A_{ii}^{-1}(B_i R_i P),\qquad SP=A_{\Gamma\Gamma}P-\sum_i R_i^TB_i^T Y_i .
$$

若已缓存 $C_i$，对应子域直接做 $C_i R_i P$。各列保留独立的 PCG 递推系数 $\alpha_j=r_j^Tz_j/(p_j^TSp_j)$、停止判据和步数上限，不需要求逆列间 Gram 矩阵。零列跳过，收敛列退出，重复载荷仍可求解。

一批界面位移 $U$ 求出后，每个子域一次多右端回代恢复 $X_i=A_{ii}^{-1}(F_i-B_iR_iU)$，再对整批计算 $F-AX$。即使有非零载荷不需要界面迭代，内点仍要恢复。相消风险、两种真实残差与累计步数均按列判断。只对有相消风险的列作补偿求和，只对复核未通过且仍有预算的列单独重启。分批需要额外的全场位移和残差工作区，选择列数时需同时考虑自由度和可用内存。

### 按凝聚后的界面载荷分组

全场载荷非零时，它在界面上仍可能完全平衡。若许多载荷只引起子域内部运动，常规分批可能每批仅有一两列需要界面迭代。对已知的一组载荷，可在凝聚并扣除粗空间初值后集中处理仍需迭代的列。

~~~python
out = solver.solve(loads, rtol=1e-8, batch_size=8, pack=True)
if not out.converged:
    raise ArithmeticError("Check the original equations")
~~~

令 $g_j$ 为凝聚右端，$u_{0j}$ 为粗空间初值，$D=\mathrm{diag}(A)$，$\tau$ 为相对容差。初筛条件为

$$
\|g_j-Su_{0j}\|_2 >
\tau\min\left(\|b_j\|_2,\frac{\|D^{-1/2}b_j\|_2}{\max_{i\in\Gamma}D_{ii}^{-1/2}}\right).
$$

先把满足条件的列按原顺序分批，再处理其余非零载荷。两组均恢复内点、独立复核并按需重启。输出仍与输入顺序一致。该选项额外保留约 $8|\Gamma|n_{\mathrm{rhs}}$ 字节的界面残差。若每列都要迭代，重排可能只有开销。全部载荷能放入一批时自动跳过重排。默认关闭。

多列回代和稠密乘法的单位列成本都随宽度变化。`base.with_cache(budget, actions=N, batch_size=q)` 可按预计宽度 $q$ 测量局部作用时间，$N$ 表示该宽度的**批作用次数**。例如两批各八列，每批均同时推进 30 步，取 $N=60$ 和 $q=8$。实际计算中收敛列会退出，尾批也可能较窄，固定宽度只是估计。须计入校准时间，与不缓存和固定预存比较。

## 高罚刚度与独立的相对位移 / Independent port coordinates

同一对接触点可能有很大的共同运动和很小的相对运动。即使 $x$ 的每个分量都已精确舍入，先相减再乘 $k_n$ 仍可能完全丢失反力。默认的 `ContactHarmonics.solve` 从全场位移重建 $d_x=V^Tx$，按 $F(d_x)$ 验算。它适用于后续只能保留全场位移的流程。若可以同时保存端口位移，显式传入有**位移单位**的相容公差 `port_atol`，求解混合方程

$$
Z_h x_h + V F_h(d)=L b_h,\qquad d_h=V^T x_h .
$$

~~~python
out = solver.solve(omega, b, law, cfg, port_atol=1e-12)
x, d, f = out.x, out.displacement, out.reaction  # 后处理保留三者
print(out.residual, out.port_error, out.mismatch)
print(out.field_residual, out.reaction_gap)       # 若仅保留 x，会损失多少？
~~~

独立端口沿用原有的响应列与迭代。恢复 $x$ 后重新投影 $F(d)$，同时要求以下三项通过。

- `residual` 为所有保留阶次的力平衡二范数除以外力二范数，阈值 `rtol`。外力全零时检查绝对值。
- `port_error` 是 $d+GF(d)-g$ 在实部和虚部中的最大绝对分量，阈值 `max_err`。
- `mismatch` 是 $\max_{h,j}|d_{hj}-(V^Tx_h)_j|$，阈值 `port_atol`。按问题的位移单位和需要分辨的尺度设置，过宽会掩盖几何失配。

另用 $F(d_x)$ 报告 `field_residual`，以及 `reaction_gap` $=\max_{h,j}|F_{hj}(d_x)-F_{hj}(d)|$。若前者超限，单独的 $x$ 不能作为原位移方程的合格解。很大的共同载荷也可能掩盖局部误差，须单独看反力差。默认模式下 `field_residual` 等于 `residual`，`reaction_gap` 与 `port_error` 留空。这些检查只验证给定截断阶的离散方程，短接触窗、滑移功和高次谐波仍需单独验证。

例如 $Z_1=I$，两点法向载荷为 2 和 1，预载足以保持贴合。法向相对位移 $d_1=1/(1+2k_n)$，动态反力为 $k_n d_1$。取 $k_n=2^{54}$，两点位移 $1.5\pm d_1/2$ 在双精度下均舍入为 1.5，反力增量仍接近 0.5。此处事件时刻没有变化，误差源是位移表示。

### 近共振时，动刚度的舍入会改变接触状态吗？

会。取单自由度、无阻尼、双侧间隙 $g=1.25$。令 $h=2^{-49}$，刚度 $K=10+h$、质量 $M=0.1$、角频率 $\nu=10$、余弦载荷 $h$ 和限位刚度 $64h$。这里按输入矩阵中实际存储的双精度数验算。$M$ 比十进制的 $1/10$ 略大。若先把 $100M$ 舍入为 10，再与 $K$ 相减，得到的动刚度为 $h$，无接触解为 1。用存储的系数直接算，$(K-100M)/h=11/16$，无接触振幅将达 $16/11$，已经越隙。

保留一阶谐波，在 32 个等距样本上做力投影。假设只有余弦的两个端点越隙，振幅 $A$ 应满足

$$
\frac{11}{16}A+8(A-1.25)=1,\qquad A=\frac{176}{139},\qquad
F_1/h=\frac{18}{139}.
$$

$A>1.25$ 且 $A\cos(\pi/16)<1.25$，故假设自洽。两次求解使用相同载荷和离散化，分别取各自的无接触线性响应作为位移初值。

| 方法 | 基波振幅 | 反力基波 / 外载 | 原矩阵相对残差 |
|---|---:|---:|---:|
| 先舍入惯性项 | 1 | 0 | 0.3125 |
| 恢复乘积低位 | 1.26618705 | 0.12949640 | 小于 $10^{-12}$ |

[接触谐波求解器](../nhp/fem/contact_harmonics.py)计算 $\nu^2$ 及其与质量项的乘积时保留舍入余项，等刚度与惯性相减后再扣除。恢复全场后，先估计普通稀疏乘法的误差量级。若可能影响判定，分别对实部和虚部复算 $Kx-\nu^2 Mx+i\nu Cx+VF-Lb$，同时独立重算载荷范数。复算直接使用五个原矩阵。端口容差和场残差的含义不变。每个新频率增加一次稀疏惯性余项修正，已有频率仍复用响应列。高相消风险下要额外遍历非零元。

运行 `python -m unittest tests.test_contact_harmonics`。测试还包括有阻尼复载荷、相消的载荷和反力映射，以及人为注入旧响应列后在 $10^{-8}$ 两侧的判定。若只改变谐波数或时间采样，仍要重验接触窗和反力。这里验证的是一阶、32 点模型。极端失谐量与输入舍入误差同阶，不能据此推断实际结构一定越隙。

### 短接触窗内的相消 / Cancellation on short contact intervals

即使事件相位已经找准，区间矩乘上很大的法向力系数仍可能相消。解析后端处理间隙与双向摩擦时，先计算 $N=P+k(d-g)$ 的常规区间投影。若 $H\Delta\theta\le 1$ 且区间平均力不超过试算力系数绝对值和的 $10^{-4}$，用同一对事件端点重算该段。这里的阈值是数值保护条件。

以区间中点 $m$ 为原点，令 $A_h=a_h\cos(hm)+b_h\sin(hm)$，$B_h=b_h\cos(hm)-a_h\sin(hm)$。把大项的相消集中到一个标量 $N(m)$，其余用小增量计算

$$
N(m+t)=N(m)+k\sum_{h=1}^H\left[-2 A_h\sin^2(ht/2)+B_h\sin(ht)\right].
$$

中点值用同一单位相量递推各阶，标量累加使用 36 位十进制运算。初始相位、输入和返回值仍为双精度。区间内用 16 点 Gauss–Legendre 投影，滑移段按自身区间投影 $\pm\mu N$。粘着段保留原历史偏置，解析切线沿用区间矩。自动微分仍走原有的复 Fourier 积分，可用于交叉核对。此处理不能恢复输入已经舍入掉的穿透量，也不能消除擦边处事件定位的病态性。

### LM 的小步退出与残差复核

若 LM 因步长过小退出，端口残差可能仍高于容差。`solve_receptance` 和 `ContactHarmonics.solve` 可传 `polish=True`，默认关闭。该选项独立于 `port_atol`。仅当方阵 LM 以小步退出、原残差超限且仍有调用预算时，再做至多四次局部校正。

求 $J\Delta=-r$ 后，浮点相加得到 $y=\mathrm{fl}(x+\Delta)$。舍入后的实际增量是 $y-x$。用它重算线性缺陷 $e=r+J(y-x)$。对第 $j$ 列 $J_j$，单独移动该系数的最小二乘步为 $-J_j^Te/(J_j^TJ_j)$。令 $s_j$ 是对应的可表示增量，优先选取使下式最小且为负的列

$$
\|e+s_jJ_j\|^2-\|e\|^2=2s_jJ_j^Te+s_j^2J_j^TJ_j.
$$

每次局部校正至多做 12 次线性列更新。总改变量超过 $10^{-6}\max(1,\|x\|_\infty)$ 时放弃该步。最后重新计算接触状态和原非线性残差，只保留无穷范数严格下降的试步，仍须通过原容差。这个过程没有改变力律。若初始化在另一条分支、事件已经退化或输入精度不足，仍可能失败。

## 在已有接触轨道上检查新增谐波 / Port predictions

已有低阶位移 $d_H$ 时，可先检验给定的目标阶 $K>H$。设 $V$ 映射端口力到全场，$L$ 映射外载荷，$Z_h=K_\mathrm{FE}-(h\omega)^2M+i h\omega C$。计算 $G_h=V^TZ_h^{-1}V$ 和 $g_h=V^TZ_h^{-1}L b_h$。把**位移**补零到目标阶，在该轨道上重新积分全部反力。直接把旧反力补零会丢掉希望检测的高次项。

$$
r=\bar d+GF(\bar d)-g,\qquad
d_f=\bar d-r,\qquad
(I+GJ)\Delta=-r,\qquad d_N=\bar d+\Delta .
$$

$d_f$ 固定接触力，$d_N$ 额外考虑一次切线反馈。$J$ 是反力对全部实余弦和正弦系数的导数，可选解析或自动微分。$G$ 逐阶相乘，$J$ 包含不同阶次之间的耦合。两次试探都重新计算接触力、事件和端口残差。

~~~python
import numpy as np
from nhp import HBConfig
from nhp.fem import ContactHarmonics

solver = ContactHarmonics(fe, ports, loads)
# b 存储 0 到 7 次的完整载荷，包括可能存在的高阶激励。
low = solver.solve(omega, b[:4], law, HBConfig(3, 128, "analytic"))
cfg = HBConfig(7, 128, "analytic")
probe = solver.predict(omega, b, law, cfg, low.displacement)
print(probe.retained_error, probe.initial_error, probe.frozen_error, probe.newton_error)
# 仍从相同的低阶解启动正式校正，避免将预测结果当成验收依据。
seed = np.pad(low.displacement, ((0, 4), (0, 0)))
out = solver.solve(omega, b, law, cfg, initial=seed)
~~~

已经有 $G,g$ 时，可直接用 `nhp.harmonic.predict_receptance(G, g, law, cfg, d)`。输入低阶位移形状为 $(H+1,p)$，输出 `reaction` 是原轨道投影到目标阶的反力。两组试探位移 `frozen` 和 `newton` 均为 $(K+1,p)$。若切线求解失败，保留冻结结果，`newton` 与 `newton_error` 为 `None`，原因见 `tangent_error`。

四个误差均取端口实系数残差的最大绝对分量，量纲为位移。`retained_error` 只看输入轨道在原有阶次的残差，`initial_error` 同时计入新增阶次。若前者较大，应先检查输入根、参数、激励和采样设置。其余两个误差检查对应试探轨道。局部预报不恢复全场，不能证明高阶收敛、分支唯一或稳定。新增频率仍需计算响应列，同频正式求解可以复用未被逐出的列。[定量对照方法](../research/sparse_solvers/README.md)还检查每周期耗散和完整谐波平衡。

若一次线性化后仍有明显失配，可在 `predict` 或 `predict_receptance` 中传 `refine=True`。在 $d_N$ 上已有复核残差 $R(d_N)$，因此可复用同一份端口 LU 因子，额外回代一次，并对得到的新轨道再做一次力投影。

$$
d_2=d_N-\bigl(I+GJ(\bar d)\bigr)^{-1}R(d_N).
$$

返回的 `refined`、`refined_error` 保留新位移和实际端口残差，默认均为 `None`。这里复用的是小型稠密端口切线的分解，线性体各频率的稀疏分解由响应列缓存单独管理。开闭或粘滑区间变化时旧切线可能失效，残差可能增大。选择初值前先检查两次试探的误差。

## 四面体与六面体的统一装配

`assemble_t4` 和 `assemble_h8` 均接受从零开始的节点编号。H8 采用 Abaqus C3D8 的局部节点顺序和八点 Gauss 积分，代码检查每个积分点的 Jacobian 行列式。输入保持原网格，调用时可以切换装配后端。

| 装配 | 关键字 |
|---|---|
| scikit-fem CPU | `backend="skfem"`，默认 |
| Warp CPU | `backend="warp", device="cpu"` |
| Warp GPU | `backend="warp", device="cuda:0"` |

[同网格的速度、矩阵和响应误差](../research/benchmarks/README.md)包含八叶盘 H8、十八叶盘 T4、固定界面降阶和接头摩擦计算。

只做 CPU 计算时安装 `python -m pip install -e ".[fem]"`。对照 NVIDIA GPU 时安装 `python -m pip install -e ".[fem,warp]"`。直接读取 ANSYS 或 Abaqus 导出的矩阵不需要以上可选库。

[assemble_t4](../nhp/fem/assembly.py) 接收三维节点和从零开始的四节点单元连接表，采用各向同性小应变线弹性和一致质量。两种实现分别用 [scikit-fem](https://scikit-fem.readthedocs.io/) 和 [Warp FEM](https://nvidia.github.io/warp/modules/fem.html) 计算相同的弱式

$$
M_{ij}=\int_\Omega\rho N_i\cdot N_j\,dV,\quad
K_{ij}=\int_\Omega\left[2\mu\,\varepsilon(N_i):\varepsilon(N_j)
+\lambda\,\mathrm{div}(N_i)\,\mathrm{div}(N_j)\right]dV .
$$

这里 $N_i$ 为向量形函数，$\varepsilon(u)=(\nabla u+\nabla u^T)/2$。每个节点依次存储 $x,y,z$ 三个平移分量。每个单元需满足 $\det[x_2-x_1,x_3-x_1,x_4-x_1]>0$。

```python
import numpy as np
from nhp.fem import assemble_t4

x = np.vstack((np.zeros(3), np.eye(3), np.ones(3)))
cells = [[0, 1, 2, 3], [1, 2, 3, 4]]
material = dict(young=210e9, poisson=0.3, density=7800.0)
solid = assemble_t4(x, cells, **material)  # backend="skfem" or "warp"
fe = solid.restrict(np.arange(9, 15))      # 节点 0、1、2 固支
print(fe.to_model().natural_frequencies())  # Hz
```

两条路径均返回 CPU 上的双精度 SciPy CSR 矩阵。Warp 可在 CPU 或 CUDA 上装配。使用 CUDA 时只传回有效块，首次调用可能触发编译。装配结果尚未约束，默认 $C=0$。`restrict(free)` 按指定顺序保留零位移约束消元后的自由度。大型问题先在稀疏矩阵上降阶，再调用 `to_model()`。

## 保留接触坐标后再降阶

固定界面 Craig–Bampton 法将自由方程分为保留的物理坐标 $b$ 和内部坐标 $i$。在上面的固支模型中，第一行对应节点 3 的 $x$ 位移，可以把它保留下来施加力和定义间隙。

```python
from nhp.fem import craig_bampton

V, fixed_hz, stats = craig_bampton(fe, boundary=[0], modes=2, enrich=True)
model = fe.project(V).to_model()
print(fixed_hz, stats)
```

[降阶代码](../nhp/fem/reduction.py)求解

$$
K_{ii}\Psi=-K_{ib},\qquad K_{ii}\Phi=M_{ii}\Phi\Lambda,
\qquad V_0=\begin{bmatrix}I&0\\\Psi&\Phi\end{bmatrix}.
$$

$V$ 的物理行序与原矩阵相同，前几列按 `boundary` 的输入顺序排列。`fixed_hz` 是固定界面内部模态频率。求降阶系统固有频率用 `model.natural_frequencies()`。一般外力与接触映射分别变为 $V^T f$ 与 $B V$。

启用 `enrich=True` 时，用相同的刚度分解求 $K_{ii}R=M_{ib}+M_{ii}\Psi$，即内部动态约束关于 $\omega^2$ 的一阶修正。各列先按质量范数缩放，再去掉与 $\Phi$ 重复的方向，避免弱耦合界面被较强列掩盖。返回的 `stats` 含分阶段耗时和各组方程最差列的相对残差。

- 内部 $M_{ii},K_{ii}$ 应实对称正定。代码检查对称性、所求特征值和残差，无法据此证明整个矩阵正定。
- 多求一阶来检查截断处的间隔。当相邻特征值的相对间隔不超过 $10^{-8}$ 时会报错，应调整 `modes` 以保留整组模态。完整重根内的振型可以旋转，复核时比较物理测点响应。
- 默认使用 CPU SuperLU。CUDA 13 环境可安装 `python -m pip install -e ".[cuda]"` 并传入 `cuda=True`，将稀疏逆作用交给 cuDSS。ARPACK 迭代、矩阵投影仍用 CPU。GPU 装配与 GPU 求解可独立选择。
- 已安装 Intel oneMKL 时，将环境变量 `MKL_RT` 设为 LP64 运行库的绝对路径，调用 `craig_bampton(fe, boundary, modes, enrich=True, pardiso_threads=8)` 可在 CPU 上使用 [PARDISO](../nhp/fem/_pardiso.py)。线程数为局部请求，不能与 `cuda=True` 同用。Windows 下应确保 PyTorch 与 oneMKL 共享同一 Intel OpenMP 运行库。检测到重复运行库时应检查安装目录，避免强行放宽加载限制。
- 此接口处理双精度实对称正定的内部刚度块，使用 32 位索引。它不能用来分解跨越共振后的不定动刚度、一般复数行波块或非对称摩擦切线。检查计算模式时见[叶盘与矩阵类型](rotor_fem.md)。
- 每次调用仅分解一次 $K_{ii}$。静力与惯性修正批量回代，ARPACK 每次只取一列。[cuDSS 后端](../nhp/fem/_cudss.py)在同一 CUDA 流上复用这块显存，返回独立的主机数组。分解和求解均检查 cuDSS 状态，退出时释放句柄。改变刚度、约束或界面后须重新分解。

### 高阶惯性修正与全场平衡

当关心端口以外的位移或内力时，还应把降阶位移代回原方程。端口误差很小时，正交补空间仍可能有明显的力残差。对于内部无外载的线性无阻尼子结构，在静力点附近展开内部约束映射

$$
T(s)=(K_{ii}-sM_{ii})^{-1}(-K_{ib}+sM_{ib}),\qquad s=\omega^2 .
$$

零阶为 $\Psi$，一阶满足 $K_{ii}R_1=M_{ib}+M_{ii}\Psi$，之后满足 $K_{ii}R_{j+1}=M_{ii}R_j$。在每级保留已有空间之外的独立方向 $Q_j$，下一次只需解 $K_{ii}Z=M_{ii}Q_j$。固定界面模态空间在该逆作用下保持不变。若数值上舍弃了近相关列，高次系数的再现也会受截断影响。

~~~python
from nhp.fem import craig_bampton
from research.cuda_fem.correction_order import chain

fe, ports = chain()
V, fixed_hz, stats = craig_bampton(
    fe, ports, 4, correction_order=3, max_basis_bytes=128 * 1024
)
print(V.shape, stats["correction_order_used"], stats["basis_bytes"])
~~~

未指定 `correction_order` 时，原有 `enrich=False` 与 `enrich=True` 分别对应 0 级和 1 级。显式阶数应为非负整数，`enrich=True` 与 0 级冲突。2 级及以上仍只分解一次 $K_{ii}$。高阶路径用质量正交投影去掉已有方向，以各候选列的原质量范数归一化。投影后质量 Gram 矩阵的特征值须超过 $10^{-12}\max(1,\lambda_{\max})$，再作两次正交投影和 Cholesky 归一化。没有剩余独立方向或内部空间已满时提前结束。质量正交误差按 Gram 矩阵与单位阵之差的最大元素绝对值检查，要求低于 $10^{-7}$。

- 新增的 `correction_order_used` 是最高的非空修正级，`correction_columns` 是这些级实际增加的列数。`correction_residual` 包含全部已求修正方程的最差列，门槛仍为 $10^{-8}$。`enrichment_s` 单列高阶路径中的扩充和复核耗时，第一组回代仍归入 `static_s`。这些附加诊断针对请求 2 级及以上的调用。
- 若全阶维数为 $n$、端口数为 $b$、固定界面模态数为 $m$、修正阶数为 $p$，最终双精度稠密基底的保守上界为 $8n\min(n,b+m+pb)$ 字节。指定 `max_basis_bytes` 后，上界超限会在分解前报告 `MemoryError`，即使后续可能发生秩亏。显式给出阶数或内存限制时，`basis_bound_bytes` 与 `basis_bytes` 分别报告上界和实际基底字节数。该限制仅约束最终基底，稀疏因子、投影、正交化临时数组和设备工作区还需额外空间。

[独立算例](../research/cuda_fem/correction_order.py)用 96 个质量块串联，质量从 0.9 到 1.1 kg 线性分布。相邻弹簧为 1 N/m，每块另有 0.2 N/m 对地刚度，两端各额外接地 1 N/m。右端与左端分别施加 1、0.2 N，保留这两个端口和 4 个固定界面模态。以完整稠密动刚度解为参照。表中误差均为相对二范数，全场残差为 $\|(K-\omega^2 M)Vq-f\|_2/\|f\|_2$。

| 修正级数 | 维数 | 0.30 rad/s 端口误差 | 0.30 rad/s 全场位移误差 | 0.30 rad/s 全场残差 | 0.65 rad/s 全场残差 |
|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 1.04e-2 | 1.60e-1 | 7.42e-2 | 0.600 |
| 1 | 8 | 1.77e-4 | 2.10e-2 | 9.84e-3 | 0.751 |
| 2 | 10 | 2.79e-6 | 2.61e-3 | 1.24e-3 | 0.619 |
| 3 | 12 | 4.23e-8 | 3.19e-4 | 1.54e-4 | 0.724 |
| 6 | 18 | 1.06e-13 | 4.67e-7 | 2.48e-7 | 0.539 |

![接地质量链在两个驱动频率的端口相对误差和全场相对残差随修正阶数的变化](figures/cb_corrections.svg)

在 0.30 rad/s，3 级时端口误差已小于 $10^{-7}$，全场力残差仍超过 $10^{-4}$。在 0.65 rad/s，3 级投影残差约 $1.5\times10^{-16}$，同时全场残差约 0.724。静力点展开无法保证跨过极点后的精度。遇到这类工况，可增加覆盖目标频段的固定界面模态，再按目标频率和物理量验算。低频点上的结果不能证明高次谐波或不同接触解支收敛。

~~~bash
python -m research.cuda_fem.correction_order
python -m research.cuda_fem.correction_order --figure docs/figures/cb_corrections.svg
python -m unittest discover -s tests -p test_correction_order.py
~~~

第二条命令需要 Matplotlib。[回归测试](../tests/test_correction_order.py)包括质量耦合、近相关和微弱独立列、边界顺序、秩耗尽、分解前内存限制及错误修正拒绝。固定宽度设备回代先由主机替身核对参数，再用真实 cuDSS 比较四个频点上从端口力到全场位移的映射。用 `python -m unittest tests.test_fem_reduction.ReductionTests.test_cudss_and_lu_agree_on_physical_ports` 检查二级和五级修正，以及三个端口仅有两个独立方向的情形。该检查要求只分解一次，映射相对差小于 $10^{-9}$。缺少 CUDA 时会跳过。此处比较两种线性求解后端，还需另查上表的截断误差。

### 刚度很大时，固定界面残差为何会显示为零？

单根极硬的弹簧使两个内部坐标几乎同步。弹簧力由两个接近的数之差决定，分别计算刚度乘积再相减会丢掉小量。取内部刚度 $K_{ii}=\begin{bmatrix}s+1&-s\\-s&s+1\end{bmatrix}$、单位质量和右端 $(1,0)^T$。对返回列 $(x,y)$，用存储浮点数的精确有理数值复算

$$
r_1=x+s(x-y)-1,\qquad r_2=y-s(x-y).
$$

| 弹簧刚度 $s$ | 普通稀疏乘法的残差范数 | 逐项复算 | 按 $10^{-8}$ 验收 |
|---:|---:|---:|---|
| $10^7$ | $9.31\times10^{-10}$ | $4.01\times10^{-10}$ | 均通过 |
| $7\times10^8$ | 0 | $2.73\times10^{-8}$ | 复算拒绝 |

此处用 CPU SuperLU，舍入细节随分解实现变化。第二例可以排除仅靠换分解器达标的可能。若残差足够小，和与差方程要求 $x,y$ 都在 $[1/4,3/4]$，它们的差必为 $2^{-54}$ 的整数倍。由 $|r_1-r_2|\le\sqrt{2}\|r\|_2$ 得到残差下界

$$
\min_{j\in\mathbb Z}|(2s+1)j\,2^{-54}-1|/\sqrt2
=2.73437\times10^{-8}.
$$

这是返回双精度物理坐标的限制。可以另选相对位移坐标或更高精度的表示。反复迭代后继续用同一表示，仍无法满足这里的方程门槛。

[验收代码](../nhp/fem/reduction.py)逐列检查静力、模态和惯性修正。用行非零项数、机器精度与 $|A|\,|x|$ 估计稀疏乘法的舍入量级。可能影响判定时，将各乘积拆成高低两部分，把右端与所有项一并求和。模态复算保留 $\lambda M_{ii}\phi$ 的乘积余项，惯性修正从 $M_{ib}+M_{ii}\Psi$ 重新计算。仍用原门槛，静力与修正为 $10^{-8}$，模态为 $10^{-6}$。零载荷列要求零缺陷。代价为附加的绝对值矩阵乘法和风险列的分批复算，统计中的分解与模态计时均不含最后验收。

运行 `python -m unittest tests.test_fem_reduction tests.test_residual` 复算。[测试](../tests/test_fem_reduction.py)还将单位右端移至质量耦合块，检查惯性修正，另以同向振型检查误拒。这里假设输入已正确装配、乘积处于双精度正常指数范围。通过这些方程不能保证截断后完整频响已收敛。

## 稀疏线性求解 / Sparse linear solves

| 方程和变化 | 建议入口 | 可复用的计算 |
|---|---|---|
| 实对称正定 $Ax=b$，多个载荷 | [PCG](../nhp/fem/pcg.py) | 对角或对称多重网格预条件器、已知软模态 |
| 完整 CSR 的值变化，稀疏模式固定 | [pardiso_sequence](../nhp/fem/_pardiso.py) | 排序与符号分析。数值因子随矩阵更新 |
| $K-\sigma M$，载荷方向不变 | [ShiftedKrylov](../nhp/fem/shifted.py) | 一个参考频点的复分解和逐步扩展的子空间 |
| 固定实正定结构，少数弹簧调刚度 | [PortUpdate](../nhp/fem/ports.py) | 结构分解、端口柔度、固定载荷的自由位移 |

这些是独立接口，未改变谐波平衡、延拓与降阶的默认路径。先用[可复算的数值检查](../research/sparse_solvers/README.md)核实残差与目标输出。

### 正定系统与弱模态 / Checked PCG

~~~python
from nhp.fem import PCG, rigid_body_modes

# 实体网格 xyz 的每个节点按 x, y, z 排序。free 是保留的方程编号。
B = rigid_body_modes(xyz)[free]
solver = PCG(Kff, preconditioner="amg", candidates=B, cuda=False)
out = solver.solve(b, rtol=1e-8, scaled_rtol=1e-8, maxiter=2000)
if not out.converged:
    raise ArithmeticError((out.steps, out.residual, out.scaled_residual))
x = out.x
~~~

默认 `PCG(A)` 用 Jacobi。`pip install -e ".[amg]"` 启用 PyAMG，`cuda=True` 另需 CuPy。复用同一实例可求新的载荷，传 `x0=x` 可以热启动。输入和返回向量都在主机。三维实体的 `candidates` 用于指导聚合，按实际方程顺序切行。壳、梁和混合场需自行构造。先消除自由刚体运动，正对角和对称检查不能证明正定性。

[对称 V 循环](../nhp/fem/multigrid.py)在 CPU 上建层，使用 $A_c=P^TAP$，配对的前后平滑都用 $W=\tfrac{4}{3}\mathrm{diag}(|A|\mathbf 1)^{-1}$。在有效行上 $\rho(WA)\le 4/3<2$，平滑对称项 $2W-WAW$ 正定。仅在末层转成小型稠密矩阵。在 CUDA 上，各层驻留设备，PCG 每步仍需读取标量。多列候选可能增加粗层填充，建议先在较小网格上检查内存。

已知某个软模态 $Z$ 会显著放大位移时，另传 `coarse=Z`。令 $Q=Z(Z^TAZ)^{-1}Z^T$，初值加上 $Q(b-Ax_0)$，对基准预条件器 $B_0$ 使用平衡修正

$$
B=Q+(I-QA)B_0(I-AQ).
$$

这会显式求出该方向的响应。列向量需要在能量内积下独立，程序存储两组稠密基，建议只放少量关键方向。`coarse` 和 `candidates` 可以独立使用。

每次准备退出都用原始矩阵重算 $r=b-Ax$，同时检查 $\|r\|/\|b\|$ 和 $\|D^{-1/2}r\|/\|D^{-1/2}b\|$，其中 $D=\mathrm{diag}(A)$。若递推值过早达标则从真实残差重启，`out.restarts` 记录次数。达到上限时须检查 `out.converged`。当 $e_i=(v_i^Tr)/\lambda_i$ 且 $\lambda_i$ 极小时，两项残差都可能掩盖显著位移误差。另核验传感器、接触相对位移和反力。

### 同位静柔度的二次余项 / Static compliance bounds

当测点与载荷同位且同向，目标是 $H=F^T A^{-1}F$。设 $A$ 为实对称正定矩阵，$X$ 是少数几列近似位移。只看 $X^T R$ 可能漏掉弱模态，尤其是从零开始的 Galerkin 迭代。用补偿残差 $R=F-AX$ 可以得到

$$
H_0=F^T X+X^T R,\qquad H-H_0=R^T A^{-1}R.
$$

给定试探方向 $Z$，在其张成的空间中近似解 $AY=R$。先对 $Z^TAZ$ 按对角缩放，再截去不超过最大特征值 $10^{-12}$ 倍的方向。用实际算出的 $Y$ 重新计算 $S=R-AY$，即使投影不精确，仍有

$$
Y\approx Z(Z^TAZ)^\dagger Z^T R,\qquad
L=H_0+Y^TR+S^TY,\qquad H-L=S^T A^{-1}S.
$$

若有独立依据保证 $A\succeq\alpha I$ 且 $\alpha>0$，则 $L\preceq H\preceq L+S^TS/\alpha$。最小 Ritz 值通常高估最小特征值，不能直接代入。未提供下界时 `upper` 返回 `None`。

```python
from nhp.fem import compliance_bounds

# A is a symmetric SPD CSR matrix. F and X have matching columns.
check = compliance_bounds(A, F, X, directions=B)
print(check.stationary, check.gain, check.rank, check.lower)
```

`directions` 接受实向量、窄矩阵或接收二维主机残差并返回试探方向的函数。可传入已知的软模态，或用已有 V 循环生成方向。预条件器本身未必给出下界。函数逐列用补偿求和复核，适合抽查关键端口，调用成本需单独计时。它不改变位移和求解器停止条件。

当 $(H_0)_{jj}>0$ 且 $L_{jj}>(H_0)_{jj}$，比值 $(L_{jj}-(H_0)_{jj})/L_{jj}$ 是 $H_0$ 第 $j$ 个自柔度相对误差的下界。超过目标可以预警，小值不能证明合格。此结论针对 $H_0$，原始 $F^T X$ 还含一阶误差。矩阵不等式只约束实载荷组合的二次型，不逐项约束交叉柔度。界在精确算术下成立，浮点计算没有严格区间保证。调用方须确认正定性与谱下界。输入必须严格对称，若对组装结果作了对称化，参考解也须基于同一改造矩阵。复动刚度和未约束的自由体不适用。见[弱模态反例](../tests/test_compliance.py)。

### 大刚度下的平衡复核 / Cancellation in the equilibrium check

当多个大内力抵消时，即使从原矩阵重算，普通稀疏乘加也可能把残差低估一个数量级。设 $D=\mathrm{diag}(A)$，$w_i=1/\sqrt{D_{ii}}$。旧判据只比较 $\epsilon\|Dx\|_2$ 和 $\epsilon\|D^{1/2}x\|_2$ 与两种残差目标，忽略了一行中许多项依次累加的误差。

取 128 个叶节点接到一个中心节点，每条边热导 $c=0.1$，各节点散热和供热均为 $h=3\times10^{-8}$。方程为 $(c L+hI)x=h\mathbf 1$，其中 $L$ 为无权星形图的拉普拉斯矩阵。理想温度处处为 1。由于浮点存储的中心对角元 $128c+h$ 已经过一次舍入，验收时必须按实际存储的各项乘加，不能直接认定均温解的残差为零。

| 路径 | 旧报告值 | 旧解有理数复算 | 新解有理数复算 | 迭代步数变化 |
|---|---:|---:|---:|---:|
| PCG，初值为 1 | 7.77e−9 | 8.59e−8 | 2.07e−9 | 1 → 0 |
| PCG，零初值 | 6.56e−9 | 6.92e−8 | 2.07e−9 | 3 → 5 |
| 块 PCG，首列 | 1.35e−9 | 5.25e−8 | 2.07e−9 | 6 → 4 |
| Schur PCG，单列和批量首列 | 3.06e−9 | 7.36e−8 | 2.12e−9 | 21 → 2 |

表中为未缩放相对残差。两种容差均为 $10^{-8}$，故旧解全部超限。批量采用 $[b,-2b,0]$，Schur 以中心为界面，每 16 个叶节点为一组。用 `fractions.Fraction` 按存储值独立求每一行的和，转回双精度后计算原始与加权二范数。旧热启动甚至把已合格的均温解改成了不合格解。复算见[残差测试](../tests/test_residual.py)。

`PCG`、`block_pcg` 和 `SchurPCG` 在主机对每列筛选。设 $m_i$ 为第 $i$ 行存储项数，$z=\max_j |x_j/w_j|$，则

$$
\sum_j |a_{ij}x_j| \le z\sum_j|a_{ij}|w_j,\qquad
p_i=(m_i+1)\epsilon\sum_j|a_{ij}|w_j .
$$

用双精度机器精度 $\epsilon$ 估计各项乘加的累计影响。建模时只保留 $\|p\|_2$ 和 $\|w p\|_2$ 两个标量，$w p$ 表示逐项乘积。每次验收分别取对应的标量 $C$、当前残差范数 $v$ 和绝对目标 $t$。若 $z C+8\epsilon v\ge\min(t,|v-t|)$，则用 [Dekker 乘积分拆](../nhp/fem/residual.py) 计算 $a_{ij}x_j=p_{ij}+\ell_{ij}$，逐行将 $-b_i$、乘积及低位交给 `math.fsum` 求和再取反。靠近通过边界的短行也要复核。这里的误差估计用于筛选，浮点计算未使用区间包络。最终仍用原来的两种容差判断，零载荷列保持零解。

~~~bash
python -m unittest tests.test_residual tests.test_pcg tests.test_block_pcg tests.test_schur
~~~

代价是建模时多读一次 CSR。单线程 CPU 对公开钢轨 79,841 阶、553,921 个非零元的直接解做残差复核，阈值 $10^{-8}$。先预热一对，再交替次序六对。建立两个筛选标量的中位时间 3.80 ms。单列检查中位时间从 0.965 到 0.898 ms，前四列一起检查从 5.66 到 6.11 ms，未触发补偿。这是验收部分的成本，整次求解还取决于预条件和迭代次数。可直接复核任意实 CSR 的单列或多列解。

~~~python
from nhp.fem import accurate_residual

r = accurate_residual(Kff.tocsr(), out.x, b)
~~~

补偿只作用于主机复核和缺陷校正。迭代内仍用普通稀疏乘法。重启时先独立求位移增量再加回，收紧内层目标。若重启后存储的位移完全不变且残差超限，返回未收敛。逐行补偿比 CSR 乘法慢，临时乘积按约 65,536 个非零元分批，单条宽行单独处理。适用双精度正常指数范围，须避免中间拆分溢出或低位下溢。已经在组装时丢失的系数、绝对位移中无法表示的微小伸长都不能靠重算恢复。参见[弹簧链的独立内力验收](../research/sparse_solvers/README.md)。

### 多右端与实体位移 / Two kinds of blocks

一个节点按 $x,y,z$ 连续编号、每个节点保留三个方向时，`PCG(A, preconditioner="nodal3")` 使用节点块 Jacobi。取 $D_i=A[3i:3i+3,3i:3i+3]$，每步对三个分量一起施加 $D_i^{-1}$。它保留局部方向耦合，不能处理跨节点的长波软模态。删除部分方向约束后须重新检查编号。

另一个问题是 $AX=B$ 的多列激励。可复用同一个 `PCG` 逐列求解，或使用[块 PCG](../nhp/fem/block.py)同时更新。令 $P^TAP=I$，更新为 $X\gets X+P(P^TR)$，$R\gets R-(AP)(P^TR)$。小型能量 Gram 矩阵通过特征分解剔除线性相关搜索方向，逐列保留原始载荷并检查两种真残差。块步数与逐列累计步数的计算量不同。GPU 在判秩时与主机同步。

若上一工况已有位移块，可用 `block_pcg(solver, B, x0=previous, rtol=1e-8)`。初值、载荷的自由度顺序和列顺序须一致。验收按当前载荷逐列归一化。详见[非零初值的收益、重启与错误归一化反例](block_warm_start.md)。也可以用 `reuse=(B0, X0)` 在旧载荷空间内拟合，逐列复核，任一列未通过就完整冷启动。见[两列载荷只改一列，为什么多算了一倍？](load_reuse.md)。

若修改量小于原位移的舍入间距，可保留两部分状态，分别跟踪乘积和更新误差。见[两种舍入误差如何改变稀疏平衡](compensated_csr.md)，包括正定反例、百万节点热环与可选的 Warp 复核。

~~~python
from nhp.fem import PCG, block_pcg

solver = PCG(A, preconditioner="amg", cuda=False)
out = block_pcg(solver, B, rtol=1e-8)
if not out.converged:
    print(out.residual, out.scaled_residual)
~~~

单列时可用 `solver.solve(b, callback=lambda step, rel: history.append((step, rel)))` 记录递推残差。最终验收用返回值的 `residual` 和 `scaled_residual`。

### 量纲变化会改变验收结果吗

若整体改变载荷或刚度单位，解应随单位变换。对实正定系统，验收关注原方程和对角加权方程的**逐列**相对残差。令 $w=D^{-1/2}$，$r_j=b_j-Ax_j$，两项分别为 $\|r_j\|_2/\|b_j\|_2$ 和 $\|w r_j\|_2/\|w b_j\|_2$。批处理中的大载荷不能替小载荷通过验收。直接平方再求和可能把有限的分母算成无穷大，或把非零分子算成零。

以下构造专门放大双精度的指数边界。它们可用来检查程序，出现频率不能代表真实工程模型。

| 问题与预算 | 原算法 | 逐列保护后 |
|---|---|---|
| 下例 Schur 迭代 1 步，容差 $10^{-8}$ | 单列未通过，批量与重排均报告 0 并通过 | 三种布局的原始相对残差均约为 $10^{-7}$，全部未通过 |
| 两行块 PCG，刚度整体乘 $10^{300}$，容差 $10^{-14}$ | 1 步后加权残差显示 0 | 1 步约 $10^{-13}$，2 步通过，与原单位一致 |
| 非对称刚度 $A=10^{200}[[1.5,0.25],[0.65,1.3]]$ | 对称性检查可能放行，实数 PARDISO 仅取上三角 | 相对偏斜约 0.269，分解前拒绝 |
| 六行 Craig–Bampton，第二端口耦合 $10^{-180}$ | 质量内积下溢，丢失独立方向，降阶基为 4 列 | 保留 5 列，可重构两端口对频率平方的静态导数 |

~~~python
import numpy as np
from scipy.sparse import csr_matrix
from nhp.fem import SchurPCG

a = csr_matrix([[1e40, 1, 0], [1, 1, 0], [0, 0, 1e40]])
b = np.array([0., 1e153, 1e160])
solver = SchurPCG(a, [-1, -1, 0])
for width, pack in ((1, False), (2, False), (1, True)):
    out = solver.solve(np.column_stack((b, b * 0)), rtol=1e-8, maxiter=1,
                       batch_size=width, pack=pack)
    assert not out.converged
    np.testing.assert_allclose(out.residual, [1e-7, 0.], rtol=1e-12)
~~~

首步后界面第一行还有 $10^{153}$ 量级的不平衡力。该行刚度很大，加权相对残差只有 $10^{-20}$，所以两项都要查。主机逐列用 BLAS 的缩放二范数。Schur 仅对有风险的列在当前批内乘二的整数次幂，求解后恢复位移。若舍入改变返回值，会把该位移换回工作单位再验算。若缩放会抹掉一个输入分量或位移超出可表示范围，则报错。块 PCG 在列峰值归一化后，若加权范数过大或停止阈值过小，再除以 $\sqrt{\|w b_j\|_2/\|b_j\|_2}$，让两种范数分担指数。单列 PCG 仍要求用户先调整极端载荷单位。

实对称性以 $\|A-A^T\|_F \le 10^{-12}\|A\|_F$ 判断。PARDISO 先在独立 CSR 对象中归并重复坐标，检查时将两侧同除以最大绝对系数。原有复数一般矩阵仍保留上下三角及显式零。正对角和足够小的偏斜只能排除部分错误，不能保证正定。Craig–Bampton 先对每个非零修正方向按峰值缩放，再进行质量归一化和投影。零右端对应的残差必须为零。

额外代价包括主机逐列范数、极端批的临时副本以及修正向量的峰值扫描。即使残差小，也须核验目标位移、反力及降阶空间。极度病态的刚度、矩阵乘积本身溢出和组装时被舍入的弱项仍可能导致失败。可在仓库根目录复算。

~~~bash
python -m unittest tests.test_block_pcg tests.test_pcg tests.test_schur tests.test_residual
python -m unittest tests.test_pardiso_inputs tests.test_pardiso tests.test_fem_reduction
~~~

### 分解前估算内存 / Symbolic analysis

输入 CSR 的下标可以放入 32 位，填充后的因子仍可能超限。[独立的 64 位入口](../nhp/fem/_pardiso.py)保留 LP64 运行库，调用 `pardiso_64`，仅接受原始规模和非零数在 int32 范围内的双精度实正定 CSR。

~~~python
from nhp.fem import pardiso64, pardiso_memory

# 可单独执行符号分析，查看一次估计。正式求解也会在分解前检查限额。
info = pardiso_memory(K, threads=8)
print(info.factor_nnz, info.peak_kb)
with pardiso64(K, threads=8, max_peak_kb=budget_kb) as solve:
    x1 = solve(b1)
    x2 = solve(b2)
~~~

按 [Intel C 接口](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2025-2/pardiso-iparm-parameter.html)的零基数组，内部峰值估算为 $\max(p_{14},p_{15}+p_{16})$ KB。$p_{17}$ 是报告的因子非零数。阶段 11 本身会分配内存，不能确认正定性。`budget_kb` 由用户根据可用内存留足余量后指定，只对估算值生效，不限制进程总内存。超限则释放分析结果，跳过阶段 22。数值分解后可在上下文中多次回代，每次都应检查原方程。见 [千万级测试方案](../research/benchmarks/industrial/README.md)。

### 复动刚度与扫频 / Dynamic stiffness

一般阻尼用 $Z(\omega)=K+i\omega C-\omega^2 M$。配置上文的 `MKL_RT`，用双精度完整 CSR。以下 `Z0`、`Z1` 是两个频点的 `complex128` 矩阵。

~~~python
from nhp.fem import pardiso_sequence

with pardiso_sequence(Z0, threads=8) as solve:
    x0 = solve(loads)       # 一列向量或多列载荷
    solve.refactor(Z1)      # 保留符号分析，更新数值分解
    x1 = solve(loads)
~~~

同一上下文只支持一种类型，`float64` 要求实正定，`complex128` 按一般复矩阵处理。沿用 PARDISO LP64，同一线程进入、回代和退出。先统一 CSR 模式，在抵消位置保留显式零。更新失败后退出并重新创建。复矩阵路径关闭依赖首个频点数值的缩放和匹配，出现主元扰动时明确报错。检查单位、缩放、共振奇异性和原方程残差后再决定是否独立分解。

**固定方向载荷与比例阻尼**。当 $C=\alpha M+\beta K$，写成 $Z=a(K-\sigma M)$，其中 $a=1+i\omega\beta$，$\sigma=(\omega^2-i\omega\alpha)/a$。取 $P=(K-\sigma_0M)^{-1}$，则 $(K-\sigma M)P=I-(\sigma-\sigma_0)MP$。一次 Arnoldi 递推对所有频点适用。保存 $U_j=PV_j$，在小矩阵上求

$$
y=\arg\min_y\left\|\|b\| e_1-[\bar I-(\sigma-\sigma_0)\bar H_j]y\right\|_2,
\qquad x=U_j y/a .
$$

~~~python
import numpy as np
from nhp.fem import ShiftedKrylov, pardiso_sequence

a = 1 + 1j * omega * beta        # omega 为 rad/s 数组
sigma = (omega**2 - 1j * omega * alpha) / a
with pardiso_sequence((K - sigma[0] * M).tocsr(), threads=8) as inverse:
    space = ShiftedKrylov(K, M, b, sigma[0], inverse, max_basis=16)
    for s, c in zip(sigma, a, strict=True):
        out = space.solve(s)
        if not out.converged:
            raise ArithmeticError((s, out.residual))
        x = out.x / c
        # 在此核对原频点的 Z @ x - b 与观测量
~~~

每次用原始 $K,M$ 复算残差，按需扩基。两组复基共约 $16n(2m+1)$ 字节，$n$ 为未知量数，$m$ 为 `max_basis`。接近极点或频带过宽时，可分段重建或逐点直接分解。改变载荷方向、接触切线或一般非比例阻尼会破坏上述复用条件。若用 SciPy，可将参考矩阵转成复数 CSC 后传入 `splu(...).solve`。固定参考分解直至该段结束。

### 大刚度下的弹簧力 / Port flexibility

令 $V$ 每列表示一个相对位移方向。实正定基础刚度 $A$ 固定时，先回代 $U=A^{-1}V$，$y=A^{-1}b$。对活动弹簧求

$$
(V^T U+\mathrm{diag}(1/k_i))f=V^T y,\qquad x=y-Uf.
$$

~~~python
import numpy as np
from scipy.sparse.linalg import splu
from nhp.fem import PortUpdate

update = PortUpdate(splu(A.tocsc()).solve, V)
for x, f in update.sweep(b, [[0, 0], [1, 2], [1e14, 2e14]]):
    print(np.linalg.norm(A @ x + V @ f - b))
~~~

`update.solve(b, k)` 计算单组，`sweep` 对同一载荷只回代一次。零刚度关闭对应方向，负刚度不适用。对角平衡后的小系统若病态会报错。检查 $Ax+Vf=b$，活动方向的压缩量可由 $f_i/k_i$ 恢复。极大刚度下两节点位移可能相同到机器精度，直接相减再乘 $k_i$ 会放大舍入误差。这里只求指定弹簧状态的线性系统，开闭、粘滑及其切换仍由非线性接触模型决定。基础刚度变化后须重新创建对象。

## 从已有矩阵开始

**先核对物理自由度，再比较响应。** 两组教学文件描述同一个系统，方程顺序相反。ANSYS 格式按 $(41,\mathrm{UX}),(7,\mathrm{UY})$ 排列，Abaqus 格式读入后按 $(7,2),(41,1)$ 排列。以下结果来自构造矩阵的实算，尚未用商业软件工程文件验证。

按激励、接触的顺序记 $x=(x_{41,X},x_{7,Y})^\top$，$e_i$ 为单位列向量，$[z]_+=\max(z,0)$。单侧间隙只作用在第二个物理坐标上。

$$
\begin{gathered}
M\ddot x+C\dot x+Kx+100e_2[x_2-0.02]_+=e_1\sin(\omega t),\\
M=\begin{bmatrix}2&0\\0&1\end{bmatrix},\quad
C=\begin{bmatrix}0.4&-0.1\\-0.1&0.3\end{bmatrix},\quad
K=\begin{bmatrix}40&-10\\-10&20\end{bmatrix}.
\end{gathered}
$$

在项目根目录运行。`HBConfig(harmonics=3)` 保留直流和前三阶谐波，内部共有 $N_h=4$ 组系数。接触力按事件区间投影，256 个均匀相位点用于读取时程峰值。

```python
from pathlib import Path

import numpy as np

from nhp.fem.abaqus import read_abaqus
from nhp.fem.ansys import read_ansys
from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, NewtonSolver, SolverError
from nhp.forces import Gap

d = Path("nhp/models/fem")
ansys = read_ansys(d / "M.mtx", d / "K.mtx", d / "C.mtx", dofs=[(41, "UX"), (7, "UY")])
abaqus = read_abaqus(d / "toy_MASS1.mtx", d / "toy_STIF1.mtx", d / "toy_DMPV1.mtx")
sweep = FrequencySweep(
    start=2.5, stop=3.0, endpoints=True, arc_len=0.04,
    max_iter=24, max_err=1e-11, newton_options={"max_err": 1e-11},
)
curves = []
for fe, x, y in [(ansys, "UX", "UY"), (abaqus, 1, 2)]:
    i, j = fe.index(41, x), fe.index(7, y)
    model = fe.to_model()
    load = HarmonicLoad((i,), sine=1)
    for method in ("ad", "analytic"):
        gap = Gap((j,), g=0.02, k=100, integration="event")
        config = HBConfig(harmonics=3, samples=256, derivatives=method)
        problem = HarmonicBalance(model, load, gap, config)
        try:
            NewtonSolver(problem, max_err=1e-11, max_iter=24).solve_w_X(3.0)
        except SolverError as error:
            print(method, error.info.message, error.info.iterations)
        branch = sweep.solve(problem)
        assert branch.failure is None and branch.values[-1] == 3.0
        w = branch.values
        q = branch.coefficients.reshape(-1, problem.Nh, 2, model.Nf)[..., [i, j]]  # 恢复激励、接触顺序
        a1 = np.linalg.norm(q[:, 1, :, 1], axis=1)
        turns = np.flatnonzero(np.diff(np.sign(np.diff(w)))) + 1
        print(fe.dofs, len(w), w[turns], a1[-1], branch.amplitude[-1, 0])
        curves.append((w, q, a1))

for name, values in zip(("ω", "q", "A1"), zip(*curves)):
    print(name, np.ptp(values, axis=0).max())  # 四组中任意两组的最大绝对差
```

**为什么要延拓？** 在 $\omega=3$ rad/s 直接从线性解启动 Newton，容差 $10^{-11}$ 下达到 24 次迭代上限。相同的事件积分下，从 2.5 rad/s 开始，伪弧长法同时校正频率和 Fourier 系数，允许频率沿分支反向变化。越过终点后再用邻近解启动定频校正，四组都到达 3 rad/s。事件积分提高力投影精度，初值与分支跟踪依然影响收敛。

![两自由度间隙接触的频响及折返区放大图](figures/fe_branch.png)

四条曲线重合。实线与虚线叠绘 ANSYS 格式的结果，两种空心符号交替显示 Abaqus 格式的结果。每组 38 个接受点，菱形标出第 12、16 点的频率极值（2.843225、2.832239 rad/s）。这两个离散样点只提示折返，确定精确折点和失稳边界还需分别计算。

- 终点的基频幅值 $A_1=\sqrt{a_1^2+b_1^2}=0.02052924$。包含直流及高阶分量的采样峰值 $\max_j|x_2(2\pi j/256)|=0.04155671$，这里自变量为相位。
- [四组逐点 CSV](../demo/results/reference/fe_branch.csv) 共 152 行。按延拓顺序对齐物理坐标后，$\omega$、$q$、$A_1$ 的最大绝对差分别为 $1.78\times10^{-15}$、$1.04\times10^{-15}$、$5.34\times10^{-16}$。

## 换成自己的导出文件

使用同一线性化状态、相同约束和一致单位的实数装配矩阵。两个读取函数均按 `mass, stiffness, damping` 传参，省略阻尼时取 $C=0$。只将粘性阻尼用于 $C\dot x$。核对约束消元后的方程、力和间隙单位，频率用 rad/s，避免在线性刚度中重复计入同一非线性接触。

**ANSYS MAPDL**　从包含质量和刚度的 `job.full` 导出稀疏 Matrix Market 文件。若文件中还含粘性阻尼，可按相同方式导出 `DAMP`。

```text
*SMAT,MassMat,D,IMPORT,FULL,job.full,MASS
*EXPORT,MassMat,MMF,M.mtx
*SMAT,StiffMat,D,IMPORT,FULL,job.full,STIFF
*EXPORT,StiffMat,MMF,K.mtx
```

[读取器](../nhp/fem/ansys.py) 支持实值 `coordinate`，按文件头展开对称项。建议从含独立实矩阵的模态分析导出，瞬态或谐响应中的 `STIFF` 可能已经包含惯性或阻尼贡献。MMF 不含节点映射，按节点加载时 `dofs` 必须按实际求解器方程顺序提供，不能按节点号猜测。Python 端不直接读 `.full` 或 `.rst`。参阅 [`*SMAT`](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_SMAT.html)、[`*EXPORT`](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_EXPORT.html)、[自由度排序](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_apdl/apdldofordering.html)。

**Abaqus/Standard**　在矩阵生成分析步中请求组装矩阵。选用粘性阻尼文件 `DMPV`，结构阻尼 `DMPS` 不能直接代入 $C$。

```text
*STEP
*MATRIX GENERATE, MASS, STIFFNESS, VISCOUS DAMPING
*MATRIX OUTPUT, MASS, STIFFNESS, VISCOUS DAMPING, FORMAT=MATRIX INPUT
*END STEP
```

- [读取器](../nhp/fem/abaqus.py) 默认读五列「行节点、行分量、列节点、列分量、值」，合并各文件的自由度并排序，保留负编号内部节点。导入后需检查无质量方程和约束乘子。可传 `dofs` 显式指定顺序。
- `FORMAT=COORDINATE` 配合 `format="coordinate"`，三列为从 1 开始的行号、列号和值。用 `size` 或有序 `dofs` 保留末尾全零方程。仅提供规模时无法按节点查找。
- 默认 `storage="full"` 原样装配。仅当所有文件都按所选自由度顺序存储对称矩阵的同一半时，指定 `"lower"` 或 `"upper"` 镜像补齐。参阅 [矩阵生成](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-mtxgenerationperturbation.htm) 和 [矩阵输出](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEKEYRefMap/simakey-r-matrixoutput.htm)。

## 大模型先降阶

[`FEMatrices`](../nhp/fem/matrices.py) 用 CSR 保存矩阵。给定按同一方程顺序排列的满列秩基 $V$，令 `reduced = fe.project(V)` 得到 $A_r=V^\top A V$，$A\in\{M,C,K\}$。再调用 `reduced.to_model()` 转为稠密物理矩阵。

`max_matrix_bytes` 默认限制单块为 256 MiB。若有 $n$ 个求解坐标，`to_model()` 先检查一块物理矩阵的 $8n^2$ 字节，创建 `HarmonicBalance` 时再检查一块 Fourier 矩阵的 $8(2N_h n)^2$ 字节。实际求解需要多块矩阵。

若 $x=Vz$，物理接触位移为 $e_j^\top Vz$，对应广义力为 $V^\top e_j f(e_j^\top Vz)$，外载也要左乘 $V^\top$。投影后不继承节点映射。普通模态基下需另行实现这层力和切线变换，不能直接把节点号传给 `Gap`。
