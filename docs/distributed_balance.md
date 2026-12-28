# 怎样对分布接触的平衡解求导？

[局部记忆切线](jenkins_tangent.md) · [分布平衡代码](../nhp/harmonic/distributed.py) · [回归测试](../tests/test_distributed_balance.py)

一个常见问题是，已知接头的预载、摩擦系数和两种刚度，想知道哪个参数最影响某一点的振幅。逐一改变参数、重求周期响应能给出检查值。在同一条光滑解支上，先解一个转置系统就能得到这个振幅对多个参数的一阶导数。

## 1　从局部接头到整面平衡

每个接触点有法向和两个切向坐标。保留 $H$ 阶谐波，用 $w=1+2H$ 个实数表示一个坐标。第一项是直流，随后是各阶余弦与正弦系数。频域的相量为 $a_h-\mathrm i b_h$。以 µm 和 N 为例，线性结构给出接触端口的柔度 $G_h$ 与无接触反力的位移 $g_h$。接触力回传到结构时与正向压缩相反，因此

$$
R(q,p)=q+G F(q,p)-g=0,\qquad
F_j=A_j T(K q_j,p),\qquad
K=\operatorname{diag}(k_n,k_t,k_t)\otimes I_w .
$$

$A_j$ 是面积份额，满足 $\sum_j A_j=1$。$T$ 表示[局部摩擦投影](jenkins_tangent.md)，输入力标度的位移，输出相对预压平衡点的增量力。$K$ 在这里是局部接触刚度，和全结构的有限元刚度矩阵不同。面积只乘一次。

在**固定**采样网格上，令 $D_j=A_j T'_j K$。先对每个接头的全部谐波作一次小矩阵乘，再按谐波把接触力传给其他节点。转置运算按相反顺序执行。

$$
Jv=v+G(Dv),\qquad J^\mathsf{T}u=u+D^\mathsf{T}(G^\mathsf{T}u).
$$

$G^\mathsf{T}$ 在实系数坐标中表示转置，对每个复相量对应 $G_h^\mathsf{H}$。频域矩阵即使复对称，也通常不满足 Hermitian 对称。这里使用系数的欧氏内积，不额外给直流乘二。

**需要多少存储？** 256 对接头、H9 有 14,592 个实未知量。一个显式双精度全局雅可比约 1.59 GiB，256 个 $57\times57$ 局部块合计约 6.35 MiB。上述数字只算矩阵元素。每阶的稠密端口柔度、工作数组及稀疏因子仍占内存。GMRES 不组装全局雅可比，收敛情况仍取决于谱和条件数。

## 2　相位变化为何也进入雅可比？

物理上，把时间零点移到另一处不会改变峰值。全程接触时，离散滑块在固定相位上更新，滑移时刻相对网格移动，微小的力误差会污染扫频斜率。以面平均轴向基波 $a-\mathrm i b$ 为参考，令

$$
\delta(q)=\operatorname{atan2}(b,a)+\delta_0,\qquad
d\delta=\frac{a\,db-b\,da}{a^2+b^2}.
$$

$S_\delta$ 把第 $h$ 阶相量乘 $\exp(\mathrm i h\delta)$。在移动网格上计算，再转回外力坐标。记不移动网格时的力函数为 $F_0$，$\Omega$ 是相位微分算子，第 $h$ 阶乘 $\mathrm i h$。

$$
F(q)=S_{-\delta}F_0(S_\delta q),\qquad
D_0=S_{-\delta}F'_0(S_\delta q)S_\delta ,
$$

$$
dF=D_0\,dq+(D_0\Omega q-\Omega F)\,d\delta .
$$

最后一项是一个秩一修正。它同时微分输入旋转和输出旋转。外力、输出位移及回代接触力都保留原有相位。若参考基波消失，锁相没有定义，代码会拒绝该点。

| 保持工况相同 | 固定时间网格 | 以轴向基波锁相 |
|---|---|---|
| 三接头合成试验，32 步，时间原点移半步 | 力系数与旋转后的原力最多差约 $2.28\times10^{-4}$ N | 差约 $3\times10^{-17}$ N |
| 对应接口 | `PhaseGrid()` | `PhaseGrid(2)` |
| 额外计算 | 无 | 输入与输出旋转、一个秩一项 |
| 仍需检验 | 步数与时间原点 | 步数、相对偏移 $\delta_0$、参考分量是否足够大 |

锁相保持同一波形在平移后的投影一致。波形变化时，粘滑切换仍可能跨过采样点。法向开闭事件仍由原有求根器确定。锁相不能代替短时滑移检验、谐波加密或分支追踪。

## 3　总导数和伴随

令目标为轴向基波幅值 $A(q)$。固定频率，参数只进入接触时，

$$
J q_p=-G F_p,\qquad
J^\mathsf{T}\lambda=A_q^\mathsf{T},\qquad
\frac{dA}{dp}=-\lambda^\mathsf{T}G F_p.
$$

求整个位移的变化用前向方程。只需要少数标量输出、参数较多时用伴随方程。若 $G$ 或 $g$ 也随参数改变，需在残差偏导内再加 $G_p F-g_p$。刚度导数可用对应的法向或切向位移列乘局部切线。预载导数需扣去参考法向直流。固定 $q$ 时采样相位不动。

对 $\mu>0$，切向投影的圆盘半径是 $\mu N$。把切向试算力和圆盘半径同乘一个正数，输出切力同倍放大。因此

$$
F_t(E,N,\mu)=\mu F_t(E/\mu,N,1),\qquad
\partial_\mu F_t=(F_t-D_E F_t\,E)/\mu.
$$

$\mu=0$ 时不返回该偏导。切换处的单侧斜率可能不同。折点附近 $J$ 可奇异，应改用增广约束。

### 只在需要时把参数列传到位移端

一次 Newton 校正只用 $R$ 和 $J$。原先每次线性化还为四个接触参数分别计算 $G F_p$。
现在保留局部力偏导，第一次读取 `lin.partials` 时才一起计算所有位移偏导，后续读取复用同一个字典。主机与 Warp 共享该字典。
只求标量响应的导数时，先算一次 $z=G^\mathsf{T}\lambda$，再对每个接触点求 $-z_i^\mathsf{T} F_{i,p}$。面积已经计入力偏导，各点求和就是全局导数。
频率还会改变柔度和自由响应，[峰值计算](../papers/2006_direct_resonance/distributed.py)仍单独计算这一列。独立的全阶伴随检查保持原有回代。

| 同一轮线性化的用途 | 原来额外的柔度乘法 | 现在额外的柔度乘法 |
|---|---|---|
| 仅 Newton 校正 | 4 次正向 | 0 |
| 同时取四个接触参数的总导数与逐点贡献 | 4 次正向与 1 次转置 | 1 次转置 |
| 显式读取四列 | 4 次正向 | 首次 4 次，重读 0 次 |

表中 $\mu>0$，不含残差、频率列和 Krylov 乘法。平衡残差、正反向切线和延迟读取的参数列必须使用同一份柔度。模型构造时将外部数组复制到不可写的字节缓冲区。已有同类缓冲区时直接复用，例如以 `eq.g` 构造其他求解模式。更换频率或柔度要重建模型，不能给 `eq.g` 重新赋值。
以 384 点、三阶、复双精度为例，每份柔度约 81 MiB，首次取列前另存四组局部力偏导约 0.25 MiB。若始终要全部显式列，这项改动没有减少矩阵乘法。

### 什么时候能省下这四次乘法？

用[制造解](../research/cuda_fem/warp_distributed_scale.py)固定三阶、128 个相位区间和同一条已知轨道，对照 `db64d70` 与 `2c94fe8`。384 个接触点对应 8064 个实未知量，128 点开离，256 点滑移。各组按原实现、按需计算的顺序列出中位耗时，单位为毫秒。仅线性化的两列还给出第 25 至 75 百分位。

| 主机与路径 | 仅线性化，原实现 | 仅线性化，按需 | 线性化并取四列，原 → 按需 | 线性化并算逐点梯度，原 → 按需 |
|---|---:|---:|---:|---:|
| Core Ultra 9 290HX Plus | 166.64 (157.78–170.85) | 136.81 (127.75–142.52) | 167.57 → 166.33 | 174.60 → 145.43 |
| 同机 RTX 5090 Laptop | 138.61 (133.93–142.13) | 116.97 (113.20–118.47) | 144.46 → 142.67 | 153.12 → 121.24 |
| EPYC 7642 | 154.88 (154.73–154.96) | 140.94 (140.83–141.08) | 154.97 → 154.79 | 158.54 → 144.71 |
| 同机 A40 | 128.70 (128.55–128.79) | 114.88 (114.68–115.00) | 128.67 → 129.02 | 132.32 → 118.86 |
| Ryzen 9 5900X | 108.17 (107.64–109.45) | 97.49 (96.93–98.57) | 108.89 → 108.26 | 112.65 → 100.30 |
| 同机 RTX 3090 | 94.37 (93.57–94.67) | 83.32 (82.75–85.19) | 95.05 → 94.48 | 98.91 → 86.32 |

- 每个规模、后端和工作量先预热一对，再在同一进程交替运行十对。BLAS 单线程，Warp 1.20.1，CUDA 在计时两端同步。Warp 路径包含主机工作。三组工作量都从新的线性化开始。模型构造、基准伴随解、核验、完整 Newton 过程与有限元分解不计时。
- 只构造线性化时，384 点的六组都在十对中全部改善。显式读取全部四列时收益很小，A40 的中位数略有增加。点数减到 128，本机 RTX 5090 Laptop 的线性化仅有 6 对改善。运行时还有其他负载，不能外推固定加速比或用这张表推断完整求解时间。
- 位移残差不超过 $2.23\times10^{-16}$ µm，四个导数与逐列收缩之差均小于 $10^{-15}$。相同种子生成的柔度、面积和位移在三台机器上逐字节相同。自由响应的实部和虚部有末位差异。分别以 $2^{-42}$ 和 $2^{-46}$ µm 为步长取整后，128 点和 384 点的各分量在三台机器上一致。

下面用 128 点复算目标量与四个梯度。目标是面积加权的轴向一阶幅值的一半。先用主机求得参考伴随，再对同一向量比较两种收缩。将点数改为 384 即可重做表中规模。计时只取 `linearize`、该行加上首次读取 `partials`、该行加上 `contributions` 与 `reaction_dual` 三种范围，每种都要从新的状态开始。

~~~python
import numpy as np
from research.cuda_fem.warp_distributed_scale import problem

model, q, _ = problem(128)
axial = model.area @ q[:, 2, 1:3] / 2
rhs = np.zeros_like(q)
rhs[:, 2, 1:3] = model.area[:, None] * axial / (2 * np.linalg.norm(axial))
psi = model.linearize(q).solve(rhs, transpose=True, rtol=1e-10)

state = model.linearize(q)
local = state.contributions(model.reaction_dual(psi))
assert np.max(abs(state.residual)) <= 2e-10
for name, column in state.partials.items():
    np.testing.assert_allclose(local[name].sum(), -np.vdot(psi, column), atol=1e-10)
~~~

### 为何只读的柔度仍可能变化？

NumPy 数组先生成可写视图，再将原数组置为只读，已有视图仍能写入。若把该数组直接交给模型，外部写入可能发生在首次读取两个参数列之间，或在向设备上传柔度之后。缓存和重新计算将使用不同的物理系统。

单点、单位面积、无摩擦，取法向刚度和预载为 1。静态反力已扣去预载，故闭合区内 $F_n=k_n q_n$。保留直流和一阶，振荡量均为零。固定 $q_n=0.5$、$G_{nn}=0.125$、自由位移 $0.5625$。解析解满足

$$
R_n=(1+G_{nn}k_n)q_n-0.5625=0,\qquad
J_{nn}=1.125,\qquad \partial_{k_n}R_n=G_{nn}q_n=0.0625 .
$$

在同一状态构造两次线性化，先读第一份刚度列，再通过原视图把输入柔度改成 0.5，最后读第二份。下表为 [CPU 测试](../tests/test_distributed_balance.py)与 [Warp 测试](../tests/test_warp_distributed.py)所针对的失配。单点对照使用 Warp 的 CPU 设备。

| 核对量 | 直接复用只读原数组 | 固定柔度快照 |
|---|---:|---:|
| 重新代入方程的残差 | 0.1875 | 0 |
| 主机与 Warp 的法向切线 | 1.5 和 1.125 | 均为 1.125 |
| 先读与后读的刚度列 | 0.0625 和 0.25 | 均为 0.0625 |
| 单位法向伴随的负收缩 | −0.25 | −0.0625 |

恒定压缩没有相位离散误差或分支切换。另用非对称复柔度、开离与滑移并存的三点工况逐列核对主机和设备。快照的代价是普通只读输入也要在构造时复制一次，不增加每次线性化的柔度副本。

~~~bash
python -m unittest tests.test_distributed_balance tests.test_warp_distributed tests.test_shroud_peaks
~~~

### 扫频时能否复用输入数组？

可以复用调用者的工作数组。每次构造 `JenkinsBalance` 或 `WarpJenkinsBalance` 时，模型固定当次的柔度、自由响应和面积份额。后续频点要构造新模型。原地修改传入数组不会改变旧模型，模型内部的 `eq.free` 和 `eq.area` 以只读数组提供。相同工况的其他模式可直接复用这三份快照。

取两个完全闭合的点，法向位移都是 0.5，刚度和预载均为 1，摩擦系数为 0。面积份额为 $(1/4,3/4)$，法向柔度为 $I/8$。静态增量反力为 $(1/8,3/8)$，对应的自由位移为 $(0.515625,0.546875)$。保留直流及一阶，动态项均为零。每次试验都从同一个零残差平衡重新开始，在建立模型后只改一组输入。

| 调用者对数组的操作 | 借用外部数组时旧模型的最大绝对残差 | 快照下旧模型的最大绝对残差 | 用新输入重建后在原位移处的最大绝对残差 |
|---|---:|---:|---:|
| 第一点的自由位移增加 0.125 | 0.125 | 0 | 0.125 |
| 交换两点面积 | 0.03125 | 0 | 0.03125 |

面积交换后，法向刚度偏导列的两个分量也会交换。旧模型在原工况下应保留 $(1/64,3/64)$。这是静态闭合区的解析检查，不涉及时间离散和跳支。对于 384 点三阶模型，固定复双精度自由响应和双精度面积共需 75 KiB，构造同工况其他模式时可共享。用以下测试同时核对输入复用、重新构造和设备端重放。

~~~bash
python -m unittest tests.test_distributed_balance tests.test_warp_distributed
~~~

### 预载很大时，零残差是否可信？

每个接触点的有效预载为 $P_j=P+\Delta P_j$。令 $u_j$ 表示法向增量位移，正值表示压缩。面积加权前的反力增量为

$$
 f_j(\theta)=\max(0,P_j+k_n u_j(\theta))-P_j .
$$

整周闭合时直接取 $k_n u_j$ 的傅里叶系数。此时若先加再减预载，直流的小增量可能完全消失，解析切线却仍为 $k_n$。有开离区间时，对闭合弧内的绝对力积分，再从直流扣一次 $P_j$。完全分离时直流为 $-P_j$。接触面积在最后乘一次。法向接触判定与摩擦上限仍使用绝对法向力。

单点、单位面积、$k_n=1$、静柔度 $G=100$、无振荡，真实残差为 $R=101u-g$。用默认阈值 $10^{-10}$ 同时检查直接重放和带切线的 Newton。以下误差均由单点方程独立复算。

| 预载、自由位移与初值 | 先加减预载 | 保留闭合增量 |
|---|---|---|
| $10^6$，$g=u_0=5\times10^{-11}$ | 报告零残差并接受，实际残差为 $5\times10^{-9}$ | 拒绝原点，校正一次后 $u=4.95049505\times10^{-13}$，残差低于 $7\times10^{-27}$ |
| $10^5$，$g=30.3$，$u_0=0.3$ | 误报残差约 $2.91\times10^{-10}$，找不到下降步 | 直接接受正确解，残差低于 $4\times10^{-15}$ |

~~~python
import numpy as np
from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import JenkinsBalance
from nhp.harmonic.jenkins import phasors

G, free = np.zeros((2, 3, 3)), np.zeros((2, 3))
G[0, 0, 0], free[0, 0] = 100., 5e-11
q = np.zeros((1, 3, 3))
q[0, 0, 0] = free[0, 0]
eq = JenkinsBalance(G, free, [1.], Law(1., 1., 1e6, .3, 32))
assert eq.residual(q)[0, 0, 0] > 1e-10
orbit, lin = eq.newton(phasors(q), limit=1, with_tangent=True)
assert abs(101 * orbit.displacement[0, 0, 0] - free[0, 0]) < 1e-24
~~~

偏置必须先和名义预载合并。取 $P=2^{54}$，构造 $P_j=(0,4,6)$，位移直流 $(0.5,-4,-7)$，一阶余弦幅值 $(0.1,1,0.1)$。三点应依次整周闭合、开离半周、整周分离。中间点的正半波均值为 $1/\pi$。原次序将三点都判为半周开离。改后在一阶和三阶检查开离比例、增量反力与预载导数 $(0,-1/2,-1)$。这是放大舍入风险的构造工况。

显式指定有限差分回退且有逐点偏置时，按有效预载分批，让差分步施加在增量上，最后恢复原点序。不同预载很多时会增加调用次数。真实接触擦边或预载偏差在输入前已舍去时，仍需检查输入精度和接触分支。可运行 `python -m unittest tests.test_distributed_balance tests.test_warp_distributed`。

## 4　可直接运行的例子

一个接头，两阶谐波，外力只激励基波。以下示范面平均轴向相对位移的模。叶冠 EO4 中两侧反相，单叶轴向振幅还需除二。

~~~python
import numpy as np
from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import pairs

g = np.tile(0.1 * np.eye(3), (3, 1, 1))
free = np.zeros((3, 3), complex)
free[1] = [0.2, 1.8, -1.1j]
eq = JenkinsBalance(g, free, [1.0], Law(1.1, 0.7, 0.85, 0.46, 64), grid=PhaseGrid(2))
orbit = eq.newton()
q = pairs(orbit.displacement.reshape(3, 3))
lin = eq.linearize(q)
a, b = q[0, 2, 1:3]
grad = np.zeros_like(q)
grad[0, 2, 1:3] = np.array([a, b]) / np.hypot(a, b)
adj = lin.solve(grad, transpose=True)
local = lin.contributions(eq.reaction_dual(adj))
for name, r in lin.partials.items():
    direct = np.vdot(grad, lin.solve(-r))
    np.testing.assert_allclose(local[name].sum(), -np.vdot(adj, r), atol=1e-11)
    print(name, direct, local[name].sum())
~~~

`eq.solve()` 沿用 Anderson 混合。`eq.newton()` 使用同一个全粘预测或外部给定的相量，做有回溯的 Newton–GMRES 校正。局部历史不闭合的试步不能接受。收敛时仍验未缩放的位移残差。任一方法都可能失败，不能据此断言无解。带步长的显式差分回退只用于诊断，默认遇到模糊切线会报告异常。

~~~bash
python -m unittest tests.test_distributed_balance tests.test_jenkins_tangent
~~~

测试包含非对称复柔度、转置内积、正反方向求解、四种参数的独立重求、错误时间原点、零参考幅值与错误的线性求解返回值。


## 迭代不收敛，应该先换网格吗？

选取[叶冠分区算例](../papers/2020_blade_root_joint/README.md)的同一组输入。固定 3 N、基频一阶加直流、64 相位，在 13 个频点分别用 1、4、16 个分区。两个方法从同一个全粘预测 $q^{(0)}$ 出发。令 $r=q+GF(q)-q_\text{free}$，比较以下做法。

- Anderson 以上限 75 次、混合系数 1 和最近的残差差分最小化下一次更新，要求 $\|r\|_\infty<10^{-9}$ µm。
- Newton 解 $(I+G F_q)\Delta q=-r$，最多 16 次更新，回溯要求残差二范数下降，最终要求 $\|r\|_\infty\le10^{-10}$ µm。两者都只用原来 64 个相位。

| 频率 Hz | 分区 | Anderson | Newton | 通过的轴向基幅 µm |
|---:|---:|---|---|---:|
| 2805 | 16 | 末残差 0.547 µm | 12 步 | 7.128887159 |
| 2810 | 4 | 47 次 | 10 步 | 7.127547344 |
| 2830 | 1 | 38 次 | 回溯无下降 | 6.888716130 |
| 2860 | 4 | 末残差 $3.68\times10^{-5}$ µm | 7 步 | 6.275231598 |

这里 Anderson 次数含最后一次残差检查，Newton 计实际更新。Windows 单线程实测两法各通过 37、38 个工况，共同收敛的 36 点最大轴向幅值差为 $3.97\times10^{-10}$ µm 以内。两法失败位置互补。扫频脚本先做 Anderson，仅在超出迭代预算时从头用 Newton，39 个点都通过了有限元回代和能量核验。局部历史闭合失败或回代不合格仍会报错。这个顺序没有普适收敛保证，遇到折返要[续接解支并追踪切线](shroud_branches.md)。

**舍入对迭代轨迹的影响与时间离散误差可以分开。** 在 2810 Hz 四分区，令初值为 $(1+\epsilon)q^{(0)}$，取零以及 $\pm 10^k$，$k=-15,-13,\ldots,-3$。Anderson 在 $\epsilon=10^{-11}$ 时达到预算上限，混合系数降到 0.5 后另有三个扰动失败。Newton 在这 15 个初值均能收敛。病态的历史最小二乘、接触状态切换和浮点舍入都可能改变迭代路径，具体失败点依赖数值环境。这组对照没有单独判定是哪一种因素。

再只改变采样数。Newton 在 64、128、256、512 和 1024 相位得到 7.12754734、7.12290827、7.12240517、7.12242127 和 7.12236219 µm。收敛到离散方程的根以后，64 和 1024 相位的幅值仍差约 5.19 nm。原先的重试会把相位数翻倍，这样同一条曲线混入了不同的离散误差。

~~~bash
python -m papers.2020_blade_root_joint.fem
python -m unittest tests.test_petrov_contacts -v
~~~

要逐个独立测两种迭代，先按[网格准备说明](disk_refinement.md)获取输入，然后运行以下片段。失败点应与计算环境一并保留。

~~~python
from importlib import import_module
from nhp.forces.jenkins import Law

case = import_module("papers.2020_blade_root_joint.fem")
law = Law(0.22, 0.10, 3, 0.30, 64)
for hz in [2750, 2760, 2770, 2780, 2790, 2795, 2800, 2805, 2810, 2820, 2830, 2840, 2860]:
    terms, area = case.distributed.maps(hz, 1)
    for labels in case.groups():
        reduced, weights = case.aggregate(terms, area, labels)
        for newton in (False, True):
            try:
                row, *_ = case.distributed.solve(reduced, weights, law, newton=newton)
                print(hz, len(weights), newton, row["axial_um"], row["jump_error_um"])
            except (RuntimeError, ArithmeticError) as error:
                print(hz, len(weights), newton, error)
~~~
