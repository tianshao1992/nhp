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
for name, r in lin.partials.items():
    direct = np.vdot(grad, lin.solve(-r))
    print(name, direct, -np.vdot(adj, r))
~~~

`eq.solve()` 沿用 Anderson 混合。`eq.newton()` 使用同一个全粘预测或外部给定的相量，做有回溯的 Newton–GMRES 校正。局部历史不闭合的试步不能接受。收敛时仍验未缩放的位移残差。任一方法都可能失败，不能据此断言无解。带步长的显式差分回退只用于诊断，默认遇到模糊切线会报告异常。

~~~bash
python -m unittest tests.test_distributed_balance tests.test_jenkins_tangent
~~~

测试包含非对称复柔度、转置内积、正反方向求解、四种参数的独立重求、错误时间原点、零参考幅值与错误的线性求解返回值。
