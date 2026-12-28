# 双切向接触的雅可比为什么要跟随摩擦历史？

[局部投影](../nhp/forces/jenkins.py) · [解析切线](../nhp/forces/jenkins_tangent.py) · [回归测试](../tests/test_jenkins_tangent.py) · [叶冠分区与时间加密](shroud_patches.md)

在公开八叶盘的 EO4 替代模型上，固定一条振动轨道，考察预载 $P$ 增大时摩擦功 $W$ 怎么变。参考工况为原始 H8 网格、逐节点的 16 对接头、2800 Hz、$P=4.92$ N、H3，每周期 128 步求得位移。**锁定这组位移**，随后只改变切向返回步数。

| 每周期步数 | 滑移点数 | $W$，nJ | $\partial W/\partial P$，µJ/N |
|---:|---:|---:|---:|
| 64 | 0 | 约 0 | 0 |
| 128 | 2 | 1.47660 | −0.98294 |
| 512 | 2 | 2.12750 | −0.98371 |
| 2048 | 2 | 2.16196 | −0.98358 |
| 16384 | 2 | 2.16523 | −0.98356 |

64 步漏掉短滑移，解析求导也会得到零耗能斜率。128 步已经接近细网格斜率，但摩擦功仍偏低约 32%。两者要分别验收。这里固定了 128 步的位移，在[分区研究](shroud_patches.md)中则每次加密都重求平衡，因此两张表的细网格摩擦功有小幅差异。这里研究的是局部偏导，沿平衡解支还要加入位移变化的贡献。

## 1. 一个接触点只保留一个小矩阵

每行实 Fourier 系数按 $[a_0,a_1,b_1,\ldots,a_H,b_H]$ 排列，长度 $w=1+2H$。先把位移乘刚度，得到法向和两切向的试算力系数 $q=(k_n x_n,k_t x_1,k_t x_2)$，单位 N。以 $B(\theta)$ 表示一行实基函数，定义

$$
N=P+Bq_n,\qquad E=(Bq_1,Bq_2)^\mathsf T,\qquad
R=\mu\max(N,0).
$$

输出为相对于预载的增量力。每个接触点独立求 $J=\partial F/\partial q$，形状 $3w\times3w$。法向常值列的单位向量为 $e_0$，故

$$
F_P=J e_0-e_0,\qquad
\frac{\partial (a_i F_i)}{\partial x_i}
=a_i J_i\,[\operatorname{diag}(k_n,k_t,k_t)\otimes I_w].
$$

$a_i$ 是接触面积份额。预载先加到法向直流项，再从输出扣除，这解释了 $-e_0$。面积与刚度均由调用方乘入。若平衡式写为 $x+G\,a F(x,P)-g=0$，固定激振、频率与结构矩阵，解 $(I+G\,a F_x)x_P=-G\,a F_P$ 才是总响应灵敏度，所有矩阵须先转到同一实系数排列。

## 2. 循环末尾的历史也必须求导

当前步先试算 $v_j=T_{j-1}+E_j-E_{j-1}$，再投影到同一个摩擦圆盘。令 $r_j=\|v_j\|$。粘着时 $A_j=I,u_j=0$，严格滑移时

$$
u_j=v_j/r_j,\qquad A_j=(R_j/r_j)(I-u_j u_j^\mathsf T),\qquad
dT_j=A_j(dT_{j-1}+dE_j-dE_{j-1})+u_j\,dR_j.
$$

**持续接触且有滑移。** 沿周期多传播两列初始切力单位向量。末端满足 $dT_\mathrm{end}=Q\,dT_\mathrm{init}+D$，闭合条件给出

$$
(I_2-Q)dT_\mathrm{init}=D.
$$

只需一次二阶矩阵多右端求解。随后把初始变化传回每一相位，投影得到切向力系数的导数。求导对象是已闭合的离散历史，原有周期闭合迭代本身仍需先成功。

**全粘。** 此时初值可能不唯一。沿用原程序的最小偏置准则，把零点投影到 $\|E_j+c\|\le R_j$ 的圆盘交集。严格可行时 $c=0$。若一个圆盘起约束作用，$c=R_j E_j/\|E_j\|-E_j$，直接求导。若两个圆盘相交，取 $u_j=(E_j+c)/R_j$，解两行 $u_j^\mathsf T dc=dR_j-u_j^\mathsf T dE_j$，检查交角与乘子。修正只进入两切向的直流行。

### 不随初值求导会差多少？

用 $E=\rho(\cos\theta,\sin\theta)$、$\rho=1.2$ N、$R=1$ N 校核。离散稳态切力为 $T=(\cos(\theta+\phi),\sin(\theta+\phi))$ N。令返回前后两个向量平行，在 $m$ 等步网格上解得

$$
x=\cos(\pi/m)/\rho,\qquad
\phi=\arccos x-\pi/m,\qquad \phi_\rho=x/(\rho\sqrt{1-x^2}).
$$

表中误差是两切向基波四项对 $\rho$ 的导数相对上述离散解的最大绝对差。对照组复用未扰动轨道的初始滑块偏置，改变 $\rho$ 后只算一圈，中心差分步长 $10^{-6}$ N。

| $m$ | 冻结初始偏置 | 隐式周期闭合 | 离散相位 $\phi$，rad |
|---:|---:|---:|---:|
| 16 | 0.414 | $2.6\times10^{-14}$ | 0.41770 |
| 128 | 0.391 | $1.6\times10^{-13}$ 以内 | 0.56160 |

增加采样数不会补回遗漏的初值导数。连续极限相位为 $\arccos(1/1.2)=0.58569$ rad，离散切线一致性和连续轨道精度须分开看。

### 小切力也要检查摩擦圆和闭合误差

取 $k_n=k_t=s$、$P=2s$、$\mu=1/2$，两切向位移为 $2(\cos\theta,\sin\theta)$，法向增量为零。半径 $R=s$。四步返回的稳态只有基频，令 $a=(\sqrt7+1)/4$、$b=(\sqrt7-1)/4$，则

$$
T/s=(a\cos\theta-b\sin\theta,\; b\cos\theta+a\sin\theta),
\qquad W/s=4\pi b.
$$

取单点权重 1、静态和基波柔度均为 $I/s$。给定位移在自由响应 $[(0,-1,0),(0,4,-4i)]$ 下本应有非零平衡残差。用以牛顿为单位的固定容差判定圆盘交集时，小力会被误判为全粘。下表取 $s=10^{-12}$，逐个检查四个相位上的切力长度和增量平衡式 $x+GF-g$。

| 量 | 固定绝对阈值 | 分点缩放 | 四步解析值 |
|---|---:|---:|---:|
| 最大切力与摩擦半径之比 | 3 | 1 | 1 |
| 每周期耗能除以 $s$ | 0 | 5.170280 | $4\pi b$ |
| 最大平衡残差 | 0，错误接受 | 1.088562，拒绝 | $2-a$ |

对 `method="return"`，取每个点或闭合弧上最大切向试算分量绝对值和最大摩擦半径中的较大值。小于 1 N 且非零时，将两者同除以该值，求得切力、偏置和周期缺陷后再乘回。更大尺度保留原有 $10^{-10}$ N 闭合上限。圆盘投影正齐次，光滑分支上输入与输出的比例在导数中抵消。法向擦边独立按法向系数判断。缩放多一次幅值归约，小力还需临时数组。CPU 和 Warp 共用这一步。连续积分与弦段法不适用此项结论。

再按上式精确切力构造 $g=x+GF$，用 $0.9x$ 起步，三步牛顿校正后的位移最大绝对误差低于 $8\times10^{-14}$。这验证了指定离散支。连续相位要随步数另行检查。以下测试还核对了 32 步的相位与导数、开离和重接、同批不同尺度以及法向擦边拒绝路径。

~~~bash
python -m unittest tests.test_jenkins_tangent tests.test_distributed_balance tests.test_warp_periodic
~~~

## 3. 分离时重置历史，同时移动积分点

每条闭合弧 $[a,b]$ 两端都有 $T=dT=0$。跨零相位的两段要拼成一条弧。若法向零点简单，令 $s_j=j/m$，则

$$
da=-\frac{B(a)dq_n+dP}{N'(a)},\qquad
db=-\frac{B(b)dq_n+dP}{N'(b)},\qquad
d\theta_j=(1-s_j)da+s_j db .
$$

在固定相位的直接导数之外，还要加 $E'(\theta_j)d\theta_j$ 与 $N'(\theta_j)d\theta_j$。法向力的区间矩导数直接等于区间矩，因为两端 $N=0$。H 大于 1 时，切向的 $S=E-E(a)$ 用精确区间矩，剩余量 $C=T-S$ 用梯形公式。对 $S$ 积分要计入上限项 $B(b)^\mathsf T S(b)^\mathsf T db$ 及 Fourier 权重。对剩余量逐项微分

$$
d[(b-a)B_j^\mathsf T C_j^\mathsf T]
=(b-a)\big[B_j^\mathsf T dC_j^\mathsf T+
B_j'{}^\mathsf T C_j^\mathsf T d\theta_j\big]
+B_j^\mathsf T C_j^\mathsf T(db-da).
$$

H1 沿用原来的直接切力求积。H1 的特殊全粘精确积分可能在横向扰动后切换规则，按临界状态处理。

## 4. 用中心差分验证时要检查两侧的滑移状态

原网格、2800 Hz、$P=0.08$ N、H7、128 步，第 8 对节点的闭合弧第 60 步，$r_j-R_j=-3.63\times10^{-7}$ N。扰动法向 $\sin(3\theta)$ 系数，观察轴向 $\cos\theta$ 系数。解析导数为 0.131450761。

| 扰动幅度 N | 两侧第 60 步 | 中心差分 | 绝对差 |
|---:|---|---:|---:|
| $10^{-5}$ | 一粘一滑 | 0.096440739 | 0.0350 |
| $10^{-6}$ | 一粘一滑 | 0.124004322 | 0.00745 |
| $10^{-7}$ | 均粘 | 0.131450758 | $2.53\times10^{-9}$ |
| $10^{-9}$ | 均粘 | 0.131450684 | $7.69\times10^{-8}$ |

步长过大跨过状态边界，步长过小又出现浮点相消。默认在擦边、返回映射切换、退化约束、周期矩阵近奇异或弦积分模式下抛出 TangentError。只有显式传入 fallback=1e-6 才对这些接触点用给定步长的中心差分并警告。所得割线不能证明经典导数存在。未闭合的历史始终报错。

## 5. 计算量与复算

同一台 Windows 机器，Core Ultra 9 290HX Plus，Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1，BLAS 与 OpenMP 各限制为单线程，低优先级进程。用原网格 16 点、2800 Hz、128 步，固定各自已经求得的平衡轨道。每种方法预热一次，轮换顺序运行五次，记录局部力和全部导数的毫秒中位数及最小至最大值。差分组每列同时扰动全部独立点，含基准力共 $1+6w$ 次投影，H3 用 $10^{-6}$ N，H7 用 $10^{-7}$ N。

| H，P/N | 原投影差分 ms | 批量投影差分 ms | 批量解析 ms | 与原差分最大绝对差 |
|---|---:|---:|---:|---:|
| 3，0.105 | 762 (684–893) | 442 (397–455) | 16.7 (14.7–17.3) | $9.3\times10^{-10}$ |
| 3，3 | 403 (393–507) | 404 (389–420) | 13.0 (12.8–14.3) | $1.1\times10^{-8}$ |
| 3，4.92 | 580 (575–607) | 590 (573–637) | 16.2 (15.4–17.6) | $5.6\times10^{-8}$ |
| 7，0.08 | 3998 (3553–4675) | 1372 (1278–1428) | 29.8 (26.4–43.1) | $8.3\times10^{-9}$ |

名义力最大差低于 $6\times10^{-16}$ N。无分离时，单纯批量投影几乎没有收益。解析切线比已批量化的中心差分快约 26 至 46 倍。计时未含有限元分解、全局非线性求解及分支校正。

临时数组按点或闭合弧分批，批量上限取 $\max(1,\lfloor2^{18}/(mw)\rfloor)$，闭合弧使用 $m+1$。另测 256 个相同的圆形轨道、H9、1024 步。法向恒为 1 N 和法向 $1.7\cos\theta+0.2\sin\theta$ N 两种情况下，单次调用的 tracemalloc 峰值约为 74.3 和 69.5 MiB，逐点结果与单点调用相同。该口径只统计被追踪分配，不含完整进程及有限元矩阵。

执行下段代码前按[文献索引](../papers/README.md)准备 H8 网格。将 H 和 P 改为表中数值即可复算对应工况。

~~~python
from math import tau
import numpy as np
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_tangent import project_and_tangent, preload_derivative
from nhp.harmonic.jenkins import pairs, phasors
from papers.shroud import sectors, surface

H, P = 3, 4.92
sectors_h, area, face = sectors(1)
maps = [sectors_h[h % 2].direct(tau * 2800 * h) for h in range(H + 1)]
law = Law(0.22, 0.10, P, 0.30, samples=128)
orbit = surface(face, area, 0).solve(maps, law)
x = orbit.displacement
q = pairs(x.reshape(H + 1, -1)) * np.array([law.kn, law.kt, law.kt])[:, None]
F, opened, slipped, defect, J = project_and_tangent(q, law)
Fp = preload_derivative(J)
product = phasors(Fp * area[:, None, None])[:, :, 1:] * x[:, :, 1:].conj()
print(np.pi * np.arange(H + 1) @ product.imag.sum(axis=(1, 2)))  # µJ/N
~~~

只需力时可用同模块的 project，只需导数时用 tangent。无网格时仍可复算圆轨道、粘着交集、跨周期多弧、旋转不变性及切换反例。

~~~bash
python -m unittest tests.test_jenkins_tangent tests.test_stick_violation
~~~
