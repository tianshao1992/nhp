# 重接触时摩擦圆缩成一点，切力方向从哪里开始？

[连续开闭参考](../nhp/forces/jenkins_open.py) · [全周期贴合推导](jenkins_reference.md) · [单切向事件算法](../nhp/forces/analytic/friction.py) · [独立检验](../tests/test_jenkins_open.py)

一个接触点离开后，切向记忆随之重置。再次接触时切力 $T=0$，摩擦半径 $R=0$，直接代入滑移角方程会出现 $0/0$。初始状态可以由**切向试算力和摩擦半径各自增长多快**确定。对原网格 2800 Hz 的叶冠算例，分离节点两端的速率比 $\|E'\|/|R'|$ 约在 15.34 至 38.77 之间。这里所有重接节点都立即滑移。

## 1. 重接瞬间的渐近条件

采用法向弹性接触和双切向 Jenkins 模型。输入的三行系数为 $(k_n x_n,k_t x_1,k_t x_2)$，单位 N，实 Fourier 基为 $B(\theta)$。压缩为正，定义

$$
N=P+Bq_n,\qquad R=\mu\max(N,0),\qquad
E=(Bq_1,Bq_2)^\mathsf T.
$$

仅在 $N>0$ 的闭合弧 $[a,b]$ 计算切向力。若弧跨过 $2\pi$，先拼接再积分。同一周期的不同闭合弧各自从 $T(a)=0$ 开始。全周期贴合点复用[周期射击](jenkins_reference.md)。返回的法向力已扣除静态预载。该模型不含瞬时冲量、恢复系数或有限滑动几何。

令 $s=\theta-a$，$r=R'(a)>0$，$v=E'(a)$，$\nu=\|v\|$。撇号表示对相位的导数。由 $R=rs+O(s^2)$ 和 $E-E(a)=vs+O(s^2)$ 可得

- $\nu<r$ 时先粘着，偏置 $c=-E(a)$，直到 $\|E+c\|=R$ 向外穿越。
- $\nu>r$ 时立即滑移，方向 $u_0=v/\nu$，滑移率 $\lambda(a)=\nu-r$。
- $\nu=r$ 时一阶展开不能区分，当前参考显式报错。零摩擦系数单独返回零切力。

在滑移弧内 $T=Ru$，其中 $u=(\cos\phi,\sin\phi)^\mathsf T$。由 $T'=E'-\lambda u$ 得

$$
\phi'=\frac{u_\perp^\mathsf T E'}{R},\qquad
\lambda=u^\mathsf T E'-R',\qquad
u_\perp=(-\sin\phi,\cos\phi)^\mathsf T .
$$

把 $\phi=\phi_0+\gamma s+O(s^2)$ 代入，分子的一阶项为 $(u_{0\perp}^\mathsf T E''(a)-\nu\gamma)s$，因此

$$
\gamma=\frac{u_{0\perp}^\mathsf T E''(a)}{\nu+r}.
$$

代码用 $u_0$ 建立局部坐标，在 $a+\varepsilon$ 取相对转角 $\gamma\varepsilon$。这样可以从零半径处的运动直接确定初始方向，无需人为指定前一周期的摩擦记忆。

## 2. 脱离前把相位换成对数坐标

令 $L=b-a$。对滑移段引入

$$
z=\log\frac{\theta-a}{b-\theta},\qquad
\theta=a+\frac{L}{1+e^{-z}},\qquad
J=\frac{d\theta}{dz}=\frac{(\theta-a)(b-\theta)}{L}.
$$

新的角度方程为 $d\phi/dz=(J/R)u_\perp^\mathsf T E'$。对于法向简单零点，$J/R$ 在两端的极限分别为 $1/R'(a)$ 和 $-1/R'(b)$。实现用离当前点较近的零点作基准，以复指数增量 expm1 计算 $R(\theta)-R(a)$ 或 $R(\theta)-R(b)$，避免相近大数相减。投影时同步乘回 $J$，否则会把靠近端点的相位过度计权。

取 $\varepsilon=0.04\sqrt{\mathrm{rtol}}\,L/H$。若某段滑移延续到脱离，只积分至 $b-\varepsilon$。因为 $\|T\|\le R$，每个被截去的小端段对任一实 Fourier 系数的贡献不超过

$$
\frac{1}{\pi}\int_0^\varepsilon M s\,ds
=\frac{M\varepsilon^2}{2\pi},\qquad M=\max_{[a,b]}|R'|.
$$

该界只控制省略的积分。重接方向的展开误差、ODE 误差和事件定位仍要独立加密。切力的极限为零，不需要把脱离时的角度延拓到下一条闭合弧。

滑移率 $\lambda$ 从正向负穿越时，转回固定偏置粘着。粘着区间用 Fourier 区间矩，滑移区间用自适应 ODE 稠密输出和逐步 12 点 Gauss 积分。法向力单独用区间矩，极短弧沿用中心展开。例如 $N=\cos\theta-\cos(10^{-5})$，直接相减得到法向直流相对误差约 $5.1\times10^{-6}$，中心展开约 $1.1\times10^{-13}$。

### 对数变换以后仍会有刚性

角度方程右端对转角的导数为 $-(J/R)u^\mathsf T E'$。重接处它趋于 $-\nu/r$。默认用 DOP853，若任一端的 $\|E'\|/|R'|$ 大于 100，则改用带上述标量导数的隐式 Radau。100 是本实现的切换经验值。

在下一节 $n=1,k=2,\ell=300$ 的强滑移检验中，只切换积分器。保持 rtol 为 $10^{-10}$、panels 为 64，测一条闭合弧的切力积分。预热一次再测五次，DOP853 中位时间 2.39 s（2.26 至 3.10 s），Radau 为 0.511 s（0.440 至 0.531 s）。两者对已知解最大差分别为 $5.72\times10^{-14}$、$9.85\times10^{-14}$ N 以内。环境为 Windows、Core Ultra 9 290HX Plus、Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1，BLAS 与 OpenMP 单线程，低优先级进程。此计时不含有限元和整条频响曲线。

## 3. 用已知的曲线反推输入

令摩擦系数为 1。选择正整数 $n,k$ 及常数 $\ell>0$，给定

$$
N=\sin(n\theta),\quad
u=(\cos k\theta,\sin k\theta)^\mathsf T,\quad
E=Nu-\frac{\ell}{k}u_\perp.
$$

在每条 $N>0$ 的弧上，取 $T=Nu$，则 $c=T-E=(\ell/k)u_\perp$ 且 $c'=-\ell u$，恰好满足整弧滑移方程。在 $N\le0$ 时取 $T=0$。法向与两切向的目标轨道完全给定，可直接用独立的向量求积得到 Fourier 系数。特别地，脱离点有 $E'(b)=(\ell-n)u(b)$。当 $\ell<n$，直接把方向设为 $E'(b)/\|E'(b)\|$ 会把脱离前的切力方向反过来。

对 $(n,k)=(1,2),(2,1),(3,4)$ 和 $\ell=0.01,0.5,2.3,5$ 的 12 个组合，连续参考与独立求积的最大系数差小于 $2.4\times10^{-13}$ N。另以 $N=\cos\theta$、$\mu=0.5$、单方向 $E_1=\sin\theta,\cos\theta,0.2\cos\theta,0.2\cos\theta+0.15\sin\theta$ 分别检验，和现有单切向事件解析结果的最大差小于 $3\times10^{-14}$ N。包含先粘后滑、立即滑移和整弧粘着三种情形。

## 4. 叶冠从全部节点分离过到全程贴合

使用[原始 H8 扇区与 16 对节点](shroud_patches.md)，EO4、2800 Hz、H3，$k_n=0.22$ N/µm、$k_t=0.10$ N/µm、$\mu=0.30$。以直接柔度、默认相位和 128 个间隔求三个独立的平衡解，随后各自固定复位移。持续贴合按整周期计步，发生分离按每条闭合弧计步。每个预载下 16 对节点都曾滑移。

| 预载 N | 曾分离点数 | 最大分离时间占比 | 轴向基幅 µm | 128 步功 µJ | 连续参考功 µJ |
|---:|---:|---:|---:|---:|---:|
| 0.080 | 16 | 26.51% | 4.0172464 | 0.73692692 | 0.73676885 |
| 0.105 | 4 | 11.70% | 4.0283706 | 0.95034359 | 0.95039413 |
| 0.120 | 0 | 0 | 4.0364988 | 1.08652697 | 1.08656741 |

“16 对都曾分离”不意味着全部节点在同一时刻脱离。只看全局振幅随预载平滑变化，也很难判断接触状态已经改变。下表给出离散投影与连续参考的最大局部力系数差，单位 µN，按乘面积份额之前的量比较。

| 预载 N | 返回 32 | 返回 128 | 返回 512 | 返回 4096 | 弦积分 4096 |
|---:|---:|---:|---:|---:|---:|
| 0.080 | 492.48 | 41.982 | 2.760 | 0.187 | 0.045 |
| 0.105 | 837.32 | 38.704 | 4.089 | 0.263 | 0.052 |
| 0.120 | 403.73 | 23.286 | 2.792 | 0.286 | 0.058 |

将参考积分 rtol 从 $10^{-10}$ 收紧至 $10^{-12}$，panels 从 64 提到 192，以上三组的参考系数最大差分别小于 $6.59\times10^{-14}$、$4.60\times10^{-14}$、$4.12\times10^{-14}$ N。这里核验固定轨道上的力，没有用连续方法重新求解整盘平衡。

## 5. 复算和失败边界

按[文献索引](../papers/README.md)准备公开 H8 网格后，可直接运行以下代码。无网格时仍可运行解析和合成检验。

~~~python
from math import tau
import numpy as np
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_open import reference
from nhp.harmonic.jenkins import pairs, phasors
from papers.shroud import sectors, surface

frames, area, face = sectors(1)
maps = [frames[h % 2].direct(tau * 2800 * h) for h in range(4)]
model = surface(face, area, 0)
for P in (0.08, 0.105, 0.12):
    law = Law(0.22, 0.10, P, 0.30, 128)
    orbit = model.solve(maps, law)
    x = orbit.displacement
    q = pairs(x.reshape(4, -1)) * np.array([law.kn, law.kt, law.kt])[:, None]
    f, opened, slipped, defect = reference(q, law)
    reaction = phasors(f * area[:, None, None])
    product = reaction[:, :, 1:] * x[:, :, 1:].conj()
    work = np.pi * np.arange(4) @ product.imag.sum(axis=(1, 2))
    print(P, sum(opened > 0), sum(slipped), orbit.work.sum(), work)
~~~

打开区间会重置摩擦历史，因此这些点的 defect 按定义为零。它不能衡量端点截断、积分误差或漏检事件。法向擦边、重接速率相等、切换无法分辨时均显式报错。有限检查点仍无法严格排除极窄的多次切换。接近这些边界时，应联合检查相位平移、时间加密及独立事件解。

## 刚度极大时，最后一段滑移有多短？

取 $R=r\cos\theta$、$E=a\sin\theta$，闭合弧 $[-\pi/2,\pi/2]$，且 $0<a<r$。重接触后切力为 $a(1+\sin\theta)$，直到首次等于 $R$。滑移段的长度、全周期切力平均值和它对 $a$ 的导数都有闭式解。

$$
\ell=2\arctan(a/r),\qquad
\bar T=\frac{a(\pi-\ell)}{2\pi},\qquad
\partial_a\bar T=\frac{\pi-\ell-\sin\ell}{2\pi}.
$$

取 $a=0.01$。旧版用整个法向力的尺度设定舍入余量，在 $r=10^{12}$ 时允许的偏差约 0.057，大于端点实际的 0.02，误判全粘。$r=10^6$ 时能看到越界，但入滑点落在末端截断区，程序拒绝。两者的原因不同。

1. 已知分离端点 $R(b)=0$，在该点只按切向系数的尺度检查越界。在端点附近通过 $\exp(ihb)\operatorname{expm1}(ih(\theta-b))$ 计算半径与零点的差。谐波系数不变，避免两个大数相减。
2. 若定位到入滑点 $\theta_s$，将末端截断宽度限制为 $\min(\epsilon,(b-\theta_s)/256)$。连续切线的尾项使用实际积分终点。角度积分和半角向量传递使用相同的端点。
3. 若事件间距已不大于分离相位附近八个浮点间距，拒绝该弧，保留失败原因。这个保护条件没有给出误差上界，仍需用独立解复核。

本机双精度结果如下。前三个成功工况中，切力平均值与解析解相差小于 $10^{-14}$，导数相差小于 $10^{-12}$。两条积分路径共享事件定位，解析解另行检查定位误差。

| $r$ | 理论滑移宽度 rad | 新算法 |
|---:|---:|---|
| $10^6$ | 约 2e−8 | 检出滑移 |
| $10^9$ | 约 2e−11 | 检出滑移 |
| $10^{12}$ | 约 2e−14 | 检出滑移，宽度约 1.9984e−14 |
| $10^{15}$ | 约 2e−17 | 拒绝，时刻不可分辨 |

见[解析端点测试](../tests/test_jenkins_open_tangent.py)和[双接触点刚度扫描](mixed_reaction.md)。

~~~bash
python -m unittest tests.test_jenkins_open tests.test_jenkins_reference
~~~
