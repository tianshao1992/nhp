# 一条频响曲线是怎样算出来的

[主页](../README.md) · [基本理论](theory.md) · [可执行实验](methods/README.md)

下面从定频解开始，依次解释接触力、Newton 校正、弧长延拓和峰值校正。Python 片段可在项目根目录的同一个解释器中顺序运行。这里固定 $H=3$，对应 [06 · 单侧间隙追峰](../demo/basics/06_gap_peaks.ipynb) 的谐波阶数。

## 1. 组装问题

```python
from nhp import Model, HarmonicLoad, HBConfig, HarmonicBalance, NewtonSolver
from nhp.forces import Gap

model = Model(K=40, C=0.4, M=1)
fl = HarmonicLoad((0,), sine=100)
fn = Gap((0,), g=10, k=10, integration="event")
problem = HarmonicBalance(model, fl, fn, HBConfig(harmonics=3, samples=512, derivatives="analytic"))
newton = NewtonSolver(problem, max_iter=24, max_err=1e-10)
aft = problem.aft
```

模型只保存物理矩阵。`HarmonicBalance` 负责生成动力刚度、绑定外载并选择投影器。切换到 `derivatives="ad"` 时，物理参数和积分方式保持不变。推广到多自由度只需把三个标量换成同形方阵，并修改激励和力元的自由度。输入的自由度从 0 开始编号。

## 2. 每次试算如何计算力和切线

给定 $q$，先提取活动自由度 $q_l=S q$，在局部计算力与切线，再装配到全局。

$$
F_N=S^\mathsf{T}F_l,\qquad
J=R_q=A+S^\mathsf{T}J_lS.
$$

采样法把 $q_l$ 重构为时程，算出每个相位点的力，用 Fourier 投影得到 $F_l$。对不含历史的标量力，若 $B$ 是重构矩阵、$P$ 是投影矩阵，则 $J_l=P\,\mathrm{diag}(f'(Bq_l))B$。摩擦力有历史，前一点的粘着偏置也会传给下一点。

[事件积分](../nhp/forces/auto/gap.py) 先按 $G_\theta=0$ 的候选相位分段，再在异号段内用 Brent 法解 $G=x-g=0$。段长为 $L=b-a$，段中点为 $m$，频率差为整数 $d$，使用

$$
\int_a^b e^{id\theta}\,d\theta
=L e^{idm}\operatorname{sinc}(dL/2),\qquad
\operatorname{sinc}(z)=\sin(z)/z.
$$

$d=0$ 时积分直接等于 $L$，很短的区间用级数避免相减丢失精度。摩擦还要找粘滑转换和分离时刻，[实验 05](methods/05_friction_events.ipynb) 展示偏置如何跨周期传递。

### 双侧限位能否在两个采样点之间发生？

可以。用 `from nhp.forces import DoubleGap` 导入力元。`DoubleGap((0,), g=0.4, k=6.7)` 保留原来的等距采样。换成 `DoubleGap((0,), g=0.4, k=6.7, integration="event")` 则在给定的 Fourier 位移上分别定位上、下限位，积分两个方向的闭合区间。诊断时程仍按指定样本输出，少数样本可能都看不到接触。

记 $P(x,g)$ 为 $\max(x-g,0)$ 的 Fourier 投影，$W$ 为对应闭合区间的位移切线。[双侧力](../nhp/forces/gap.py)及其[解析导数](../nhp/forces/analytic/gap.py)满足

$$
F=k[P(x,g)-P(-x,g)],\qquad
F_x=k[W(x,g)+W(-x,g)],\qquad
F_g=k[W(-x,g)-W(x,g)]e_0.
$$

$e_0$ 表示直流位移方向。下限位的位移反向使切线相加。刚度在取正部之后相乘，故 $k=0$ 时仍可对刚度求导。正则交点的一阶边界力为零，求切线的方向导数时则需保留边界移动。两侧使用相反的位移方向和相同的间隙增量。两种微分后端都支持事件积分。在零间隙、整条轨迹静止时，事件法按 $F=kx$ 保留位移切线。此点同时扰动间隙和位移可能不光滑。精确擦边的高阶导数可能不存在。

取 $x=A\cos(\theta-\pi/32)$，$A=1$、$g=\cos(0.03)$、$k=2$。接触半角 $\alpha=\arccos(g/A)$。沿位移相位方向的反力基波为 $2kA(\alpha-\sin\alpha\cos\alpha)/\pi$，对 $A$ 的导数为 $2k(\alpha+\sin\alpha\cos\alpha)/\pi$。

| 投影 | 样本数 | 反力基波 | 振幅导数 |
|---|---:|---:|---:|
| 采样 | 32 | 0 | 0 |
| 采样 | 64 | 0.000056246 | 0.125000 |
| 采样 | 4096 | 0.000022921 | 0.076149 |
| 事件 | 8 或 32 | 0.000022914 | 0.076371 |

事件法需要两组交点和区间矩。解析后端只在局部系数与参数完全一致时复用，不把样本数减少等同于求解加速。它能消除这里的漏采样，但不能补上截断阶外的响应。接触区间很短时还需独立检验交点、加密谐波并核对力与位移。运行 `python -m unittest tests.test_double_gap tests.test_analytic_derivatives` 复算上述现象、非零均值下的切线及双侧接触解。

### 刚刚碰到限位时，怎样算出非零反力？

对于只保留直流和基波的位移 $x=d+a\cos\theta+b\sin\theta$，令 $R=\operatorname{hypot}(a,b)$。单侧限位满足 $f=k\max(x-g,0)$，这里先取 $k>0$ 和 $d\le g$。若 $R>g-d$，接触发生在峰值两侧，半宽为 $\alpha$。对闭合弧积分得到

$$
\alpha=2\arcsin\sqrt{\frac{R-|d-g|}{2R}},\qquad
F_0=\frac{kR}{\pi}(\sin\alpha-\alpha\cos\alpha),\quad
(F_c,F_s)=\frac{k}{\pi}(\alpha-\sin\alpha\cos\alpha)(a,b).
$$

这两个括号在接触刚开始时分别约为 $\alpha^3/3$ 与 $2\alpha^3/3$。直接相减可能只剩舍入误差。还可能更早出错，例如用双精度的 $0.6,0.8$ 作两个系数，计算得到的 $R$ 舍入为 1，而这两个输入的精确平方和略大于 1。

[单谐波算法](../nhp/forces/gap_first.py)在 $|R-|d-g||\le 10^{-4}R$ 时，从原始浮点输入用有理数求 $a^2+b^2-(d-g)^2$，再除以 $R+|d-g|$。小于 0.25 rad 时用至十五次的奇次级数。近乎整周接触时由全周期投影减去短开弧的有符号积分。负刚度的单侧力按 $\max(k(x-g),0)$ 反转活动侧。双侧力仍按上面的两个正部作差。

取 $d=b=0,\ a=k=1,\ g=1-2^{-53}$。参考由上式高精度计算。下表对比通用求根积分与单谐波公式。

| 路径 | $F_c$ | $\partial F_0/\partial d$ |
|---|---:|---:|
| 原解析 | 6.97367 × 10⁻²⁵ | 4.42046 × 10⁻⁹ |
| 原自动微分 | 0 | 6.94424 × 10⁻⁹ |
| 两种后端采用闭式公式 | 7.02133 × 10⁻²⁵ | 4.74319 × 10⁻⁹ |
| 参考 | 7.02133 × 10⁻²⁵ | 4.74319 × 10⁻⁹ |

位移切线等于活动弧上的基函数乘积积分。两个端点的移动在切线的方向导数中都带有 $1/(R\sin\alpha)$ 因子。[自动微分](../nhp/forces/auto/gap.py)对正则分支保留穿透量的一阶和二阶变化，只修正前向舍入值。小弧使用有理数判号会增加标量开销，同时省去了多项式求根。该路径只用于事件法且最高阶为 1，常值状态按活动侧单独处理。多谐波在基波占优且接触或开离极短时，改用[极值附近的短弧积分](short_arc.md)。其余情况使用通用求根。输入已丢失的精度无法恢复，接触宽度可能小于两个可表示相位的间距，诊断端点和积分精度须分开看。擦边点不保证二阶可导。

运行 `python -m unittest tests.test_gap_first_harmonic tests.test_analytic_derivatives` 复核正反向刚度、周期边界、近整周接触、参数导数及精确相切。

**把交点接入自动微分**　设数值求根已经得到 $\theta_*$，且 $G_\theta\ne0$。在摩擦实现的 `_implicit_phase` 中，下面的伪代码使数值根保持不变，同时让导数沿着 $G=0$ 变化。

```text
theta = 数值根
重复两次
    error = G(theta, q)
    slope = ∂G/∂theta
    correction = (error - stop_gradient(error)) / slope
    theta = theta - correction
```

第一次更新后，修正量的前向值为零，但导数为 $G_q/G_\theta$，因此 $\theta_q=-G_q/G_\theta$。第二次更新时 $G_q+G_\theta\theta_q=0$，一阶导数保持不变，并引入二阶隐式导数。间隙实现对数值根做两次实际 Newton 修正。手动微分直接对区间矩和移动端点求导。精确擦边不满足该推导的正则条件。

## 3. 定频 Newton 校正

```python
q = newton.solve_w_X(w=6.3)
print(newton.last_info)
print(q[0, 2:4].norm().item(), aft.freq_time(q).abs().max().item())
```

本例迭代 4 次，$\|R\|_\infty\approx4.92\times10^{-9}$。基频幅值为 26.538682，整周期的采样绝对峰值为 27.166997。多自由度下请先用 `q.reshape(problem.Nh, 2, model.Nf)` 取对应阶和自由度。

[Newton 迭代](../nhp/local/newton.py) 解 $J\Delta q=-R$。`solve_linear` 先按行、列缩放再解线性系统。用 $s=\max(1,\|F_E\|_\infty)$ 归一化平衡残差，记 $\phi(q)=\|R(q)/s\|_2$。

```text
有 X0 时采用给定初值，否则从线性解起步
若 ‖R/s‖∞ ≤ max_err，接受当前点
求解 J Δq = −R，令 α = 1
若 φ(q + αΔq) > (1 − 10⁻⁴α)φ(q)，将 α 减半再试
接受下降步并重复。校正失败时抛出带 SolveInfo 的 SolverError
```

本例外力系数最大值为 100，`max_err=1e-10` 对应原始平衡残差约 $10^{-8}$ 的限值。增广方程还要给驻值和弧长约束单独定标。检查 `residual_norm`、`scaled_residual` 和 `constraint_error` 可区分三种量。

### 单个初值没有找到目标解时

[Levenberg–Marquardt 校正](../nhp/local/lm.py)在每步近似求解

$$
\min_{\Delta q}\|J\Delta q+R\|_2^2+\lambda\|D\Delta q\|_2^2 .
$$

这里 $D$ 是变量缩放，$\lambda$ 调节步长。`LMSolver` 使用 SciPy 的 CPU 稠密 LM，沿用所选 HB 微分后端。`max_iter` 对 LM 计残差求值次数，对 Newton 计校正步数。两种方法都要求原始平衡方程满足容差。

**反复回到已知根。** 已有根 $q_i$ 时，取与位移同量纲的尺度 $s$，定义

$$
m(q)=\prod_i\left(1+\frac{s^2}{\|q-q_i\|^2}\right),\qquad
\widetilde R=mR,\quad
\widetilde J=m\left(J+R(\nabla\log m)^\top\right).
$$

在已知根处乘子发散，要跳过恰好命中的初值。以下独立小例用一个已知根得到其余两根，最后回原方程检查。

```python
import numpy as np
from nhp import LMSolver
from nhp.discovery import deflate, multistart
from nhp.forces import Cubic
from nhp.local import solve_lm

duffing = HarmonicBalance(
    Model(K=1, C=0.1, M=1), HarmonicLoad((0,), cosine=0.3),
    Cubic((0,), 1), HBConfig(1, 16, "analytic"),
)
lm = LMSolver(duffing, max_err=1e-11)
known = lm.solve_w_X(1.4).numpy().ravel()
r, j = lm.equations(1.4)
f, g = deflate(r, j, [known], scale=1.0)
extra = multistart([0.5 * known, 1.2 * known], lambda x: solve_lm(f, g, x))
assert len(extra) == 2
for root, hits in extra:
    assert np.linalg.norm(r(root), np.inf) < 1e-8
    assert np.linalg.norm(root - known) > 1e-6
```

**连第一个根都难找。** [刚度同伦实验](../research/stiff_contact/README.md)用 $k(t)=k_0(k_*/k_0)^t$ 从软接触进入硬接触。每次失败从上一个接受解减半参数步长重试。它跟踪给定的实数路径，没有枚举所有多项式根的保证。遇到频率折返需要更换局部坐标。

## 4. 为什么能通过频率折点

频率延拓将频率也作为未知量，$z=(q,\omega)$，缩放后的增量为 $\delta=W(z-z_0)$。沿一维解支求单位切向量 $\tau$ 并定向，再用预测点的法平面补足一个条件。

$$
[R_q\ \ R_\omega]W^{-1}\tau=0,\quad
\|\tau\|_2=1,\quad
\widehat\delta=\Delta s\,\tau,\qquad
\tau^\mathsf{T}(\delta-\widehat\delta)=0.
$$

即便 $R_q$ 在折点奇异，只要矩形切线保持满行秩，仍可追踪一维支。接触拐角处，若平面校正远离预测点且新旧切线夹角过大，求解器尝试前向球面 $\|\delta\|^2=(\Delta s)^2$。失败后减半步长重试，平稳且校正快时逐渐恢复。行列缩放、线搜索和球面回退是本项目的实现选择。

```python
from nhp import FrequencySweep

sweep = FrequencySweep(start=12, probe=12.2, stop=11, endpoints=True).solve(problem)
print(sweep.values.round(5))
print(sweep.amplitude[:, 0].round(5))
assert sweep.failure is None
```

这里的 `probe=12.2` 只用来估计初始弦长，方向由 `start` 和 `stop` 决定。输出包含 7 个点，最后在 11 rad/s 精确校正。若用 `secant=True`，探测点也会进入曲线，必须沿目标方向给出。也可不用探测点，直接传 `arc_len`。频率折返时不能排序，否则会把不同解支错误地连在一起。

`Sweep.values` 是沿弧长排列的横坐标。`amplitude` 每列对应一个活动自由度的全波形采样峰值。`iterations` 记录缩步重试次数和 Newton 迭代次数。`force` 与 `displacement` 保存最后一个接受点的局部时程。需要全部位移时程时传 `keep_history=True`。

**初值也可以来自另一条延拓。** `FrequencySweep(...).solve(problem, initial=q0)` 会先在起点校正给定的 Fourier 系数，若配置了探测点，再用校正后的解启动探测。流式接口 `.steps(problem, initial=q0)` 遵循同一规则。[Petrov 零间隙算例](../papers/2003_friction_interface/cases.py) 先固定 $\omega=20$ rad/s，逐渐增加刚度至 $2.4\times10^6$，再从高频反向扫频。事件积分使力投影在狭窄接触窗内仍然可靠，刚度延拓有助于找到目标解支的起点。

### 探测点也可能换支

对 $\ddot x+0.4\dot x+40x+kx^3=10\sin(\omega t)$，令 $k=2$。从 6.7 rad/s 升频到 7.2，割线探测点为 7.1。令 $B=A_1^2$，单谐波平衡满足 $B[(40-\omega^2+1.5B)^2+0.16\omega^2]=100$。起点只有一个正根，探测点有三个。独立地用线性解启动探点 Newton 会落到低支，随后沿另一条路径抵达终点。两次计算的力平衡残差都小于 $7\times10^{-10}$，单靠残差发现不了这次换支。

| 驱动频率 rad/s | 单谐波正幅值 | 探点重新取线性解 | 探点沿用起点校正解 |
|---|---|---:|---:|
| 6.7 | 2.340569 | 2.340569 | 2.340569 |
| 7.1 | 1.107674、2.092093、2.876839 | 1.107674 | 2.876839 |
| 7.2 | 0.910722、2.438740、3.001633 | 2.438740 | 3.001633 |

[扫频](../nhp/continuation/frequency.py)只用探点估计弧长时，和[扫参](../nhp/continuation/parameter.py)一样沿用起点校正解。参数网格仍逐个建立独立工况。若设定 `secant=True`，第二点会进入曲线并决定后续方向。这时直接沿用起点也可能换支。将上例的起点改为 6.15，7.1 处又会收敛到 1.107674。另一个反例从 7.4 的中支降频至 7.3，旧探点收敛到高支 3.120838，中支应为 2.713005。

割线探点现在先沿起点的频率切线预测。设 $R$ 为平衡残差，$\delta$ 为尝试的频率增量，$W$ 和 $w_\omega$ 分别为位移和频率权重。通过下式筛查定频校正结果 $X_1$。

$$
R_X v=-R_\omega,\quad \widehat X=X_0+\delta v,\qquad
\|W(X_1-\widehat X)\|_2\le
\sqrt{\|W\delta v\|_2^2+(\widetilde w_\omega\delta)^2},\qquad
\widetilde w_\omega=\min\left(w_\omega,\frac{\|WX_0\|_2}{\omega_0}\right).
$$

这个上限只用于探点校正。频率轴上的距离很大时，不应因此放行远处的位移解。取当前状态量级乘以相对频率增量，得到与加权位移同量纲的距离。若 $X_0=0$ 则沿用原频率权重。后续伪弧长几何仍使用原权重。此法需要正的有限权重，位移各坐标的相对权重仍会影响判定。

Newton 失败或校正超过预测步长时，将频率增量减半。内部小步成功后重算切线，通常将步长加倍。如果距目标不超过本次步长的 2.5 倍，就直接尝试目标，避免再留下不足半步的短段。每次仍须独立通过校正与距离检查。只保存用户要求的起点和探点，随后以最后一段局部弦定向。诊断中的 `probe-tangent` 用 attempts 记录本次探点的总尝试次数，iterations 为最后一次校正的迭代数。用尽 max_step 时只保留起点及其时域缓存。若切线奇异或希望穿过折点，请改用较短的伪弧长步。

下表固定一阶、32 个采样点，用解析导数和默认精度。在 $[7.085,7.525]$ 上取 10 个等距频率，三支各选 90 对不同的有序起止频率。依照幅值方程的根 $B$ 从小到大编号，初始系数取 $[0,0,-0.4\omega B/10,(40-\omega^2+1.5B)B/10]$。令探点等于终点。每次按同一编号比较完整系数，绝对二范数误差须小于 $10^{-7}$，另验平衡残差无穷范数小于 $2\times10^{-8}$。

| 探点策略 | 同支 | 收敛到其他支 | 明确失败 |
|---|---:|---:|---:|
| 沿用起点，提交 `df2fe9c` | 227 | 34 | 9 |
| 原切线与细分，10 次 | 268 | 0 | 2 |
| 原切线与细分，16 次 | 270 | 0 | 0 |
| 限制频率贡献并合并末段，默认 10 次 | 270 | 0 | 0 |

原策略中支从 7.525 降至 7.085 或约 7.133889 时需要第 11 次尝试。单独限制频率贡献仍有这个问题，合并末段后两者都在十次内完成。

为复查量纲影响，在上述 270 组以外增加中支 $7.1\to7.4$、$7.525\to7.1$、$7.525\to7.15$ 和高支 $7.1\to7.525$。固定十次预算，分三次只改变 $w_\omega$。同支数、错支数、明确失败数如下。各行复用同一批 274 个物理工况。

| 频率权重 | 原切线与细分 | 仅限制频率贡献 | 再合并末段 |
|---:|---:|---:|---:|
| 0.001 | 270 / 0 / 4 | 270 / 0 / 4 | 274 / 0 / 0 |
| 1 | 270 / 0 / 4 | 270 / 0 / 4 | 274 / 0 / 0 |
| 1000 | 258 / 16 / 0 | 270 / 0 / 4 | 274 / 0 / 0 |

另用 NumPy 的 `default_rng(2294).uniform(7.030, 7.528, size=(160, 2))` 生成 160 对频率，在权重 1000 下新策略对三支的 480 次检查均在同支。这里没有跨越单谐波折点，不能保证其他多解系统的解支唯一。下面的算例可将起点换为 6.15，比较共有频率的高支。

~~~python
from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Cubic
import numpy as np

duffing = HarmonicBalance(
    Model(K=40, C=0.4, M=1), HarmonicLoad((0,), sine=10),
    Cubic((0,), k=2), HBConfig(7, 32, "analytic"),
)
scan = FrequencySweep(6.7, 7.2, probe=7.1, secant=True, endpoints=True)
curve = scan.solve(duffing)
assert curve.failure is None
a1 = np.linalg.norm(curve.coefficients[[1, -1], 0, 2:4], axis=1)
np.testing.assert_allclose(a1, [2.864096390607, 2.987485481016], rtol=1e-8)
~~~

这里的七阶对照取自独立时域升频。用 DOP853 从静止出发，每次增频 0.05 rad/s，沿用上一频率相位零点的稳态。以相位为自变量，每周期至少 40 步，前 120 周期用于消除瞬态。连续三周期首尾状态无穷范数差小于 $2\times10^{-11}$ 后，再积分两周期，末周期取 1024 个等相位点做基频投影。把频率步长、最大相位步长都加倍，投影点数减半，共有频率处的最大幅值差小于 $2\times10^{-11}$。时域只核对此路径可达的解。单谐波截断与七阶数值有差别，须在相同阶次下比较探点策略。

运行 `python -m unittest tests.test_sweep tests.test_workflow tests.test_collocation` 还可复核自动探点、固定频率 6.725 下的刚度扫参、[终点与横截面换支](reuse_and_checks.md)和[配点法](../nhp/harmonic/collocation.py)定频复算。配点法只需固定参数的平衡接口。求峰的参数覆盖只在谐波平衡高次响应的初值校正时传入。

## 5. 直接校正共振峰

已知 $p$ 时求解 $R=0$ 及 $g=(Pq)^\mathsf{T}Pv=0$，其中 $Jv=-R_\omega$。$P$ 提取指定自由度的一对谐波系数。对任意扰动，令 $J^\mathsf{T}\lambda=P^\mathsf{T}Pq$，可写出增广切线的最后一行

$$
\delta g=(P\,\delta q)^\mathsf{T}Pv-
\lambda^\mathsf{T}\big[(\delta J)v+\delta R_\omega\big].
$$

这样只需要二阶导数的方向收缩。沿 $p$ 继续时再加一条弧长约束。驻值可能是谷底，需检查曲率。

```python
from nhp import PeakTrack
from nhp.analysis.resonance import check_maximum

track = PeakTrack("k", start=1, stop=10, frequency=6.3, arc_len=1.0)
points = track.solve(problem)
peak = points[-1]
curvature = check_maximum(newton, "k", peak, dw=0.005)
print(peak.frequency.item(), peak.amplitude, curvature)
```

从 $k=1$ 逐步增至 10，得到 $\omega_*=6.559425$ rad/s，$A_1=38.063751$。`peak_curvature` 返回 $A_1^2/2$ 对频率的二阶导数，`check_maximum` 在驻点除以 $A_1$ 并检查两侧幅值，本例 $A_1''\approx-935.09$。在摩擦模型上，还可以沿驻点轨迹把预载作为设计变量做局部寻优，见[实验 04](methods/04_resonance.ipynb)。

### 位移很小时，为什么零次迭代也可能报峰

考虑 $x=s q$，同一线性振子在数值坐标 $q$ 下取 $M=s,\ C=0.4s,\ K=40s$，正弦力幅值为 1。物理幅值与坐标单位无关，满足

$$
A(\omega)=[(40-\omega^2)^2+0.16\omega^2]^{-1/2},\qquad
\omega_*=\sqrt{40-0.16/2}.
$$

$g$ 随数值位移的平方缩放。若用 $\max(1,\max_i|q_i|^2)$ 作分母，数值位移很小或者其他自由度静位移很大时，上升段也可能满足验收。负曲率只能说明斜率在减小。下表使用 $H=2$、64 个相位点、容差 $10^{-9}$，比较两种导数路径均能复现的结果。

| 工况 | 原验收的频率 | 原物理幅值相对偏差 | 按目标谐波验收的频率 |
|---|---:|---:|---:|
| $s=1$，从 6.21 起 | 6.318228 | 绝对值小于 $10^{-12}$ | 6.318228 |
| $s=10^6$，从 6.21 起 | 6.210000 | −11.87% | 6.318228 |
| $s=1$，另加静载 $4\times 10^6$，从 6.21 起 | 6.210000 | −11.87% | 6.318228 |

[驻点校正](../nhp/local/newton.py)和[弧长延拓](../nhp/continuation/arclength.py)起始均用 $a_0^2=\|Pq_0\|_2^2$ 缩放 $g$。线搜索内部固定尺度，候选达标时再以当前幅值平方收紧分母，必要时继续校正。因此在非零峰处还要求 $|g|/\|Pq\|^2=|\mathrm d\log A/\mathrm d\omega|$ 达标。这个量仍依赖频率单位。直接受迫的目标余弦和正弦方程按这一对外力的最大绝对值缩放。未直接受迫时沿用全局力尺度，仍需独立验证极弱谐波。普通定频接口的默认容差规则保持不变。

固定参数求峰若目标分量恰为零，先按请求参数求一次定频平衡，让非线性产生高次谐波。预校正与驻点校正各有自己的迭代预算，`last_info` 记录最近一次校正。若仍为零或幅值平方超出正常浮点范围，则报告 `SolverError`。延拓要求已有可用驻点，不替用户改换起始支。

~~~python
import math
from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, PeakTrack
from nhp.forces import Cubic

s = 1e6
oscillator = HarmonicBalance(
    Model(K=40*s, C=0.4*s, M=s), HarmonicLoad((0,), sine=1.0),
    Cubic((0,), k=0.0), HBConfig(2, 64, "analytic"),
)
(point,) = PeakTrack("k", 0.0, 0.0, 6.21).solve(oscillator)
assert abs(point.frequency.item() - math.sqrt(40 - 0.4**2/2)) < 1e-9
assert abs(s * point.amplitude - 0.395482498230208) < 1e-10
~~~

**非线性复算。** 增加立方恢复力 $k x^3$，数值参数为 $k s^3$。在对称单谐波支，令 $D=40-\omega^2+3k A^2/4$，则 $A^2(D^2+0.16\omega^2)=1$。驻点满足 $D=0.08$。用 `weight=s`、`weight_p=s**-3`、`weight_w=1` 保持同一弧长度量，从 $k=0$ 追踪到 3，逐点代入解析方程。此处解析解只对单谐波截断成立。另在 $H=3$ 检查未直接激励的三阶峰，参考解由奇次 Fourier 系数的三重卷积与标量斜率求根得到。运行 `python -m unittest tests.test_peak_scaling tests.test_resonance tests.test_workflow`，可复核[单位换算、极弱激励、消失响应和限步反例](../tests/test_peak_scaling.py)。

**用时域辨认微弱的三阶峰。** 对 $\ddot x+0.4\dot x+40x+2x^3=\sin(\omega t)$，在驱动频率约为固有频率三分之一处，立方项产生的 $3\omega$ 分量靠近共振。它的幅值约为基频的 0.016%。以 128 个相位点从 `solve_w_p_X(6.25/3, 2, "k", harmonic=3)` 出发，将相同频率下的三阶系数对与独立积分比较。

复算时用相位 $\theta=\omega t$，取状态 $y=(x,\dot x)$，从静止积分 $y'=f(y,\theta)/\omega$ 和频率灵敏度 $u'=(f_y u-y')/\omega$，其中 $u=\partial_\omega y$，初始为零。使用 SciPy DOP853，相位步长不超过 $2\pi/128$，相对和绝对容差分别为 $2\times10^{-13}$、$2\times10^{-16}$。至少 48 周期，连续三个周期的首尾状态差、灵敏度差分别小于 $2\times10^{-14}$ 和 $2\times10^{-13}$ 后再积两周期。末周期等距取 1024 点，不重复右端。将 $x,u_1$ 投影到三阶余弦和正弦，得 $q_3,q_{3,\omega}$。在 $[2.105,2.110]$ 上以 Brent 法求 $q_3^\mathsf T q_{3,\omega}/\|q_3\|^2=0$。

| 最高谐波阶次 | 相对时域峰频之差，rad/s | 峰点与两侧三阶系数对的最大相对误差 |
|---:|---:|---:|
| 3 | $-5.06\times10^{-10}$ | $7.81\times10^{-9}$ |
| 5 | $1.92\times10^{-11}$ | $2.02\times10^{-11}$ |
| 7 | $1.92\times10^{-11}$ | $2.02\times10^{-11}$ |

时域峰频约 2.1077151975 rad/s，三阶幅值约 $4.392972\times10^{-6}$。峰点两侧各偏移 0.001 rad/s 的幅值均更低。将时域最大步长加倍、容差放宽十倍、投影点数减半，三阶系数对相对变化最大 $4.30\times10^{-11}$。这一分辨率无法区分五阶和七阶结果。此例只验证从静止可达的局部周期解。

## 6. 当导数跨过零时如何找峰

光滑驻点要求 $g=0$。摩擦事件序列改变时，$g$ 可能从正数跳到负数。此时 Brent 法即使把区间缩得很小，也无法保证中心导数为零。下例用图 4 的同相载荷重算二次谐波峰。

```python
from papers.peak_support import damper
from nhp import FrequencySweep, PeakSearch

def forced(a):
    return damper(drive=a, variation=320, loss=True)

window = FrequencySweep(3.1, 4.5, endpoints=True, arc_len=0.006, weight=1/25, weight_w=1/3)
search = PeakSearch(window, harmonic=2, step=0.004)
point = search.solve(forced(400), 3.45)
print(point.kind, point.frequency, point.amplitude)
for row in search.trace(forced, [169, 170], 3.937, max_jump=0.065):
    print(row.parameter, row.segment, row.status)
```

`harmonic=2` 给出 $A_2=8.322817$，`slope` 为 $g=d(A_2^2/2)/d\omega$。改成 `harmonic=None` 则求每周期最大正位移及其频率导数。`step` 决定首次括区宽度。`check_step` 决定验峰的外层间距 $d$。每次验证都从中心解出发，在 $\pm d$ 和 $\pm d/10$ 重求平衡，要求中心幅值更高、左导数为正、右导数为负，并且两侧系数随缩步靠近中心解。

记 $J(d)=g(\omega_*-d)-g(\omega_*+d)$。若 $J(d/10)>J(d)/2$，标为 `corner` 候选。其余点只有满足中心导数容差才标为 `stationary`。该经验判据需要通过改变步长复核。本例另由粘着试算力与反向滑移界相切的条件独立求得 $\omega=3.449724661$ rad/s。详见[实验 06 的推导与重算](methods/06_nonsmooth_resonance.ipynb)。

追踪参数时只连接相同 `segment` 的有效点。大频差先二分参数试算，仍无法连接时另开一段。`no_peak` 表示重扫后仍未在窗口内确认到峰，`sweep_failed` 表示重扫没有完成。接近折点时应另选弧长或相位作为坐标。

## 7. 求解之后如何复核

求解前可先[比较同一工作点的两套导数](derivatives.md)，导入外部矩阵时先[按物理节点检查自由度映射](fem.md)。

| 问题 | 首先检查 | 独立核验 |
| --- | --- | --- |
| 非线性接触收敛困难 | 接触宽度、接受步长、投影残差 | [固定波形与换网格](methods/01_gap_integration.ipynb) |
| 参数变化后的响应 | $Jq_p=-R_p$，是否还在同一分支 | [重求相邻工况与中心差分](methods/02_sensitivity.ipynb) |
| 轨道能否保持 | Hill 指数最大实部、谐波截断 | [时域变分与周期闭合](methods/03_stability.ipynb) |
| 峰频跳动或驻点校正失败 | 单边导数、事件序列、搜索窗口 | [局部峰和分段](methods/06_nonsmooth_resonance.ipynb) |
| 切线随采样数跳动 | 粘滑、分离及跨周期历史 | [两种积分与两种微分](methods/05_friction_events.ipynb) |
