# 掠碰附近怎样找回短接触，并控制高阶计算代价？

[可运行实验 13](methods/13_contact_krylov.ipynb) · [离线图文版](guide.html#lab13) · [折返与时域核验](contact_survey.md) · [计算实现](../nhp/harmonic/contact_krylov.py)

**先看一条反例。** H223 的全场相对残差只有 $5.05\times10^{-13}$，却漏掉了第五次接触。H1055 才通过本例的停阶检查。漏掉的一段只有 0.00031847 rad，约占周期的 0.0051%。多做几次同阶 Newton 迭代不能补出被截去的频带。

实验使用[四节点八自由度链](../research/sparse_solvers/contact_harmonics.py)，每个节点有切向、法向两个平移自由度。单位质量，$C=0.05M+0.02K$，首节点受余弦与正弦力，首尾相对位移进入一个 Jenkins 摩擦接头。切向刚度 2，摩擦系数 0.3。量均无量纲。这里的升阶、搜索与校验是本库的扩展实验，不能当作真实叶冠的测量结果或原论文中的实测性能。

## 1　先区分开离与即将重接

令 $N^*=P+k_nd_n(\theta)$，$N=\max(N^*,0)$。开离段内切向力也为零，切向弹簧在重接时从零开始。若一个局部极大值从零下移到零上，两个法向过零点会一起出现。令局部曲率为 $-a<0$，用二阶展开估算窗口宽度

$$
N^*(\theta)\simeq \epsilon-\frac{a}{2}(\theta-\theta_*)^2,
\qquad \Delta\theta\simeq 2\sqrt{2\epsilon/a}.
$$

在 $\epsilon>0$ 很小时，相同的绝对力误差会造成很大的相对时长误差。只比较截断后的 $N$ 时，两个都处在零下的试算峰完全无法区分。为此，在当前阶、前一阶和额外试探阶分别求试算力驻点，比较

$$
m_H=\min_{(N_H^*)'=0}|N_H^*|,\qquad
\min(m_a,m_b)>\gamma|m_a-m_b|.
$$

常值时直接取绝对值。`margin_factor=0` 关闭此检查，`1` 表示两侧较小的余量还要超过两阶间的变化。判据只会阻止停阶。不同驻点交换、连续两阶偏差同向时仍可能误判。

### 只改变驻点检查

固定 $\omega=1.41729,\ P=0.14059,\ k_n=1139.9769138985596$。从 H159 去程的第一个交点（`index=0`）出发，每次增加 32 阶。均使用两次确认、额外 47 阶试探、分段时长容差 2%、$q=95$ 的预条件器和 $5\times10^{-14}$ 的 Newton 容差。最终端口复核阈值为 $2\times10^{-10}$。两条路径都先完成频域判断。

|比较量|关闭余量检查|开启余量检查|
|---|---:|---:|
|停止阶次|H223|H1055|
|每周期接触次数|4|5|
|全场相对残差|$5.05\times10^{-13}$|$1.76\times10^{-13}$|
|时域重解|开离区间内出现正的试算峰，拒绝|周期闭合，事件次序一致|
|最差分段时长误差|次序不同，无法比较|1.67%|

时长误差逐段取 $|w_i-\hat w_i|/\max(w_i,\hat w_i)$ 的最大值。绝对相位相对外力保留，允许起始事件在同一个周期内循环换位。H447 虽已有第五次接触，时长误差仍约 78%。H735 一度低于 0.2%，H799 又超过 5%。因此图上的误差不能假定随阶次单调下降。这张表只描述去程解。另一个交点的事件数可以不同。

|固定刚度|去程解的停阶 / 接触次数 / 谱半径|回程解的停阶 / 接触次数 / 谱半径|
|---|---|---|
|1139.691891167812|H223 / 4 / 0.81860|H287 / 5 / 2.60220|
|1139.9769138985596|H1055 / 5 / 0.77769|H351 / 5 / 1.93420|

这里启用了驻点检查。第一个刚度下，两条解各自通过了时域核验。若按刚度给整个工况贴上“四次接触”的标签，就会误删不稳定的五次接触解。

**四次重解为什么会闭合？** 按旧的事件次序做多重射击，只能要求给定模式方程闭合。沿开离轨迹重新求驻点，检出 $\theta\simeq4.36213517$ 附近的 $N^*\simeq+4.5234\times10^{-6}$。这违反开离条件。`recontact` 用同一截面初态按两档最大步长自由积分。若两档给出相同的新次序，且切换相位差小于 $10^{-8}$ rad，再把新分段作为初值重解周期边值问题并用较细步长自由重放。由此得到的时域解单独记录，原 H223 的四次接触仍然失败。

## 2　把矩阵乘法改写成区间卷积

第 $h$ 阶的线性动态刚度为 $Z_h=K+ih\omega C-(h\omega)^2M$，端口矩阵为 $V$。用线性求解得到 $G_h=V^\mathsf{T}Z_h^{-1}V$ 和无接触的端口响应 $g_h$。模型内部的接触力采用相对正预载的增量。将各阶堆叠，有

$$
R(d)=d+G F(d)-g,\qquad Jv=v+G F'(d)v.
$$

对正频率 $h$，本库的复幅值为 $d_h=a_h-i b_h$。双边谱为 $c_h=d_h/2,\ c_{-h}=\overline{c_h}$，直流项 $c_0=a_0$。区间 $[a,b]$ 内，粘着的力随切向弹簧伸长和历史偏置变化，滑移的力随 $\pm\mu N$ 变化。每一段的投影与方向导数都可用同一算子。写 $\alpha=(b-a)/(2\pi)$，有

$$
m_\ell=\frac{1}{2\pi}\int_a^b e^{-i\ell\theta}\,d\theta
=\alpha\,\mathrm{sinc}(\alpha\ell)e^{-i\ell(a+b)/2},
\qquad p_j=\sum_{k=-H}^{H}c_km_{j-k}.
$$

此处采用归一化 $\mathrm{sinc}(x)=\sin(\pi x)/(\pi x)$。保留 $|j|\le H$ 只需 $|\ell|\le 2H$。将两个数组起点分别放在 $-H$、$-2H$，线性卷积的直流项在索引 $3H$，需要的非负频带是 $3H$ 到 $4H$。长度至少 $4H+1$ 的循环卷积只会把多余的高端卷回索引 $2H$ 之前。**没有用均匀时间采样替代事件定位。**

- [区间算子](../nhp/forces/analytic/fourier.py)保存核的 FFT。一个区间作用一次的成本从稠密矩阵的 $O(H^2)$ 降到 $O(H\log H)$。全周期单独使用精确的恒等映射，忽略占位的零阶正弦。
- [方向乘积](../nhp/forces/analytic/friction.py)保留粘着偏置与重接历史的方向导数。这里依靠分段力在切换处连续，一阶积分的相邻边界项抵消。切线本身可能跳变，二阶导数仍需考虑移动端点。
- [Newton–GMRES](../nhp/harmonic/contact_krylov.py)求解 $J\Delta=R$，按 $d\leftarrow d-\eta\Delta$ 缩短步长。正的 $q<H$ 表示对截断低阶位移重新线性化后做 LU，高阶部分用单位阵。实际残差与乘积始终使用全部 $H$ 阶。若线性求解或减步失败，保留失败原因。

~~~python
# 在实验 13 定位交点后，将相同的 H159 初值补到 H191。
from research.sparse_solvers.contact_branch import forcing

b, cfg = forcing(191)
initial = np.pad(roots[0].displacement, ((0, 32), (0, 0)))
answers = []
for q in (None, 0, 95):
    out = solver.solve(omega, b, case.law(k), cfg, initial=initial,
                       krylov_order=q, max_err=5e-14, port_atol=2e-10)
    answers.append(out.displacement)
    print(q, out.port_error, out.field_residual,
          np.max(abs(answers[-1] - answers[0])))
~~~

`None` 保留稠密 LM。`0` 用无预条件的 GMRES。正数指定低阶预条件器。本摩擦算例的矩阵自由路径限两个端口、解析事件摩擦，要求良好的局部初值。若另外指定 `seed_order`，小问题仍由 LM 给初值。自动微分、一般多接头和采样摩擦没有自动切换到这条路径。折返处固定参数的雅可比可能奇异，此时要先恢复局部弧长跟踪。

### 端口编号和共振的验收反例

用两自由度 $K=2I$、$M=I$、单位端口、单位角频率，基波载荷取 $(1,0.2)$。单侧间隙为 0.5，刚度为 1，保留直流和基波。端口号是整数索引。若把无符号字节数组 [0, 1] 解释为布尔掩码，就只保留第二个端口，第一端口会漏算接触。

| 输入处理 | 第一端口位移基波 | 用整数列表独立重投 |
|---|---:|---|
| 字节被当成掩码 | 1.000000 | 拒绝 |
| 读写均按整数索引 | 0.878142 | 通过 |

[公共投影](../nhp/forces/projection.py)在取位移和装配反力时统一处理整数数组，每次读取当前编号。解析与自动微分的事件限位要求有限间隙、有限刚度。两侧限位重合时直接保留线性关系 $F=kx$。若 $K=1$、$M=2$、$k=1$，单位角频率下基波总动刚度为零，单位载荷无解。以往两弧相加的一次舍入可使极大位移被误验收。现在该算例拒绝，开离的对照解仍通过。接近半周的单谐波用余弦比直接计算半角；仅在最高阶为 1 时使用闭式公式，升阶后基波占优的极短弧改用[局部积分](short_arc.md)，保留实际非零的高阶系数。

运行 `python -m unittest tests.test_port_indices tests.test_gap_krylov`。这些反例没有给出任意病态系统的误差界。

### 速度花在哪里？

同一条接触支，Windows、Core Ultra 9 290HX Plus、Python 3.11、NumPy 2.4.6、SciPy 1.17.1，数值库单线程。低优先级运行，后台有其他独立任务。每组预热一次，正反交替，取五次中位数。仅列同初值、同精度的局部计算。时间单位为 ms。

|H|稠密 LM|GMRES，q=0|GMRES，q=95|乘积次数，0 / 95|
|---:|---:|---:|---:|---:|
|223|1124|113|160|52 / 36|
|447|7243|175|199|36 / 27|
|511|10719|199|214|36 / 28|

每次从同一个 $H-32$ 平衡点补零，计入本阶求解与全场恢复。三条路径的 `max_err` 均为 $5\times10^{-14}$，端口复核为 $2\times10^{-10}$。最大位移系数差小于 $3.4\times10^{-15}$，全场相对残差小于 $1.81\times10^{-12}$。H511 的四分位区间依次为 10629–10742、193–206、210–220 ms。低阶 LU 减少了乘积次数，但在本例中装配与分解的额外时间超过了节省的时间。该表不含首次沿刚度加载或时域射击，不能用来推算整盘加速比。

分拆 H511 的一次投影和一个方向乘积，原驻点定位加稠密投影用 2744 ms。改为局部曲率界细分后为 432 ms，再用解析卷积为 23.9 ms。三个阶次的最大相对力差为 $6.59\times10^{-14}$，方向乘积最大相对差为 $1.11\times10^{-11}$。这项比较只请求一个方向，不代表完整雅可比的耗时。

### 单侧或双侧限位怎样用同一个校正器？

[端口校正器](../nhp/harmonic/contact_krylov.py)还支持 `Gap` 和 `DoubleGap` 的解析事件积分。默认沿用稠密 LM。显式给出 `krylov_order=0` 时，在所有保留谐波上用 Newton–GMRES 求解；给出 $0<q<H$ 时只在预条件器中截断至 $q$ 阶。端口可以没有限位。力元的自由度次序决定各通道的参数次序。

令 $W_S$ 表示把方向限制到一组闭合弧 $S$ 后投影到保留频带。单侧取 $S=\{\theta:k(x-g)>0\}$，切线是 $kW_S$。双侧取 $S_\pm=\{\theta:\pm x>g\}$，切线为 $k(W_{S_+}+W_{S_-})$。交点处的力为零，一阶变化没有额外边界项。重合限位直接用 $kx$。仅保留基波时使用[擦边闭式公式](algorithms.md)的固定四维局部切线。满足[短弧条件](short_arc.md)的多谐波限位将方向投至 16 个局部节点后再投回，不构造稠密矩阵。

[高阶实现](../nhp/forces/analytic/gap_action.py)在通用多弧路径中逐段计算力，保留短弧相消补偿。利用卷积的线性性，同侧各段的核边算边加。校正期间每个活动侧只保留一份 $O(H)$ 大小的谱，每次乘积做一次卷积。端口耦合仍由各阶的柔度块完成。这个存储估计不包括柔度、GMRES 基向量、低阶 LU 和回退到驻点法的求根过程。有限元全场验收从实际位移重新定位接触，不沿用上一次迭代的切线。该路径在 CPU 上执行，不改变 Warp 的采样滑块实现。

下面按同一初值求单端口双侧限位解。时间归一化后质量为 0.42，阻尼为 0.15，刚度为 4，角频率为 1。残差列取复数模的最大值，求解器内部对实、虚分量分别检查。

~~~python
import numpy as np
from nhp import HBConfig
from nhp.forces import DoubleGap
from nhp.harmonic import solve_receptance

H = 129
orders = np.arange(H + 1)
G = (1 / (4 - 0.42 * orders**2 + 0.15j * orders))[:, None, None]
g = np.zeros((H + 1, 1), complex)
g[1] = 1 - 0.1j
law = DoubleGap([0], 0.65, 1.5, integration="event")
cfg = HBConfig(H, 4 * (H + 1), "analytic")
for q in (None, 0, 3):
    x, f = solve_receptance(G, g, law, cfg, initial=0.9 * g,
                            max_err=1e-12, krylov_order=q)
    print(q, x[1, 0], abs(x + G[:, :, 0] * f - g).max())
~~~

| H | 稠密 LM 最大残差 | 无预条件 | 三阶预条件 | 无预条件与 LM 的最大位移差 |
|---:|---:|---:|---:|---:|
| 33 | 3.30 × 10⁻¹⁶ | 2.87 × 10⁻¹³ | 2.86 × 10⁻¹³ | 1.19 × 10⁻¹³ |
| 129 | 4.65 × 10⁻¹⁶ | 2.73 × 10⁻¹³ | 2.73 × 10⁻¹³ | 1.13 × 10⁻¹³ |

三条路径均在容差内。129 阶基波约为 $0.93534322-0.09889917i$。上述残差只检验离散方程。高阶下省去稠密切线的代价是反复应用卷积与端口块，低阶时仍应对照直接法。

**预条件器也可能单独失效。** 取 $H=3$，除 $G_1=-1$ 外各阶柔度为零，初值 $x=0.8+0.6\cos(2\theta)$，间隙 0.5、刚度 1。自由响应仅在基波处比初值多 $0.01-0.01i$。截到一阶后丢掉开离段，低阶切线的基波块为零，LU 奇异。保留三阶时直接法和无预条件校正都可从此初值收敛。失败时保留诊断，不自动改阶或切换求解器。运行 `python -m unittest tests.test_gap_krylov tests.test_receptance tests.test_contact_harmonics` 复算该反例、多端口预测、全场残差和冻结切线。

## 3　别让周期诊断重新占满内存

尾部力的均方值为 $\sum_i\int_{a_i}^{b_i}(F_i-F_H)^2\,d\theta/(2\pi)$。当两个大项接近时，直接用二次型相减可能丢失有效数字。[周期诊断](../nhp/analysis/contact_cycle.py)在这种情形改为对误差平方做区间积分。

以前一次生成全部 Gauss 点的实 Fourier 基矩阵。现在把长区间分成 $H\Delta\theta\le8$ 的小段，每段用 24 点 Gauss 积分。误差平方最高频率为 $2H$，相对小段中心的相位跨度至多为 8。小规模仍直接算基函数。对于大批非均匀求值点，定义 $n\ge8(H+1)$，$\theta_0$ 为最近的均匀节点，$\xi=H(\theta-\theta_0)$，则

$$
f(\theta)\simeq
\sum_{r=0}^{14}\frac{\xi^r}{r!}
\sum_{h=-H}^{H}(ih/H)^r c_h e^{ih\theta_0}.
$$

内和由逆 FFT 得到。单个单位系数的 Taylor 截断误差不超过 $(\pi/8)^{15}/15!$，实际误差还包括相位舍入、求和与积分误差。此近似只用于诊断求值，不移动接触端点。回归测试包含半格点、跨周期、最高阶正弦和强相消的平方积分。

|相同轨道上的一次周期诊断|原积分，s|分段与局部展开，s|原进程峰值，MiB|新进程峰值，MiB|
|---|---:|---:|---:|---:|
|H607|0.468|0.0435|305|256|
|H1055|1.547|0.0772|421|267|
|H1631|3.789|0.101|662|268|
|H2079|6.233|0.162|921|291|

上述两次运行在独立进程中按表中顺序逐阶执行，使用下一节第二个目标的相同位移系数，每阶预热一次再测五次。H2079 四分位区间为 6.214–6.316 s 和 0.159–0.163 s。内存为到该阶为止的整个 Python 进程工作集峰值，包括库和输入。各项周期指标最大绝对差小于 $9.46\times10^{-14}$。低阶找根、预条件器和事件定位仍会有其他存储开销。

## 4　两种容易混淆的失败

### 初始阶次没有交点

固定 $\omega=1.375,\ P=0.1525,\ k_n=340.91035$。时域射击的局部极大刚度约为 340.91045213。对同一支的局部最高点，在相邻截断阶次上可以得到截然不同的结论。

|阶次|刚度极大值|固定刚度交点数|
|---|---:|---:|
|H191|340.91079565|2|
|H223|340.91026233|0|
|H255|340.91062665|2|

仅把 `--ceiling` 增到上千，对没有初值的路径没有帮助。指定 `--restart-order 223 --retry-until 255` 后，先保留 H223 的零计数，沿弧线把峰点传到 H255，再在同一刚度的两边各找一个交点。两支都在 H415 通过，返回矩阵谱半径分别约为 0.96446 和 1.03387。这项重试只处理初始根对不全。若已有两个种子，后续升阶中某次校正失败，仍然报告失败。

同组加入 $k_n=340.91$ 和 $k_n=1$。前者的两个种子在 H223 已经找到，继续沿用。后者低于返回区间，保留未覆盖标记。即使两个目标成功，分母仍为三个。

### 已有交点，但分离段里还有一个更窄的窗口

固定 $\omega=1.42678,\ P=0.14445,\ k_n=1225.5597618816641$。旧四次接触解的开离试算峰仅约 $4.56\times10^{-7}$。重接正滑约 0.00009757 rad。在同一初值支上，H415 一度出现第五次接触，H479 又消失。H1535 用尽预算仍未通过。保持原刚度、从 H159 开始、把搜索时的分段时长判据收紧到 1%，提高计算预算后，两支分别在 H1887 和 H319 通过。事后相对时长阈值保持 2%，最差时长误差分别为 0.383% 和 0.735%。返回矩阵谱半径约为 0.85539 和 1.97530。稳定性指该模型、该周期轨道的局部线性稳定性。

对这类问题，过大的初态扰动可能换到另一种接触次序，过小的扰动又会放大内部求解与浮点误差。优先对相邻两档中心差分矩阵 $D(h)$ 做一致性检查。若十三档内没有任何一对原始中心差分满足相邻自洽条件，最后三个连续成功结果才可用于下式

$$
A=D(2h)-D(4h),\quad B=D(h)-D(2h),\qquad
Q(2h)=D(2h)+A/3,\quad Q(h)=D(h)+B/3.
$$

当误差由二阶项主导时，$\|B\|_F/\|A\|_F$ 应接近 $1/4$。程序要求该比值位于 $[1/8,1/2]$ 且 $\langle A,B\rangle_F>0$。然后按[实验 12](contact_survey.md)的同一阈值检查两档外推矩阵的相对差和谱半径变化，再与解析消元矩阵和逐段变分交叉验证。任意一档内部校正失败都会中断连续记录。分离和滑移释放几乎同时发生时拒绝沿用单一切换导数。

低阶四次接触轨道漏掉了短促重接。下面从同一个初值分别运行三次 `recontact`。每次先比较尺度 $s$ 与 $s/2$ 的自由积分，次序必须一致、开离次数增加、末段仍开离。通过后重新解射击方程，按 $s/2$ 对新轨道复核。三次都在 $h=4.8828125\times10^{-11}$ 通过相邻外推核验。由 H1887 初值重解同一轨道，这次在同一细档用原始中心差分就能通过。两种核验路径分别记为 `richardson` 和 `central`。两者判定接近阈值，浮点舍入与求解路径都可能影响采用哪一种。

~~~python
from dataclasses import replace
from nhp.analysis import AdaptiveContact
from nhp.fem import ContactHarmonics
from research.sparse_solvers.contact_branch import CASES
from research.sparse_solvers.contact_discovery import solve_path
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_replay import recontact
from research.sparse_solvers.contact_survey import intersections
from research.sparse_solvers.contact_validation import locate

k = 1225.5597618816641
case = replace(CASES[31], order=95, omega=1.42678, preload=0.14445, target=k, step=3e-4)
model = chain(4)
solver = ContactHarmonics(*model)
arcs, anchor, _, _ = locate(solver, case, (177.83, 2500), 900)
seed = intersections(solver, anchor, arcs[-1][1], k)[0]
policy = AdaptiveContact(tuple(range(159, 512, 32)), probe=47)
row, history, low = solve_path(solver, model, anchor, k, seed, policy, krylov_order=95)
assert row["accepted"] and history[-1].modes.count("open") == 4
for scale in (1, 0.5, 0.25):
    ref = recontact(case, k, low, step_scale=scale, difference=True)
    print(row["order"], scale, ref.fd_scheme, ref.fd_step, ref.radius, ref.closure)
~~~

此处得到的是重新识别次序后的时域解。下节第二条命令验证 H1887 轨道，两个实验使用的初值不同。

### 已有两根，某次升阶的校正失败

固定 $\omega=1.44,\ P=0.13$，先用 H31 弧长穿过低刚度的两次折返，再从 177.83 逐阶加载到高刚度区间。用同一个 H223 交点开始，按 32 阶升到 H351。在两个固定目标上，两侧的 H383 都找不到下降步。以下是另一次实验，只把 H351 后的第一个阶次改为 H607，之后仍每次增加 32 阶。

|刚度|H383 校正|改在 H607 校正后通过的末阶|最差分段时长相对误差|时域返回矩阵谱半径|
|---:|---|---|---|---|
|4454.4|两侧失败|639、735|0.00781%、0.412%|0.79999、2.93415|
|4454.65|两侧失败|1407、1055|0.456%、0.611%|0.69171、1.87239|

H351 的位移补零后直接在较高阶重解，未使用时域轨道初始化。对 4454.65 的第一条路径，H607 已经改变接触次序，不能在这一阶停止。最终重放显示第五次重接直接正滑，持续约 $9.19\times10^{-4}$ rad。另一支第五次重接先粘着再正滑。两条都要按本阶的事件序列做时域重解，并相互排除重复匹配。

复算时先用下方命令保留失败。在 [validate](../research/sparse_solvers/contact_validation.py) 的交点循环中，可将传给 [solve_path](../research/sparse_solvers/contact_discovery.py) 的 `active` 替换为以下配置，保留相同的种子、全场和功检查、时域复核。`regular` 为对照的阶次序列。在这一试验中两种配置都使用 $q=95$，最高 H3359。

~~~bash
python -m research.sparse_solvers.contact_validation --omega 1.44 --preload 0.13 --bounds 177.83 6000 --retrace-from 10 --step 0.0003 --limit 1800 --restart-order 223 --ceiling 3359 --margin-factor 1 --stop-duration 0.01 --krylov-order 95 --difference --targets 4453.5 4454.4 4454.65
~~~

~~~python
from nhp.analysis import AdaptiveContact
regular = tuple(range(223, 3360, 32))
jump = (*range(223, 352, 32), *range(607, 3360, 32))
active = AdaptiveContact(jump, probe=47, margin_factor=1, duration_rtol=0.01)
~~~

这项跨阶试验本身没有定位 H383 的极值。后续的[双向弧长复核](contact_limits.md)测得 H383 局部极大值约 4454.381466，两个目标都在这段弧的峰外。其他弧段仍可能有解。跨阶后可能换支，表中末端的解已分别通过独立时域核验。跳阶未作为默认重试策略。

### 峰顶经验带不会包住所有误差

用最近三阶峰位变化判断目标在局部峰的哪一侧，只适合分配重搜预算。上述第二个工况再取 $k_n=1225.6647$，时域峰约为 1225.664435。H319 的经验下界 1225.665058 仍然高于目标，因而判为峰下。H351 改为未决，H383 又判为峰下。这个刻意选出的边界点表明，连续几阶都偏向同一侧时，经验带会低估误差。它不能作为排除其他根的证据。

## 5　复算与边界测试

在项目根目录运行。前两条检验缺根重搜和超短重接。第三条只跟踪峰顶。第四条比较四次接触的对照组与实验 13 的临界组。

~~~bash
python -m research.sparse_solvers.contact_validation --omega 1.375 --preload 0.1525 --targets 340.91 340.91035 1 --restart-order 223 --retry-until 255 --ceiling 895 --margin-factor 1 --stop-duration 0.01 --krylov-order 95 --difference
python -m research.sparse_solvers.contact_validation --omega 1.42678 --preload 0.14445 --targets 1225.5597618816641 --bounds 177.83 2500 --limit 900 --restart-order 159 --ceiling 3359 --krylov-order 95 --margin-factor 1 --stop-duration 0.01 --difference
python -m research.sparse_solvers.contact_window --omega 1.42678 --preload 0.14445 --targets 1225.6647 --ceiling 575
python -m research.sparse_solvers.contact_validation --omega 1.41729 --preload 0.14059 --targets 1139.691891167812 1139.9769138985596 --bounds 177.83 2500 --limit 900 --ceiling 1535 --margin-factor 1 --krylov-order 95 --difference
~~~

查看 `counts.csv` 里的逐阶交点数、`coverage.csv` 里的 `search_order`、`paths.csv` 的平衡及停阶状态、`audit.csv` 的 `fd_scheme` 和 `verified`，最后与 `time.csv` 的时域峰比较。`last_match` 只说明事件匹配，不能替代 `verified`。旧版本文件没有新增字段。

|边界|原行为|处理与测试|
|---|---|---|
|完全贴合，$P=10^6$，零位移|单个高次虚假力可达 $5.44\times10^{-10}$|全周期精确投影，直接保留 $k_nd_{n,0}$，避免大数相减丢失 $10^{-14}$ 的增量|
|固定 $\mu=0$，从静止扰动切向余弦|退化粘着给出非零切线|切向位移导数为零。单位法向力下若位移为余弦，保留对 $\mu$ 的单侧滑移导数，第一正弦项为 $-4/\pi$|
|无接触，目标增量 $5\times10^{-17}$|线性内层的固定绝对容差吞掉更新|令绝对容差不大于当前残差范数的十分之一，在该单位阵算例达到 $10^{-18}$ 的外层要求|

~~~bash
python -m unittest tests.test_receptance tests.test_fourier tests.test_contact_cycle tests.test_contact_harmonics tests.test_adaptive_contact tests.test_contact_shooting tests.test_contact_discovery tests.test_contact_window
~~~

所有结论限于这条给定加载路径附近的周期解。多解不等同于孤立解，初值来自同一条局部折返，不能证明已找到全部分支。精确掠碰、同时切换、材料参数突变和大规模叶盘仍需单独验证。
