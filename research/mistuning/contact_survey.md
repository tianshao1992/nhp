# 八叶盘的分离边界与两条频响解

[模型和网格](contact.md) · [计算脚本](contact_survey.py) · [回归测试](../../tests/test_contact_survey_rotor.py)

在 3240 Hz、均匀预压 0.5 N 下，三阶正扫与反扫的最大轴向基频幅值只相差 0.020 µm。一组解的八个接头全程闭合，另一组解的八个接头都有分离，分离时间最长的接头约占一个周期的 47.69%。**只画最大轴向幅值容易把接触状态相反的两组解混在一起。**

这里沿用 [NDCSI4-2018 的公开 H8 网格](https://github.com/jenovencio/NDCSI4-2018/tree/cfa8da853e86cf47ac55d5d4d34b5b9080eb1c02/cases/case_1)。八叶整环含 12,480 个独立位移自由度。叶身模量散差、EO4 激励和预压离散沿用[固定频率算例](contact.md)，均为研究设定。每个叶冠接头用一对面积平均的相对位移表征，接头编号 1 到 8。该静止模型不含离心预应力、气动反馈、局部接触斑或磨损演化。

## 分开看两个问题

1. 从全闭合的周期解出发，降低平均预压，哪个接头最先张开？在每个频率 $f$ 单独求这个**局部边界** $\bar p_c(f)$。
2. 固定平均预压 $\bar p$，用不同初值扫频，能找到哪些周期解？在同一个 $(f,\bar p)$ 处，其他解可以已经分离。不能用 $\bar p>\bar p_c(f)$ 排除它们。

以 $p_j=\bar p b_j$ 表示第 $j$ 个接头的预压。`pattern(-1)` 给出全 1，`pattern(r)` 给出同一组预压沿周向移动 $r=0,\ldots,7$ 格的乘子。叶身模量分布不动。设 $q_{n,j}$ 为法向压缩，$k_n=0.22$ N/µm，记

$$
N_j^*(\theta)=\bar p b_j+k_n q_{n,j}(\theta),\qquad
g_j=\min_{0\leq\theta<2\pi} N_j^*(\theta),\qquad
\eta_j=\frac{1}{2\pi}\int_0^{2\pi}\mathbf{1}_{N_j^*<0}\,d\theta .
$$

接触定律实际使用 $\max(N_j^*,0)$，用截断前的 $g_j$ 才能量出开口裕量。求 $g_j$ 时检查 Fourier 级数的全部驻点和周期切口，求 $\eta_j$ 时按过零事件分段。单点相切可能有 $g_j=0$ 而 $\eta_j=0$。

## 一次凝聚怎样服务多组预压

每个频率只在请求的最高阶 $H$ 计算一套整环动柔度。每个 $h=0,\dots,H$ 分解一次稀疏动刚度 $Z_h$，共享 24 列载荷的回代矩阵 $U_h=Z_h^{-1} B^T$。只改变预压、其排列或初值时重复使用。低阶试验截取相同的 $U_0,\dots,U_h$，重新解非线性方程。材料、频率或载荷端口变化后必须更新相应的凝聚结果。

九个排列、一个频率、$H=3$ 时，逐排列重建会用 36 次分解，共用时只需 4 次。这里计的是分解次数，摩擦事件积分、迭代和全阶核验仍需逐解执行。脚本为双向扫描在内存中保留所选频率的回代矩阵。单个频率主要的双精度存储约为 $12480\times24\times(8+16H)$ 字节，长频段应按可用内存规划，并保留每段端点初值的差别。

以全部接头的实 Fourier 系数 $q$ 为未知量，$F$ 为相对静预压的法向反力及 Jenkins 摩擦力，$G$ 取接头相对位移的响应块，$q_0$ 为外载响应。定义

$$
R=q-q_0+G F(q,\bar p)=0,\qquad J=I+G F_q .
$$

`tangent` 在一次线性求解中并排传入两列右端。固定一组已收敛的接触状态，激励幅值不随频率变，接触定律不显含频率，得到

$$
J\,\begin{bmatrix}q_{\bar p}&q_f\end{bmatrix}
=\begin{bmatrix}-G F_{\bar p}&(q_0)_f-G_f F\end{bmatrix}.
$$

压力列包含法向压缩和切向粘滑的影响。频率列无需为有限差分额外分解相邻的动刚度。对每个 $h>0$，取复系数 $c_h-i s_h$，$\omega_h=2\pi h f$，$y_h=U_h r_h$ 是在当前接触力与外载 $r_h$ 下的整环位移。固定 $r_h$ 时，

$$
Z_{h,f}=2\pi h\left[i\beta K+(i\alpha-2\omega_h)M\right],\qquad
\partial_f(10^6 B_c y_h)=-10^6 U_{h,c}^{T} Z_{h,f} y_h .
$$

$B_c$ 只取每个接头功共轭的前两个端口，$U_{h,c}$ 取相应的输入列。这里实对称的 $K,M$ 配比例阻尼使 $Z_h^T=Z_h$，所以用普通转置。第三个输入和观测端口并不共轭。若加入陀螺力或非互易耦合，必须另求左侧传递关系。

在最低点 $\theta_j$ 唯一且非退化时，$\partial_\theta N_j^*(\theta_j)=0$，因此移动最低点不产生一阶附加项。令 $v(\theta)$ 为 Fourier 基，

$$
g_{j,\bar p}=b_j+k_n v(\theta_j)^T q_{n,j,\bar p},
\qquad g_{j,f}=k_n v(\theta_j)^T q_{n,j,f},
\qquad
\frac{d\bar p_c}{df}=-\frac{g_{j,f}}{g_{j,\bar p}}.
$$

最后一式只用于单个接头控制边界且 $g_{j,\bar p}>0$ 的一侧。接头切换、并列最低点和折点处不应外推。程序在括区高侧计算斜率。若低侧有多个接头打开，`slope` 留空。

## 切线预测之后必须实算两侧

这个网格的轴向与法向耦合很弱。先在全闭合假设下暂时忽略轴向滑移对法向的影响，用基频法向块给出起点

$$
z=(I+k_nG_{nn,1})^{-1}G_{nd,1}a,\qquad
\widehat p=\max_j k_n |z_j|/b_j .
$$

$d$ 表示驱动端口，$a$ 是逐叶 EO4 载荷。两种方法都用相同的闭合初值，在 $1.06\widehat p$ 用完整摩擦接触方程建立全闭合锚点。后续计算保留轴向和法向的耦合。

- **二分基线**在 $0.95\widehat p$ 实算开口状态。每次取区间中点，从当前闭合解出发迭代，直到区间宽度不超过 $2\times10^{-5}\widehat p$。某一步未收敛即记为失败。
- **压缩切线**在闭合锚点预测 $\bar p_*=\max_j(\bar p-g_j/g_{j,\bar p})$，随后在 $\bar p_*(1\pm10^{-5})$ 重新求解。非正导数、预测越界或两侧未夹住分离，均保留失败，不自动改换算法。
- **共同检查**要求高侧 $g_j$ 全部为正，低侧最小值为负且出现正的分离时长。全部位移系数跨区间的最大变化，除以 $\max(1\,\mu\mathrm m,\|q_{\mathrm{high}}\|_\infty)$ 后不得超过 $0.002$。从低侧再回高侧，最大系数差不超过 $10^{-6}$ µm。另从外载响应冷启动低侧，将一致、不同解和失败分别保存在 `cold_status`。冷启动只提供独立的解支线索。

每次成功求解还需通过[全阶节点回代与周期功核验](contact.md)。接头残差小于 $10^{-9}$ µm，保留谐波上的整环相对残差小于 $10^{-8}$，周期功相对差小于 $10^{-7}$。这些检验不约束被截去的更高时间谐波。

## 双向扫频与谐波收敛

在固定预压的三种初值试验中，`cold` 每个频率从外载响应出发，`up` 和 `down` 分别按频率升序和降序传递上一解的全部系数。某一点失败，保留原误差，下一点从外载响应重启，并设置 `restart`。相邻成功点之间仍可能跳支。

下表以 $H=3$ 检查均匀及八种环移。仅在两侧都成功时，比较全部接头、所有谐波、正余弦、轴向与法向的最大实系数差。超过 $10^{-6}$ µm 记作命中不同的离散解。

| 频率 / Hz | 固定平均预压 | 工况数 | 冷启动失败 | 正扫失败 | 反扫失败 | 正反均成功 | 其中解不同 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2660 至 2740，每 5 Hz | 0.10 N | 153 | 0 | 0 | 0 | 153 | 0 |
| 3160 至 3500，非均匀网格 | 0.50 N | 198 | 36 | 36 | 13 | 149 | 49 |

高频段的 9 组排列在 3300、3320、3340、3360 Hz 均未能从冷启动或正扫收敛，反扫可达。3220 Hz 时反扫的 9 组全部失败，3160 Hz 反扫另有 4 组失败。全部 9 组在 3240、3260、3270、3280、3290 Hz 处正反解不同，3180 Hz 另有 4 组。即使某点从一个方向求解成功，也不能据此补齐另一个方向的空缺。

另一项独立的实验是从高预压一侧计算边界。在上述 351 个样本中，每个局部边界都通过两侧实算与回算。低侧另从外力响应出发时，340 个命中同一解，10 个失败，1 个得到不同的解，后者发生在 3160 Hz、移 6 格、平均预压约 0.279756 N。此处的低侧预压随边界而变，区别于表中的 0.50 N。

另外用同一组 22 个高频点和相同的扫频次序，复算均匀及移 1 格两种排列。每阶有 44 个工况。H3、H5、H7 均有 8 次正扫失败、3 次反扫失败，正反解不同的 11 个工况也相同。对于两种方向上各阶均成功的 77 组对应结果，H3 与 H7 的最大轴向幅值差不超过 0.000693 µm，最大分离占比差不超过 0.0187 个百分点。三阶下观察到的分离差异在加阶后仍然存在。这里只按方向与相同的扫频路径配对，下面再用升降阶回程核验代表点。

### 接头切换与两种观测量

| 频率 / Hz | 均匀预压临界值 / N | 首开接头 | 移 1 格临界值 / N | 首开接头 | 移 1 格固定预压下正扫 / 反扫的最大分离占比 |
|---:|---:|---:|---:|---:|---:|
| 2690 | 0.089956 | 5 | 0.099951 | 5 | 0 / 0 |
| 2700 | 0.091119 | 5 | 0.101243 | 5 | 5.056% / 5.056% |
| 3200 | 0.497996 | 5 | 0.553329 | 5 | 20.607% / 20.607% |
| 3240 | 0.434750 | 7 | 0.472554 | 7 | 0 / 47.831% |
| 3290 | 0.525209 | 7 | 0.570880 | 7 | 18.070% / 44.295% |
| 3340 | 0.861007 | 7 | 0.935877 | 7 | 未收敛 / 40.280% |
| 3420 | 6.386137 | 3 | 6.652226 | 3 | 32.708% / 32.708% |
| 3500 | 0.700185 | 3 | 0.732780 | 7 | 21.211% / 21.211% |

只移动预压也能改变高频段先分离的接头。3420 Hz 处八种环移得到的临界预压范围是 6.273 至 7.096 N。这里只有离散频点，不能把这行数据视为真正的极大值。

### 升阶时保留原解，再独立降阶

`harmonic_path` 在同一个频率和预压下沿 $H=3,5,7,\ldots,15$ 逐级补零，用上一阶解初始化。再沿原路逐级截断回 $H=3$。每次都重新解非线性方程，记录位移共同阶次上的最大改变量、分离占比变化与同阶返回误差。升阶或降阶失败即停，并保留失败行。为了检查低阶残差看不见的部分，把低阶解补零至 $H_{\max}$，事件积分重新投影接触力，评估

$$
e_{\mathrm{out}}(H)=\max_{H<h\leq H_{\max}}\max_i
   \left|[G_{c,h} F_h(q_{\leq H},\bar p)]_i\right| .
$$

本例外载只有基频，所以截断阶次之外没有直接驱动。这里取复幅值的模，单位 µm。`omitted_residual` 表示被省略方程的残差，不能把它当作响应误差上界。到最高阶时没有更高阶可供检查，返回空值。

从均匀预压和移一格两种排列的正、反扫各取 3240 与 3290 Hz 的已有解。下表只列均匀预压 0.5 N 的结果。

| 频率与初值来源 | H3 分离占比 | H7 分离占比 | H15 分离占比 | H15 最大轴向幅值 / µm | H15 整环摩擦耗能 / µJ |
|---|---:|---:|---:|---:|---:|
| 3240 Hz 正扫 | 0 | 0 | 0 | 0.892759 | 0.970684 |
| 3240 Hz 反扫 | 47.69122% | 47.68554% | 47.68573% | 0.872819 | 2.817254 |
| 3290 Hz 正扫 | 10.64505% | 10.64483% | 10.64527% | 0.797696 | 0.153304 |
| 3290 Hz 反扫 | 43.93467% | 43.93697% | 43.93740% | 0.763975 | 0.412043 |

在 3240 Hz，最大轴向幅值只差约 2.2%，反扫解的摩擦耗能却约为正扫解的 2.90 倍。反扫解的 $e_{\mathrm{out}}$ 从 H3 的 0.01585 µm 降到 H7 的 0.000993 µm，H13 仍有 0.000573 µm。3290 Hz 的正扫解在 H5 与 H15 的分离时间差反而比 H3 更大。增加阶数时，要核对关心的物理量，不能假定误差逐阶单调下降。

另外检查 2700 Hz、0.1 N 下移 1 格与移 5 格的冷启动解，以及 3160 Hz、移 6 格、临界低侧预压的两种初值。后者到 H15 仍有差别，从闭合状态降压时只有接头 1 开口，最大分离占比 0.14257%。从外载响应起算时接头 1、2、5、6 开口，最大分离占比 27.28666%。全部 12 条升降阶路径有 156 次求解，最大同阶回程差在 $5.16\times10^{-14}$ µm 以内，最大整环相对残差 $7.21\times10^{-10}$ 以内，最大周期功相对差 $4.90\times10^{-13}$ 以内。H15 仍是离散参照。

若只看 H13 到 H15 的最后一步，12 条路径共同阶次的最大实系数变化为 0.000183 µm，每个接头分离占比的最大变化为 0.000200 个百分点。前者和后者可能由不同的工况控制。

## 代价、灵敏度与边界频率

固定 $H=3$、移 1 格。二分和切线共用同一凝聚结果、初始估计、相对区间宽度要求及回代检查。表中括号内为非线性求解次数，含独立复查。

| 频率 / Hz | 默认二分 / N | 将二分下端改为 $0.995\widehat p$ / N | 切线预测 / N | 切线斜率 / (N/Hz) |
|---:|---:|---:|---:|---:|
| 2700 | 0.10124288（17） | 0.10124374（16） | 0.10124306（5） | +0.00013121 |
| 3340 | 下端未收敛 | 0.93588306（16） | 0.93587678（5） | +0.01383442 |
| 3420 | 6.65221377（17） | 6.65227062（16） | 6.65222595（5） | −0.26181047 |

3340 Hz 从锚点直接降到默认二分下端时，接头残差仍有 0.00408 µm。仅缩小初始降压幅度就能恢复二分，所得区间与切线实算区间重叠。失败发生在区间端点的非线性求解，不能归因于二分法本身。

在 2700 Hz 分别取 0.10 N 和 0.11 N，从一处开口及全部闭合两种状态出发，比较八个 $g_j$ 的切线与完整非线性重算的中心差分。压力步长 $10^{-6}$ N，最大导数绝对差 $8.87\times10^{-10}$。频率步长 0.005 Hz，重新凝聚两侧频率，最大差 $3.77\times10^{-10}$ N/Hz。

### 单线程计时

只计 `threshold` 调用，已缓存 2700 Hz 的 $H=3$ 柔度，计时包含接触求解、两侧检查、冷启动与反向复核、导数和全阶核验。Intel Core Ultra 9 290HX Plus，Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1，OpenMP、MKL、OpenBLAS 各 1 线程。两条路径各预热一次，随后交替先后次序测量 7 对。

| 方法 | 最短 / s | 中位数 / s | 最长 / s |
|---|---:|---:|---:|
| 二分 | 2.952 | 3.198 | 3.458 |
| 切线 | 1.084 | 1.225 | 1.332 |

中位耗时之比为 2.61。这个比值只适用于该工况的边界子问题。四组主扫描的 471 个样本中，忽略法切耦合的 $\widehat p$ 与完整切线预测的最大相对差在 $7.63\times10^{-11}$ 以内。这里闭合支上的近似极好，主要节省来自绕开多次中间预压求解。对于法切耦合明显、出现多点局部滑移或旋转的叶冠，需重新考察初值和一次切线预测能否夹住开口。若只使用 $\widehat p$，则缺少对真实分离窗口、反向解和周期功的核验。

~~~python
import numpy as np
from time import perf_counter
from research.mistuning.contact import Structure, SCATTER
from research.mistuning.contact_survey import pattern, threshold

model = Structure(SCATTER)
a, b1 = model.condense(2700, 3), pattern(1)
timings = {"bisect": [], "tangent": []}
for i in range(8):
    for method in (tuple(timings) if i % 2 == 0 else tuple(reversed(timings))):
        t = perf_counter()
        boundary = threshold(a, b1, method=method)
        dt = perf_counter() - t
        if i:
            timings[method].append(dt)
        print(method, boundary.lower, boundary.upper, boundary.solves)
for method, seconds in timings.items():
    print(method, np.percentile(seconds, [0, 50, 100]))

a = model.condense(3340, 3)
for lower in (.95, .995):
    try:
        print(threshold(a, b1, method="bisect", lower_fraction=lower))
    except ArithmeticError as exc:
        print("failed", lower, exc)
~~~

### 在固定预压下反求局部分离频率

选已知相邻频率夹住开口、单接头控制且斜率非零的局部区间。用三阶临界预压曲线的斜率校正两次，再固定原预压，分别用 H3 和 H7 在预测频率上下 0.001 Hz 全阶凝聚并直接求解。六组两端的 $g_j$ 均发生符号变化，高频端出现分离，返回低频端的最大系数差小于 $7\times10^{-12}$ µm。表内的频率是括区中心，这里只检查给定模型的离散求解误差，未量化真实机组的不确定性。

| 预压与排列 | 初始区间 / Hz | 校正后中心 / Hz | 开口接头 |
|---|---|---:|---:|
| 0.10 N，移 1 格 | 2690 至 2695 | 2690.3872 | 5 |
| 0.10 N，移 5 格 | 2695 至 2700 | 2699.0703 | 1 |
| 0.50 N，均匀 | 3280 至 3290 | 3282.2402 | 7 |

~~~python
from research.mistuning.contact import Structure, SCATTER
from research.mistuning.contact_survey import pattern, threshold

model = Structure(SCATTER)
for lo, hi, p, r in [(2690,2695,.1,1), (2695,2700,.1,5), (3280,3290,.5,-1)]:
    f, weights = lo, pattern(r)
    for _ in range(2):
        cut = threshold(model.condense(f, 3), weights)
        if not cut.slope:
            raise ArithmeticError("check active joints or a turning point")
        f += (p - cut.mean) / cut.slope
        if not lo < f < hi:
            raise ArithmeticError("left the selected interval")
    for h in (3, 7):
        a, b2 = [model.condense(f + sign*.001, h) for sign in (-1, 1)]
        left = a.solve(p * weights)
        right = b2.solve(p * weights, seed=left.state.q)
        back = a.solve(p * weights, seed=right.state.q)
        gap = abs(back.state.q - left.state.q).max()
        print(f, h, left.minimum.min(), right.minimum.min(), right.separation, gap)
~~~

## 复算

在仓库根目录运行。缓存网格后，测试不再自动下载输入。时间对照前把 OpenMP、MKL 和 OpenBLAS 线程数设为 1。

~~~bash
python -m pip install -e ".[fem]"
python -c "from papers.geometry import sector; sector(download=True)"
python -m unittest tests.test_contact_survey_rotor tests.test_mistuned_contact -v
python -m research.mistuning.contact_survey --hz 2700 3340 3420 --mean .5 --orders 3 --shifts 1 --baseline
~~~

`--mean` 只控制固定压力的响应，不改变单独计算的分离边界。命令逐行输出 JSON。下面可复算四组主扫描和一组相同频率网格的附加核对。保留原始行时请选用空的本地输出目录。

~~~python
import json
from pathlib import Path
from research.mistuning.contact_survey import survey

a = list(range(2660, 2741, 5))
b = [3160,3180,3200,3220,3240,3260,3270,3280,3290,3300,3320,
     3340,3360,3380,3400,3410,3420,3430,3440,3460,3480,3500]
bb = [3200,3240,3270,3290,3300,3320,3340,3360,3380,3400,3420,3440,3500]
cases = [
    ("axial3", a, .1, [3], range(-1,8)),
    ("radial3", b, .5, [3], range(-1,8)),
    ("axial57", a[2:-1:2], .1, [5,7], [-1,1,5]),
    ("radial57", bb, .5, [5,7], [-1,1,5]),
    # 附加核对，只改变谐波阶数，沿用相同的升降频率路径。
    ("matched", b, .5, [5,7], [-1,1]),
]
out = Path("research/mistuning/results/survey")
out.mkdir(parents=True, exist_ok=True)
for name, grid, p, orders, shifts in cases:
    with (out / (name + ".jsonl")).open("x", encoding="utf8") as stream:
        for row in survey(grid, mean=p, orders=orders, shifts=shifts):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
~~~

沿用上文的高频网格 `b`，从两个方向分别延续到 3240 Hz。这里保留通往目标频率的原始路径，每次升阶和降阶均走完整的非线性求解和全阶核验。

~~~python
from research.mistuning.contact import Structure, SCATTER
from research.mistuning.contact_survey import harmonic_path, pattern

model = Structure(SCATTER)
p = .5 * pattern(-1)
full = model.condense(3240, 15)
for frequencies in (b, b[::-1]):
    seed = None
    for f in frequencies:
        a3 = full.truncate(3) if f == 3240 else model.condense(f, 3)
        result = a3.solve(p, seed=seed)
        if f == 3240:
            for record in harmonic_path(full, p, result, range(3, 16, 2)):
                print(record)
            break
        seed = result.state.q
~~~

本例的“正扫”“反扫”指把相邻参数点的周期解作为迭代初值。没有模拟给定扫速的瞬态过程，也没有求 Floquet 乘子。两个方向一致不能说明解唯一，两个方向不同也不能据此认定存在物理跳跃、滞回或两条稳定解。
