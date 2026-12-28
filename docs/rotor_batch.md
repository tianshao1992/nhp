# 在十万种叶片排列里筛选共振峰

同一组 22 片叶的刚度偏差有很多排列。换一次位置，失谐会重新耦合不同节径。我们想知道哪些排列值得进一步计算，并判断初筛时有没有认错主控叶片。

[原始输入](../research/full_annulus/td45.md) · [压力与结构定义](rotor_transfer.md) · [峰值导数](rotor_peak.md) · [批量凝聚](../nhp/fem/batch_band.py) · [筛查与验证](../research/mistuning/layout_batch.py) · [回归测试](../tests/test_batch_band.py)

## 一个频带只消去一次远离共振的坐标

沿用 TD‑45 的 22 叶热态失谐模型，行波定义对应代码 EO = −2。损耗系数 0.01，反馈矩阵在频带内不变。每波保留 18 个坐标，第一族 22 个共振坐标记为 $u$，其余 374 个坐标记为 $v$。对每个排列有

$$
\begin{bmatrix}D_{ll}-sI&D_{lh}\\D_{hl}&D_{hh}-sI\end{bmatrix}
\binom{u}{v}=\binom{f_l}{f_h},\qquad s=(2\pi f)^2 .
$$

矩阵随排列改变。把频带的平方角频率映射到 $s=c+rt$，$t\in[-1,1]$，设 $H=D_{hh}-cI$。用同一分解处理多列右端，

$$
H X_0=[f_h,-D_{hl}],\qquad H X_j=r X_{j-1},\qquad
v\simeq\sum_{j=0}^{6}t^j X_j\binom{1}{u}.
$$

把 $X_j$ 左乘耦合块和输出矩阵，沿频率批量求解小系统。仅在抽检时恢复全部 $v$。CPU 对照逐排列用双精度凝聚。设备端一次处理 64 个排列，在小型稠密高阶块上显式求逆，不能照搬到原始有限元稀疏矩阵。

### 什么时候不能使用低精度？

只对 $H$ 求逆时用复单精度。设其近似逆为 $P$，各列用复双精度做一次缺陷校正 $X\leftarrow X+P(B-HX)$。余下运算用双精度。对每阶保留 $E_j=HX_j-B_j$ 的各列范数，其中 $B_0=[f_h,-D_{hl}]$，$B_j=rX_{j-1}$。设 $w=(1,u^T)^T$，高阶方程残差估计为

$$
\sum_{j=0}^6 |t|^j\sum_i |w_i|\,\|E_j[:,i]\|_2
+ r|t|^7\|X_6 w\|_2 .
$$

与低阶方程残差平方和开根，再除以载荷范数。默认门槛 $10^{-8}$。只看最后一项可能漏掉近奇异高阶块的低精度误差。回归例中高阶块对角元为 1000 和 1000.01，非对角元均为 1000。即使只有 0 到 $10^{-6}$ Hz 的极窄频带，混合精度仍被拒绝，双精度通过。另一个 $2^{55}$ 量级的反例说明了 Schur 补抵消可能使小系统残差失真。开启 `recover=True`，把恢复的向量代回原投影方程。仍不满足时应缩窄频带或调整保留坐标。

## 同一批样本的时间和精度

以下计时用 4 个对照和 252 个随机排列，每个排列 251 个频点，503.76 到 553.76 Hz，间隔 0.2 Hz。CPU 为 Ryzen 9 5900X，限制一个 BLAS 线程。GPU 为 RTX 3090，CuPy 13.6.0，NumPy 1.26.4、SciPy 1.17.1。预热一轮后交替测 5 轮。每轮含排列组装、凝聚、扫频和读回峰值，前后同步设备。排除导入、扇区建基、检查与文件输出。机器同时有其他 CPU 计算。

| 筛选方法 | 最短 / 中位 / 最长，秒 | 相对该轮 CPU 中位时间 |
|---|---:|---:|
| 逐排列 CPU 双精度 | 4.804 / 5.329 / 5.447 | 1 |
| GPU 批量双精度 | 0.831 / 0.832 / 0.862 | 6.40 倍 |
| GPU 批量混合精度 | 0.778 / 0.782 / 0.808 | 6.81 倍 |

早一次三轮对照的中位数为 3.668、0.827、0.773 s，混合精度相对 CPU 为 4.74 倍。两次 CPU 负载不同。主要收益来自批量化和 GPU，单独改用低精度的增益明显小得多。两个设备版本的峰高与 CPU 相差不足 $10^{-12}$ μm。该对照没有计入整环装配、热平衡或全阶校正。

## 改变模型定义，哪些排列会被重新排序？

随机种子为 67045，三种模型都采用完全相同的十万次独立置换。保留同值叶片的置换，不专门去重。前四行是原序、逆序、升序和高低交错，统计分位数时排除。三组模型分别是

- M，对应 `mapped`，采用体插值绑定、面心压力传递、计入旋转软化的名义刚度扰动和热态参与坐标。
- H，对应 `heated`，沿用早期热态模型、共享压力和材料切线扰动。
- S，对应 `solid`，沿用改进绑定和热态切线，保留共享压力和原反馈定义。

这里联合改变多项定义。若要分离单个变量的影响，请看[压力传递与旋转项](rotor_transfer.md)。这些是同一网格上的数值模型，未使用实测散差标定。

| 模型 | 最小 | 5% | 中位 | 95% | 99% | 最大 | 原序 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M | 63.25 | 70.65 | 76.83 | 84.71 | 87.91 | 95.14 | 81.21 |
| H | 66.80 | 75.06 | 82.01 | 90.97 | 94.64 | 103.81 | 85.08 |
| S | 66.76 | 75.08 | 82.00 | 90.96 | 94.66 | 103.90 | 85.19 |

表中为各叶片和频率网格上的最大振幅，单位 μm。三批合计 300,012 次筛选，最大残差估计 $1.31\times10^{-10}$。每批还在极值、近并列和随机样本等 33 个排列上恢复投影坐标，逐频检查平衡并在两端和峰位对照原 396 阶直接法。实际投影方程相对残差最大 $1.31\times10^{-10}$，直接法抽点复响应相对差低于 $6.8\times10^{-11}$。

| 对照 | 峰高排序的秩相关 | 最低 100 个重合数 | 最高 100 个重合数 | 主控叶片不同 |
|---|---:|---:|---:|---:|
| M 与 H | 0.9443 | 46 | 73 | 13,260 |
| M 与 S | 0.9432 | 47 | 74 | 13,387 |
| H 与 S | 0.9994 | 93 | 99 | 1,233 |

即使总体分布接近，最有吸引力的一小批候选也可能改变。把任意一组的极端排列当作装配建议之前，需要明确实际偏差来源和工况。

## 只增加频率分辨率，会改判哪一片叶？

对三个模型各选原序、两个最高、两个最低以及两组最接近并列的随机排列。合并后共 14 个排列，交叉验证 42 个模型与排列组合。用 2501 点初筛和峰值导数校正，并用极点法在 5001 点识别所有可见极大值再校正。随后在投影峰频求 747,120 个独立坐标的平衡解。物理相对残差最大 $2.34\times10^{-7}$，22 个叶尖复响应相对差最大 $1.22\times10^{-5}$。没有在全部物理坐标重新寻峰。

42 例中有 5 例主控叶片随寻峰加密而改变。这批刻意挑选了难例，不能用 5/42 估计总体误判率。以 M 的第 81374 行为例，含 4 行对照、从 0 编号。0.2 Hz 网格上峰值 72.70735 μm，主控为第 5 片。连续校正后 516.63904 Hz、72.71458 μm，主控为第 13 片。全阶同频结果为 72.71370 μm，主控仍是第 13 片。

原有 `--interpolate` 在每片叶的最高网格峰左右各取两个样本，对归一化的振幅平方构造四次多项式 $P(t)$，$t$ 以步长为单位。从中心点起用四次 Newton 校正求 $P'=0$。若不满足严格凹性充分条件 $2c_2+6|c_3|+12|c_4|<0$，校正越界或测点靠近端部，就保留原样本。原始列与估计列分开存储。此估计不能替代原方程的峰值校正，也不能识别完全藏在网格之间的极窄峰。

三套模型分别检查所有插值改变主控叶片的排列、估计峰值最接近并列的 200 组、固定种子的 300 个随机排列和上述 14 组。组间重合的只计一次。这些样本在**同一个 396 阶模型**中用极点展开搜索，逐个用直接复刚度方程的驻点和曲率再验。下表中的误差只针对这个参照。

| 模型 | 去重后抽检数 | 原网格错判 / 插值后错判 | 最大峰高误差 μm，前 / 后 | 插值后最大峰频差 Hz |
|---|---:|---:|---:|---:|
| M | 515 | 41 / 0 | 0.02499 / 0.0000101 | 0.0000836 |
| H | 509 | 51 / 0 | 0.02428 / 0.0000113 | 0.0000668 |
| S | 512 | 45 / 0 | 0.02470 / 0.0000113 | 0.0000810 |

共核查 1536 组、61,308 个网格可见的局部极大值。137 次主控叶片变化均与复核一致。独立随机抽出的三组各 300 个排列，原网格分别错判 0、1、0 次。尚未对 30 万个随机工况全部做极点复核，不能据此宣称插值消除了全部误判。

### 同一片叶上的次高样本能否反超？

上面的 1536 组抽检沿用每通道只校正一个网格峰的方法。新版 `grid_peaks` 在同一通道内保留每个网格可见的局部极大值，先逐峰校正，再跨通道比较。距边界不足两个步长、未通过凹性或斜率检查的点不参与校正。原始最高样本始终保留。相同高度的离散候选按频率先后取第一个。原始扫频和不开启插值的路径保持不变。此前那批整盘统计没有按新方法重算。

取合成对角模型，$\lambda_j=(2\pi f_j)^2$，$f_j$ 依次为 517.0358874474507、540.1962583723621、528.96 和 1700 Hz。前三阶载荷分别为 $10^{-6}\lambda_j$，最后一阶为零。损耗因子为 0.01，保留前三阶。第一个测点观察 $x_1+1.0047380489345275x_2$，第二个观察 $1.0270139202681972x_3$。逐阶响应为

$$
x_j(f)=\frac{b_j}{(1+0.01i)\lambda_j-(2\pi f)^2}.
$$

在 503.76 至 553.76 Hz 之间等距取 251 点。对照直接传递函数的驻点 $\operatorname{Re}(y'\bar y)=0$ 和负曲率。未受激的高阶坐标完全解耦，本例只隔离选峰误差。

| 方法 | 第一个测点的峰频 Hz | 第一个测点的峰高 μm | 全局主控测点 |
|---|---:|---:|---:|
| 只细化最高样本 | 516.759926 | 102.683422 | 2 |
| 细化网格可见局部峰 | 540.460008 | 102.719281 | 1 |
| 驻点复核 | 540.460000 | 102.719362 | 1 |

第二个测点峰高为 102.701392 μm。原方法精确地找到了左峰，却漏掉更高的右峰。在 51、101、126、201、251、401、501、1001 点八种网格中，选对第一测点峰区的次数由 5 增到 7，选对主控测点的次数由 6 增到 8。51 点时仍选错峰区。将两测点峰高调到相对差约 $2\times10^{-7}$ 时仍可能错判，需加密或直接求驻点。

新增一次邻点比较、按候选数计算的五点校正，以及与振幅数组等大的双精度暂存区。CUDA 对每个候选写入独立频点，再对每个通道取最大值。用 `python -m unittest tests.test_batch_band` 复算双峰、等高、边界、极端尺度和复位移对照。该合成例没有验证真实叶盘中全部排列的排序。

## 复算

按 TD‑45 的说明在本机准备获准使用的原包。进入仓库根目录，输出目录请使用未占用的文件名。

~~~bash
python -m unittest tests.test_batch_band tests.test_condensed_band
python -m research.mistuning.layout_batch --solver pardiso --model mapped --count 252 --timing --mixed
for model in mapped heated solid; do
  python -m research.mistuning.layout_batch --solver pardiso --model "$model" --count 100000 --mixed --interpolate --verify --output "research/mistuning/results/$model.npz"
done
~~~

计时调用 `benchmark(..., repeats=5)` 可做五轮。默认三轮。`--verify` 只验证每个模型自己的候选。复核上表的跨模型检查时，按下面的程序取三个列表的并集，对每种模型分别调用 `verify_candidates`。

~~~python
from pathlib import Path
import numpy as np
from research.mistuning import layout_batch as batch, reduction, rotating

folder = Path("research/mistuning/results")
cases = {}
for name in ("mapped", "heated", "solid"):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
        cases[name] = {key: z[key] for key in z.files}
ids = sorted(set().union(*(batch.shortlist(row) for row in cases.values())))
for name, row in cases.items():
    np.testing.assert_array_equal(row["patterns"], cases["mapped"]["patterns"])
    part, d, gas = rotating.prepare("pardiso", mapped=name == "mapped", solid_tie=name == "solid")
    basis, free = reduction.reduce(part, len(d), solver="pardiso", steps=4)
    batch.verify_candidates(part, basis, free, gas, row["patterns"], row, "pardiso", ids)

    # Recheck interpolation in the same projected model, without a new FE solve.
    from research.mistuning.peak_gradient import pole_check
    from nhp.fem.mistuning import blade_peak

    matrix = gas.project(part, free)
    change = np.flatnonzero(row["blade"] != row["estimated_blade"])
    random = np.random.default_rng(492).choice(np.arange(4, len(row["peak"])), 300, replace=False)
    gap = row["estimated_peak"] - row["estimated_second"]
    close = 4 + np.argsort(gap[4:])[:200]
    for i in np.unique(np.r_[ids, change, random, close]):
        delta = row["patterns"][i]
        result, count = pole_check(basis.system(delta, rotating.EO), matrix, with_frequency=True)
        amp, j, hz = result
        p = blade_peak(basis, delta, rotating.EO, rotating.LOSS, int(j), hz, feedback=matrix)
        assert abs(p.amplitude / amp - 1) < 1e-7
        print(name, i, count, int(j + 1), row["estimated_blade"][i], row["estimated_peak"][i] - amp)
~~~
