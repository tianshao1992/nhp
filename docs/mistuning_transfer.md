# 八叶盘预压失谐，怎样少做一半稀疏分解

[八叶盘模型与网格](disk_contact.md) · [整环求解](../papers/mistuning.py) · [回归测试](../tests/test_shroud_mistuning.py)

**八个接头的预压可以各不相同，为什么只需求五组结构柔度？** 预压进入接触力，当前算例的各叶片质量和刚度仍然相同。先解开口叶冠的线性结构，再把响应变回八个物理接头，分别算每个接头在一周期里的分离、粘着和滑动。这样既能利用结构的周期性，又能保留各叶片不同的响应。

这里使用 [NDCSI4-2018 case 1](https://github.com/jenovencio/NDCSI4-2018/tree/cfa8da853e86cf47ac55d5d4d34b5b9080eb1c02/cases/case_1) 的 H8 网格。扇区约束后 1560 个结构自由度，内孔固支，静止，EO4 载荷，双精度，每个叶冠接头只保留面积平均的轴向滑移和法向压缩。预压离散是人为给定的工况。文中速度和精度限于这个公开算例。

## 一次求解两个行波

设空间阶次 $n=0,\ldots,7$，相邻扇区的相位差为 $n\pi/4$。周期边界变换和投影后的结构矩阵为

$$
T_n=T_0^{\mathrm{base}}+e^{-i n\pi/4}T_1^{\mathrm{base}},\qquad
K_n=T_n^H K T_n,\qquad M_n=T_n^H M T_n .
$$

上标 $H$ 表示共轭转置。原扇区的 $K,M$ 为实对称矩阵，因此反向行波有 $K_{-n}=K_n^T$ 和 $M_{-n}=M_n^T$，下标按 8 取余。对时间谐波 $h$，角频率 $\omega=2\pi h f$。Rayleigh 阻尼下，

$$
Z_n(\omega)=(1+i\beta\omega)K_n+(i\alpha\omega-\omega^2)M_n,
\qquad Z_{-n}(\omega)=Z_n(\omega)^T .
$$

反向行波对应**同一个正时间频率**。若取共轭转置，阻尼项的虚部会反号，力与位移的相位关系也会改变。

将轴向相对位移、法向压缩、外载分布和轴向测量依次放在四行矩阵 $P_n$ 中。由 $P_{-n}=\overline{P_n}$ 得到以 µm/N 为单位的柔度

$$
G_n=10^6 P_n Z_n^{-1}P_n^H,\qquad
G_{-n}=10^6\overline{P_n}(Z_n^T)^{-1}P_n^T=G_n^T .
$$

代码用一次稀疏分解求四列右端。输入和输出的第三个端口不同，因此**先转置完整的四端口矩阵，再挑选行列**。提前裁成三行三列再转置会把测点当成激励。两个错误都在小矩阵测试中给出可复算的反例。

~~~python
# 0, 4 自配对，1 ↔ 7、2 ↔ 6、3 ↔ 5 共用分解
out[h, n] = g[[0, 1, 3], :3]
if n not in (0, 4):
    out[h, 8 - n] = g.T[[0, 1, 3], :3]
~~~

| 工作量 | 原算法 `reciprocal=False` | 默认 `reciprocal=True` |
|---|---:|---:|
| 每个动刚度矩阵的右端数 | 3 | 4 |
| 首频点柔度稀疏分解次数，含静力项 | $8(H+1)$ | $5(H+1)$ |
| 后续每频点，$H=3$ | 32 | 15 |
| 首次准备 48 阶扇区模态 | 8 组 | 0 组 |

这里 $H$ 是最高时间谐波阶数。计数只含柔度求解，原算法初始化模态的分解另计。两条路径都使用全阶稀疏矩阵，未做模态截断。默认路径缓存五组质量、刚度、端口和静力柔度，合计约 9.5 MiB 数组存储，未计基础网格、Python 对象和临时分解。动态项随频率重算。缓存限于本例固定的结构和端口。

## 先确认同一周期解，再计时

每个接头预压为 $p_j=0.5(1+s d_j/100)$ N，$d$ 取代码中的 `DIRECTION`，$s=10$ 表示沿这个方向扰动 10 个百分点。设 $q$ 为整环相对位移的 Fourier 系数，$q_0$ 为开口响应，$G$ 为从行波变换回物理接头的接触柔度。事件积分给出力 $F$ 及其导数。两种方法复用同一个 `Ring.solve`，

$$
R(q,p)=q-q_0+G F(q,p)=0,\qquad
(I+G F_q)\frac{\partial q}{\partial p}=-G F_p .
$$

在同一切线上一起解出八列预压灵敏度，再对各叶轴向基频幅值 $A$ 求导。采用相同初值流程，先从开口响应求均匀预压解，再以它为初值求离散预压解。非线性求根容差为 $10^{-11}$，另要求 $\|R\|_\infty<10^{-9}$ µm。下表覆盖 2700 和 2800 Hz 两个固定频点，各取 $H=3,5$。误差取四个工况的最大值，柔度相对差按全部复系数的二范数计算，其余差值逐元素取绝对值。

| 核对量 | 实测上界 |
|---|---:|
| 全部行波和谐波的柔度相对差 | $6.0\times10^{-13}$ |
| 整环位移系数差 | $2.0\times10^{-13}$ µm |
| 逐叶基频幅值差 | $4.7\times10^{-14}$ µm |
| $8\times8$ 幅值灵敏度矩阵差 | $2.4\times10^{-13}$ µm/N |
| 两种方法的离散预压解残差 | $1.4\times10^{-13}$ µm |

独立检查中，`compare` 在均匀预压点沿 $d$ 正负各扰动 0.01 个百分点，重新求解后作中心差分。两个频点 $H=3$ 的 $dA/ds$ 与解析值相差最多 $3.5\times10^{-12}$ µm/百分点。该检查局限于选定方向，表中另直接比较了 64 个偏导数。

| 固定频率 | 最大响应叶片，编号从 1 开始 | 离散预压最大幅值，$H=3$ | $H=5$ | 增阶后逐叶幅值最大变化 |
|---|---:|---:|---:|---:|
| 2700 Hz | 5 | 32.62719 µm | 32.63254 µm | 0.00590 µm |
| 2800 Hz | 1 | 4.45874 µm | 4.45807 µm | 0.000672 µm |

增阶带来的差异明显大于互易变换的浮点误差。最大响应叶片在两频点不同，这里没有搜索共振峰。两档谐波对照也不能证明谐波完全收敛、周期解唯一或该解稳定。

## 计时范围

Intel Core Ultra 9 290HX Plus，Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1、scikit-fem 12.0.2，OpenBLAS 和 OpenMP 单线程。预热各路径一次，交替先后顺序测七对。每次包含两个频点，$H=3$。表中为秒，中位数后附最小值至最大值。

| 两频点合计 | 八个行波分别计算 | 五个行波互易和静力复用 | 中位耗时之比 |
|---|---:|---:|---:|
| `kernels` 生成柔度 | 0.871（0.851–0.928） | 0.412（0.405–0.428） | 2.12 倍 |
| `compare` 完整核对 | 1.764（1.611–1.869） | 1.206（1.183–1.413） | 1.46 倍 |

`compare` 每频点求单扇区、调谐整环、离散预压整环以及两次差分扰动响应，共五次非线性求解，包含解析灵敏度和柔度生成。节省的时间来自线性结构部分，事件积分和整环非线性求解保持原样。上述计时不包含首次装配、模态准备和读网格的时间，也没有比较 GPU。

## 最小复算

在仓库根目录运行，首次按固定版本获取公开网格。已有缓存可跳过第二行。未准备网格时依赖实网格的测试会跳过。

~~~bash
python -m pip install -e ".[fem]"
python -c "from papers.geometry import sector; sector(download=True)"
python -m unittest tests.test_shroud_mistuning tests.test_shroud_worst -v
~~~

下面代码先核对目标量，再在同一进程交错计时。设置线程数要早于导入数值库。

~~~python
import os
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from time import perf_counter
import numpy as np
from papers.mistuning import DIRECTION, Ring, compare, kernels

frequencies = (2700, 2800)
for hz in frequencies:
    amplitudes = []
    for H in (3, 5):
        a, b = (kernels(hz, H, reciprocal=flag) for flag in (False, True))
        print(hz, H, "kernel", np.linalg.norm(a - b) / np.linalg.norm(a))
        states = []
        for kernel in (a, b):
            ring = Ring(kernel)
            base = ring.solve(np.full(8, 0.5))
            states.append(ring.solve(0.5 * (1 + 0.1 * DIRECTION), base.q))
        old, new = states
        print("residual", old.residual, new.residual)
        for field in ("q", "amplitude", "sensitivity"):
            print(field, np.max(abs(getattr(old, field) - getattr(new, field))))
        print("largest", new.amplitude.argmax() + 1, new.amplitude.max())
        amplitudes.append(new.amplitude)
    print("H3 to H5", np.max(abs(amplitudes[0] - amplitudes[1])))
    _, slopes = compare(hz)
    print("FD", max(row["abs_error_um_per_pp"] for row in slopes))

for method in (kernels, compare):
    times = {False: [], True: []}
    for i in range(8):
        for flag in ((False, True) if i % 2 else (True, False)):
            start = perf_counter()
            values = [method(f, reciprocal=flag) for f in frequencies]
            if i:
                times[flag].append(perf_counter() - start)
    for flag, runs in times.items():
        print(method.__name__, flag, np.median(runs), min(runs), max(runs))
    print("speedup", np.median(times[False]) / np.median(times[True]))
~~~

## 使用边界

- 改变接头预压可以复用结构柔度。若预应力改变了几何刚度，需要重新判断结构是否仍然周期并重新构建结构矩阵。
- 存在陀螺项、非互易气动力或非对称线性算子时，先验证 $Z_{-n}=Z_n^T$。不成立时须独立求各空间阶次。`reciprocal=False` 保留当前静止模型的直接基线，没有加入旋转项。
- 逐叶材料或几何变化使 $M,K$ 失去周期性时，连八个行波独立求解的假设也会失效。应采用整环有限元或引入失谐耦合的降阶模型。面积平均接头也不能分辨局部微滑，相关误差见[接触面分区](shroud_patches.md)。
