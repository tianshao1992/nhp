# 失谐叶盘上怎样找到细小的闭合解支？

**一条频响曲线穿过某个频率多少次，取决于观察哪条解支，以及是否分辨出其中的窄折返。** 在八叶盘的 3228 Hz 处，一条贯通支给出 7 个解，再追踪四条闭合路径后共得到 27 个不同的周期解。局部一次校正的残差再小，也不能说明已找全。

[接头模型和数据](../research/mistuning/contact.md) · [分支追踪](../research/mistuning/contact_path.py) · [初值搜索](../research/mistuning/contact_starts.py) · [窄窗复算](../research/mistuning/contact_slice.py) · [时域稳定性](../research/mistuning/contact_return.md)

## 物理问题和三层误差

使用 NDCSI4-2018 的八扇区 H8 网格，共 12,480 个独立位移。沿用上面接头模型的静止结构、叶身材料散差和 EO4 外载。相邻叶冠面平均到一个切向和一个法向坐标，每处预压改为相同的 0.5 N。位移用 μm，力用 N，频率用 Hz。参数和失谐由本例设定。单滑块无法分辨同一接触面内的局部张开与微滑。

令 $x,y$ 分别为切向位移和压缩量。法向试算力与实际力是

$$
g(\theta)=0.5+0.22 y(\theta),\qquad N(\theta)=\max(0,g(\theta)).
$$

粘着时 $dT=0.1\,dx$，超过边界则滑动，$T=\pm0.3N$。分离时切力归零，重接后重新积累。以下三种细化各有不同用途。

1. **单周期内找事件。** 给定谐波系数，解出开闭、滑移和粘着切换相位，再分段计算力的谐波。时间网格过稀会漏短事件。
2. **增加保留的谐波阶数 $H$。** 即使每段力都积分正确，位移的截断仍会移动擦边与折点。只看 H3 的残差很难发现。
3. **沿解支找事件。** 弧长步长影响两个已收敛点之间能看见几次转向。可以在改变接触状态的位置重新求平衡，分段后再搜索频率折返。最后要另做时域判稳。

## 在接头端口上求解

定义 $\omega=2\pi f$，第 $h$ 阶动刚度 $D_h=K-(h\omega)^2 M+i h\omega C$。矩阵 $B$ 将接触力映射到物理坐标。令 $G_h=B^TD_h^{-1}B$，$q_h^0$ 为无接触时外力引起的端口位移，单位换算含在代码的传递函数中。组装实部和负虚部后求

$$
R_h=q_h-q_h^0+G_h F_h(q)=0,\qquad
J_{ih,jk}=\delta_{ij}\delta_{hk}I+G_{ij}(h)\frac{\partial F_{j,h}}{\partial q_{j,k}} .
$$

$I$ 代表接头的两个方向。频率导数按 Hz 求，包含外载传递和接头柔度的导数。每个频率上的线性结构只耦合相同的谐波。每个非线性接头只混合本接头的谐波。`ShroudBranch.linearize` 利用这两处稀疏性，`dense` 保留同参数下的完整实矩阵对照。

每阶按 16 个接触方向和 8 个激励方向建立局部有理 Krylov 基。静态保留柔度，1 至 3 阶用四块，更高阶用八块。局部窄窗算例在目标频率重新建高阶基，用六块。每个定频根和折点再代回原有限元平衡，检查

$$
e_R=\frac{\left(\sum_h \|D_hu_h-b_h\|^2\right)^{1/2}}{\left(\sum_h\|b_h\|^2\right)^{1/2}},\quad
e_W=\frac{|W_{\mathrm{in}}-W_C-\sum_j W_{T,j}|}{\max(|W_{\mathrm{in}}|,10^{-12})}.
$$

这里 $b_h$ 包含重算的接触力。要求 $e_R<10^{-8}$、$e_W<10^{-7}$，还要单独检查每个摩擦点的耗能。检验覆盖**保留阶次**，因此还需要升阶和时域对照。

## 找到一条支后，怎样判断回到了起点？

取 $z=[q,(f-3260)/3]$，用单位切向 $t$ 预测。校正时解增广方程

$$
\begin{bmatrix}R_q & 3R_f \\ t_q^T & t_f\end{bmatrix}
\Delta z=-\begin{bmatrix}R\\t^T(z-z_{\mathrm{pred}})\end{bmatrix}.
$$

校正不需要在折点处单独求逆 $R_q$。若预测误差过大或切向变化过快，减半步长。对闭合候选，穿过起始法平面后在该平面上重解，检查方向一致、全状态距离小于 $10^{-7}$，且单位切向内积大于 0.99。只看同频、同峰值会把不同的接头运动混在一起。

从 H3 逐次增加两阶，再在指定阶次追踪。下表的弧长步长为 0.175，闭合判断用整个状态。起点 A 在 3290 Hz，将一阶法向余弦初猜设为 $4(-1)^{j-1}$，向低频出发。B 至 D 是 3228 Hz 的独立起点，编号从零开始。

| H15 路径 | 起点 | 分辨出的折点 | 3225 Hz | 3228 Hz | 3236.34 Hz | 3240 Hz | 3260 Hz |
|---|---|---:|---:|---:|---:|---:|---:|
| 贯通 | 3240 Hz，双向 | 14 | 9 | 7 | 7 | 7 | 3 |
| 闭环 A | 3290 Hz | 20 | 6 | 14 | 10 | 8 | 6 |
| 闭环 B | 试次 97 | 4 | 2 | 2 | 2 | 2 | 0 |
| 闭环 C | 试次 169 | 10 | 6 | 2 | 2 | 2 | 2 |
| 闭环 D | 试次 182 | 4 | 2 | 2 | 2 | 2 | 0 |
| 合计 |  | 52 | 25 | **27** | **23** | 21 | 11 |

3228 Hz 的 27 组端口系数之间，最小欧氏距离为 1.005 μm，明显大于根合并阈值。在 11 个公共截面和这些路径最初分辨出的 50 个折点上，全阶回代的 $e_R$、$e_W$ 分别不超过 $7.5\times10^{-11}$ 和 $6.7\times10^{-10}$。A 上另外两个折点在下节单独核查。闭合只说明沿这条路径按同方向返回。有限次多起点和截面交点数均给出下界，无法证明在更大参数空间内与其他解支断开。

### 为什么要换一组初值？

3228 Hz 只改法向一阶振幅，在余弦和正弦方向分别试 41 次，82 次 H3 试算中 71 次失败，其余只找到同一个根。改为在 8 个接头的一阶系数上同时改变两分量和两相位，即 32 个实变量，累计前 200 次得到 19 个不同的 H3 根，85 次失败。多起点能找到另一条解支的入口，沿支追踪也能找到直接求根漏掉的交点。两种方法的失败和重复均需保留。H3 与 H15 的计数应分别比较。

## 同一个步长为何有时够用，有时会漏掉两个折点？

如果一步跨过两个转向，两个端点的 $df/ds$ 可以同号。局部例子是 $p=x^3-0.03x$，从 $x=-0.3$ 走到 $0.3$，两端斜率都为正，但 $x=\pm0.1$ 分别转向。插入 $x=0$ 后，再按转向分段，就能找回 $p=0$ 的三个交点。见[回归测试](../tests/test_section.py)。

对叶冠，沿路径监测 $m_j(z)=\min_\theta g_j(\theta;z)$。`normal_trough` 在周期端点和法向速度过零处求最小值。用试算力保留符号，直接取 $\min N$ 会把所有间歇分离都记为零。`split_sections` 在 $m_j$ 变号处按弦法平面重求解，随后 `section_events` 依次找切向变号点和定频交点。

| 闭环 A，H15 | 原延拓点 | 新增开闭边界 | 折点 | 3259.8345 Hz 的局部交点 |
|---|---:|---:|---:|---:|
| 只检查两端切向，步长 0.175 | 2251 | 0 | 18 | 1 |
| 相同步长，加接触切换截面 | 2251 | 28 | 20 | 3 |

即使步长减半到 0.0875，H15 的第一种做法仍只检出 18 个折点。分段也有局限。一个监测量在同一步内两次过零、仅相切或折返与接触状态无关时都可能遗漏。需结合局部小步和其他阶次确认。

### 两处反转窗口的升阶结果

下表每格给出局部下折与上折的频率，单位 Hz。两个窗口分别由第 7 和第 8 接头经过擦边。末位用于数值比较，不代表测量精度。

| 阶次 | 3236.34 Hz 附近 | 3259.8345 Hz 附近 |
|---|---|---|
| H3 | 3236.322338，3236.335683 | 3259.839865，3259.840931 |
| H15 | 3236.333966，3236.347355 | 3259.833763，3259.834606 |
| H31 | 3236.334222，3236.347625 | 3259.833810，3259.834655 |
| H47 | 3236.334249，3236.347650 | 3259.833812，3259.834657 |
| H63 | 3236.334252，3236.347654 | 3259.833812，3259.834657 |

第一处窗口约宽 13.4 mHz，第二处仅约 0.845 mHz。两处截面的 H3 局部求解都仅有一个交点，H15 各有三个。H3 方程本身仍能平衡。主要差别是两个折点都随阶次移动了。

第二处更难的是上折频和擦边频差约 **0.21 μHz**。一次 H3 粗校正中，把事件容差和方程容差同时设到 $10^{-8}$，得到上折 3259.84092961 Hz，而另一次擦边精校为 3259.84093107 Hz，顺序颠倒。用同一小区间把两处方程校正到 $10^{-10}$ 以内，上折为 3259.84093137 Hz，高约 0.30 μHz。代码限制了截面内部的方程容差，仍单独检查事件残差。擦边处数值给出的极短开口，应结合最小试算力与误差一起解读。

## 运行和交叉验证

先按[网格说明](disk_contact.md)准备本地数据。建议在仓库根目录设置单线程 BLAS，安装 scikit-fem。第一次可以只执行 H3 和 H15。输出到新路径时不会覆盖已有文件。

~~~bash
python -m research.mistuning.contact_starts --hz 3228 --limit 200
python -m research.mistuning.contact_path --family through --order 15 --verify --hz 3228 3240
python -m research.mistuning.contact_path --family loop --order 15 --verify --hz 3228 3259.8345
python -m research.mistuning.contact_path --family loop --order 15 --verify --hz 3228 3259.8345 --split-grazing
python -m research.mistuning.contact_path --trial 97 --order 15 --verify --hz 3228
python -m research.mistuning.contact_path --trial 169 --order 15 --verify --hz 3228
python -m research.mistuning.contact_path --trial 182 --order 15 --verify --hz 3228
python -m research.mistuning.contact_slice --orders 3 15 31 47 63 --verify
python -m research.mistuning.contact_slice --window corner --orders 3 15 31 47 63 --verify
python -m unittest tests.test_section tests.test_contact_path tests.test_event_brackets tests.test_contact_return_rotor
~~~

时域验证见[多根打靶和稳定性](../research/mistuning/contact_return.md)。例如 3258.924 Hz 附近的另一处折点有一个乘子穿过 $+1$，同时仍有约 1.06049 的扩张乘子，所以折点两侧都可能失稳。沿支校正成功与能否由自然扰动后回到该运动，回答的是不同问题。

## 计时只比较同一批状态的残差和切线

令 $g$ 为待求零点的三角多项式，$M\ge\max|g''|$。宽 $d$ 的小区间上线性插值误差不超过 $Md^2/8$。能排除零点或确认单调穿越时直接缩小括区，否则回到驻点分割。该策略仅对双精度且至少 12 阶的多项式启用。接近擦边时保留回退，见[极近双根测试](../tests/test_event_brackets.py)。

Core Ultra 9 290HX Plus，单线程 BLAS。每种方法预热一次，正反次序交替五次，表中为中位数和最小至最大秒数。H3 和 H15 从 0.35 步长的 A 环每隔 25 点取样，H47 在第一处窄窗取 6 点。先比较残差、切线和频率列，每项绝对和相对容差均取 $10^{-10}$。另有计算任务并行，H3 的小差异不宜解释成提速。

| 同一批状态 | 完整实块与驻点法 | 只利用非零块 | 再用曲率界 |
|---|---:|---:|---:|
| H3，46 点 | 1.195 [1.126, 1.407] | 1.128 [1.124, 1.233] | 1.149 [1.103, 1.187] |
| H15，46 点 | 3.243 [2.881, 3.432] | 2.506 [2.363, 2.645] | 1.681 [1.480, 1.803] |
| H47，6 点 | 4.247 [3.999, 4.628] | 2.324 [2.246, 2.556] | 0.734 [0.701, 0.910] |

以下函数给出开关方式。`branch` 是 `ShroudBranch`，`points` 是已经校正的状态数组。计时排除建基、延拓和原矩阵复核。

~~~python
from contextlib import nullcontext
from time import perf_counter
from unittest.mock import patch
import numpy as np
from nhp.forces import events

def measure(branch, points):
    times = [[], [], []]
    for repeat in range(6):
        for j in (range(3) if repeat % 2 == 0 else (2, 1, 0)):
            mode = nullcontext() if j == 2 else patch.object(events, "_bounded_cuts", return_value=None)
            call = branch.dense if j == 0 else branch.linearize
            with mode:
                t = perf_counter()
                values = [call(z) for z in points]
                dt = perf_counter() - t
            if repeat:
                times[j].append(dt)
            elif j == 0:
                ref = values
            else:
                for x, y in zip(values, ref, strict=True):
                    for s, r in zip(x, y, strict=True):
                        np.testing.assert_allclose(s, r, atol=1e-10, rtol=1e-10)
    return np.percentile(times, [0, 50, 100], axis=1)
~~~
