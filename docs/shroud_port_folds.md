# 找到折点时，有限元端口是否每列都要算？

[相位延拓与三根](shroud_branches.md) · [分布式叶冠](shroud_patches.md) · [方向校正](../nhp/fem/directional.py) · [算例脚本](../papers/2018_instability_boundary/port_folds.py) · [回归测试](../tests/test_shroud_port_folds.py)

**检查折点，单看频率容易误判精度。** 二倍加密的 NDCSI4-2018 八叶盘，补上当前净载荷对应的全阶响应后，低频折点与全端口解只差 $3.67\times10^{-10}$ Hz，但位移谐波系数最大差值仍为 $2.23\times10^{-4}$ µm。每阶多算一个沿解支的载荷变化方向，位移差就降至 $5.15\times10^{-10}$ µm。下面给出原因、适用条件和复核方法。

## 一个频率，一组端口方向

沿用[同一 EO4 算例](shroud_branches.md)，预载 0.31 N，H7，每个闭合弧分 128 个间隔，双切向库仑圆与法向分离不变。叶冠有 $m$ 个节点对，矩阵 $B$ 包含 $3m$ 行位移跳量和最后一行驱动。给定第 $h$ 阶动态刚度 $Z_h$，在对应的奇、偶约束下定义

$$
G_h=10^6 B Z_h^{-1} B^\mathsf T,\qquad
\ell_h=\begin{bmatrix}-F_h(q,P)\\\mathbf1_{h=1}\end{bmatrix},\qquad
R_h=q_h-[G_h\ell_h]_{1:3m}.
$$

力用 N，位移用 µm，最后一项是基波的单位驱动。全端口法要计算 $3m+1$ 列，便于复用到任意新载荷。若只在某个点附近校正，先用同相、反相两套精确静柔度和各 48 阶模态构成

$$
\widetilde G_h(f)=G_h(0)+G_{48,h}(f)-G_{48,h}(0).
$$

用这个模型扫法向相位 $\varphi$，得到三个同频解、两个折点和一个法向峰的预测。只在这些目标附近校正。直流的柔度已经精确。对每个动态谐波，从预测点抽取两列

$$
L_h=\left[\ell_h,\ \frac{d\ell_h}{d\varphi}\right],
\qquad \frac{d\ell_h}{d\varphi}=
\begin{bmatrix}-D_qF_h\,q_\varphi\\0\end{bmatrix}.
$$

这里对**载荷**求导，频率造成的动刚度变化另由 $R_f$ 表示。本例摩擦律与速度无关，若接触力还显含频率，其导数要一并计入。三根频率相同，可以把三对方向合并。先按每列最大模缩放，用奇异值分解得到正交基 $U$，保留相对奇异值大于 $10^{-12}$ 的方向。对这 $r$ 列用同一稀疏分解回代，记 $Y=G_h U-\widetilde G_h U$。

## 为什么要保持复对称？

阻尼使 $G_h$ 为复数。此例端口为实数，动刚度满足转置对称，因而 $G_h^\mathsf T=G_h$。直接加 $YU^\mathsf H$ 可以修正载荷方向，却可能破坏互易性。采用

$$
\Delta=YU^\mathsf H+(YU^\mathsf H)^\mathsf T-
\overline U\,(U^\mathsf T Y)\,U^\mathsf H.
$$

$U^\mathsf H U=I$，而 $U^\mathsf T Y$ 是复对称矩阵。因此 $\Delta U=Y$、$\Delta^\mathsf T=\Delta$，且秩至多 $2r$。实现中将允许范围内的转置不对称舍入误差取平均。这里 $\mathsf H$ 表示共轭转置，$\mathsf T$ 只转置，不可互换。

```python
from nhp.fem.directional import directional_receptance
from papers.disk import factor

# B 含驱动行，loads 为当前谐波的净载荷和相位导数
with factor(Z, solver) as solve:
    def action(U):
        return 1e6 * (B @ solve(B.T @ U))

    G_local, nrhs = directional_receptance(G_guess, loads, action)
```

这一步只修正指定子空间。若只有第一列，平衡方程在预测状态上得到校正，折点切线方程 $R_q q_\varphi=0$ 仍会用到未核准的方向。低频折点附近 $f_\varphi=0$，位移沿切线漂移对频率的影响从高阶才开始，频率差很小并不奇怪。第二列还约束了沿支切线所需的接触反力变化。法向峰则有 $A_\varphi=0$，仍需检查 $R_f$ 和邻点。

## 一次改变一个因素

以下在同一预测点比较三种校正。全列参照重新计算每个端口的响应。单方向从全列参照取当前载荷作用，双方向另用有限元直接解窄载荷块。各自在同一局部频率增量模型中再次定位极值。表中误差为所有叶冠节点对、三个方向及全部谐波实系数相对全列参照的最大绝对差，单位 µm。

| 网格 | 驻点 | 只用净载荷 | 净载荷加切线 |
|---:|---|---:|---:|
| 1 | 低频折点 | $8.13\times10^{-5}$ | $4.73\times10^{-10}$ |
| 1 | 高频折点 | $1.12\times10^{-7}$ | $9.55\times10^{-12}$ |
| 1 | 幅值峰 | $3.16\times10^{-6}$ | $3.53\times10^{-11}$ |
| 2 | 低频折点 | $2.23\times10^{-4}$ | $5.15\times10^{-10}$ |
| 2 | 高频折点 | $1.44\times10^{-7}$ | $1.66\times10^{-11}$ |
| 2 | 幅值峰 | $2.57\times10^{-6}$ | $2.13\times10^{-10}$ |
| 3 | 低频折点 | $2.78\times10^{-4}$ | $1.50\times10^{-9}$ |
| 3 | 高频折点 | $1.37\times10^{-7}$ | $6.88\times10^{-12}$ |
| 3 | 幅值峰 | $3.66\times10^{-7}$ | $2.25\times10^{-10}$ |

还可以把局部校正得到的切线，代回相同预测频率处的全列锚点模型。在当前解处重新组装它的 $R_q$ 和 $R_f$，定义

$$
E=\frac{\|R_q q_\varphi+R_f f_\varphi\|_\infty}{\|q_\varphi\|_\infty}.
$$

原网格低频折点只用净载荷时 $E=1.42\times10^{-7}$，加入切线后为 $1.90\times10^{-12}$。二倍加密的对应值为 $2.51\times10^{-7}$ 和 $3.68\times10^{-12}$。这一步使用同一模态增量，不对整个频带的切线精度作保证。命令参数 `--compare all` 会分别输出 `load_error` 和 `tangent_error`。

在同频三根处，单方向也能很好地复核位移，增加切线未必继续降低舍入误差。在原网格，静柔度加模态增量直接预测的高幅根为 24.8096773 µm，局部校正后为 24.8095800 µm。三根和三个极值均再按实际净载荷逐谐波回代，要求位移跳量误差小于 $2\times10^{-9}$ µm，场残差上界小于 $10^{-6}$ N，周期能量差小于 $10^{-6}$ µJ。极值还要检查相邻点、全阶频率导数，以及增减 $10^{-5}$ N 预压后重求极值的差分。中间曲线只用于预测。

## 省下多少回代？

H7 下，三个同频解共享一次校正，每阶最多六列。三个极值各自每阶最多两列。只看构造四个动态锚点所用的右端项列数，全端口法需 $4\times7(3m+1)$ 列，方向校正最多 $7(6+3\times2)=84$ 列。若叶冠有 256 对节点，则为 21,532 列和 84 列。静力部分全端口法另有一次直流映射，方向校正用两套静力映射。包含这部分后分别为 22,301 和至多 1,622 列。这里不含模态提取、曲线预测和独立核验。

**列数比不能直接当作加速比。** 每个不同的动态刚度仍然需要分解，两种方法均保留完整的局部端口矩阵。若重复扫很多互不相关的载荷、接触模式突然改变或点离预测位置很远，应重新选择方向或重算全端口。该公式也不适用于一般陀螺系统。有限列检查无法证明所有端口都互易。

## 为什么耗能变了，法向折点却几乎不动？

另取原网格 H7 的**全端口**锚点，固定预载和其他参数，只加密每个闭合弧的切向间隔数 $n_\theta$。每档都重新平衡、定位折点、回代场，并重新计算预压导数。128、256 和 512 个间隔下，高、低频折点分别约为 3247.84018335 和 3219.58346206 Hz，导数为 429.180714 和 58.066152 Hz/N。三个网格的频率跨度不到 $6\times10^{-11}$ Hz，导数跨度不到 $5\times10^{-8}$ Hz/N。这只是同一离散模型的数值重复性。

| 每弧间隔 | 高频折点耗能 µJ | 低频折点耗能 µJ | 倾斜 2° 后的高频折点 Hz | 倾斜 2° 后的低频折点 Hz |
|---:|---:|---:|---:|---:|
| 128 | 0.05107208 | 0.24837795 | 3245.36043947 | 3218.77517834 |
| 256 | 0.05109035 | 0.24839066 | 3245.36050680 | 3218.77522357 |
| 512 | 0.05109500 | 0.24840285 | 3245.36051960 | 3218.77523419 |

先用旧解 $q_{128}$ 分别重投影两种网格。法向力在同一闭合区间上解析积分，差为零。高频折点的轴向力谐波差达到 $1.31\times10^{-6}$ N，代入新方程的轴向残差达到 $1.53\times10^{-5}$ µm。重新校正后轴向位移系数改变 $1.75\times10^{-5}$ µm，说明原状态确实需要更新。

再看传递路径。令 $W=w^\mathsf T\otimes I_3$，只取接触行列。原网格第二个开口模态为 2989.716 Hz，其面积平均法、径、轴分量的绝对值约为 $22.13,\ 7.86\times10^{-4},\ 1.13\times10^{-10}$。高频折点的 $|W G_1 W^\mathsf T|$ 第一行约为 $[7.699,\ 2.76\times10^{-4},\ 1.36\times10^{-11}]$ µm/N。实际节点剪力不均匀，进一步将全部剪力差投回，平均法向基波残差 $|(W G_1\Delta F_1)_n|$ 也只有 $3.90\times10^{-13}$ µm。摩擦功直接取决于两切向的力和位移，折点频率则受法向主导，剪力反馈很弱。不能仅凭折点频率判断滑移耗能已收敛。

最后两列是专门设计的耦合对照。固定结构和外载，在每个接触点将法向朝轴向倾斜 $\eta=2^\circ$，轴向同步旋转以保持正交，原有法向和切向刚度继续沿新的局部方向施加。这样改变了接触方向。高、低频折点随加密分别移动约 $8.01\times10^{-5}$ 和 $5.58\times10^{-5}$ Hz，低频折点预压导数从 57.594927 变到 57.595319 Hz/N。三档均通过独立有限元复核。这个虚拟对照不代表原网格的实体叶冠斜面。

可用以下独立片段复算。先在原始方向上扫相位，利用原折点附近的相位区间重新求根。最后一行驱动力保持不变。同步修改监测行，使独立场检查使用新的第二切向。原算例对全粘初值的滞后角有专门检查，因此不在旋转后的接头上直接调用整条原始扫相位流程。

```python
from dataclasses import replace
from importlib import import_module
from math import tau
import numpy as np
from scipy.sparse import block_diag, kron, eye
from papers.shroud import Anchor, Law, sectors, surface

b = import_module("papers.2018_instability_boundary.distributed_folds")
solver = "scipy"
hz, _ = b.reference(1, solver)
frames, area, x = sectors(1)
surf = surface(x, area, 0)
modes = [frame.modes(solver) for frame in frames]

def direct(pair, f):
    return [pair[h % 2].direct(tau * h * f, solver) for h in range(8)]

law = Law(0.22, 0.10, 0.31, 0.30, samples=128)
base = Anchor(surf, law, direct(frames, hz), modes, hz)
path = b.scan(base, base.balance(hz).solve().displacement)
seeds = b.events(base, path, lambda p: p.tangent[-1])

for angle in (0, 2):
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    T = block_diag([kron(eye(len(area)), rotation), eye(1)], format="csr")
    pair = []
    for frame in frames:
        B = T @ frame.ports
        pair.append(replace(frame, ports=B, axial=0.5 * area @ B[2:-1:3]))
    rotated = replace(base, base=[T @ a @ T.T for a in base.base],
                      modes=[(lam, T @ v) for lam, v in modes])
    for kind, seed in zip(("upper", "lower"), seeds):
        p = b.correct(rotated, seed.hz, seed.q, seed.phase)
        left, right = [p.advance(rotated, p.phase * t) for t in (0.92, 1.08)]
        turn = b.locate(rotated, left, right, lambda p: p.tangent[-1])
        local = replace(rotated, base=direct(pair, turn.hz), ref=turn.hz)
        for n in (128, 256, 512):
            model = replace(local, law=replace(law, samples=n))
            point = b.refine(model, turn, kind)
            row = b.verify(pair, solver, model, point, kind)
            print(angle, kind, n, row["Hz"], row["sensitivity"], row["work_uJ"])
```

## 五倍加密后，还能分辨三条响应吗？

把每条六面体边等分成五段。每个受循环约束的扇区有 128,160 个自由度，每片叶冠有 256 对接触节点。保留直流到七次谐波，界面非线性系统含 $256\times3\times15=11\,520$ 个实未知量。沿用 0.31 N 预载，每条闭合弧仍用 128 个间隔。

在 3028.046329 Hz，若只用全黏着初值求解，会得到 1.452369 µm。沿平均法向相位继续走，还能找到 5.004111 和 26.769129 µm 两个响应。此处对全部 769 个端口逐列组装柔度，与三个解共用的 42 列动态方向校正对照。下表中的最大差值针对所有节点、所有方向和所有谐波的实位移系数。

| 同频解 | 法向基幅 µm | 每接头每周期耗能 µJ | 曾分离的节点对 | 方向校正相对全列的最大差 µm |
|---|---:|---:|---:|---:|
| 小幅 | 1.452369 | 0.249101 | 160 | 3.60e−11 |
| 中幅 | 5.004111 | 0.013399 | 256 | 6.83e−10 |
| 大幅 | 26.769129 | 0.484215 | 256 | 2.97e−9 |

再以每阶两列的方向校正重求两个折点。此处不组装全列参照，分别以实际净载荷逐阶解有限元场，复核跳量、反力、能量和频率导数。两侧各改变 $10^{-5}$ N 预载后重新定位折点，检查局部导数。

| 折点 | 频率 Hz | 法向基幅 µm | $df_*/dP$ Hz/N | 中心差 Hz/N | 回代跳量误差 µm |
|---|---:|---:|---:|---:|---:|
| 低频 | 3013.855254 | 24.386028 | 53.751365 | 53.751363 | 1.00e−10 |
| 高频 | 3044.408687 | 2.044481 | 457.511661 | 457.511660 | 2.05e−11 |

同一支上的法向峰位于 3017.380962 Hz，平均基幅 35.179602 µm，滞后 89.839795°。直接取 90° 会把峰频估高约 0.02326 Hz。峰高的预载导数为 −0.440170 µm/N，重求峰值的中心差为 −0.440163 µm/N。全阶回代跳量误差为 $6.77\times10^{-10}$ µm，场残差上界 $8.91\times10^{-11}$ N。用全阶频率列复核，峰处 $|dA/d\varphi|\approx1.44\times10^{-6}$ µm/rad。

两折点间距为 30.553433 Hz。在当前预载附近，间距的局部变化率约为 $457.511661-53.751365=403.760296$ Hz/N。折点间距描述这条响应支的折返范围，不能当作失稳带宽。此处只验证调谐叶盘、EO4 和指定接触离散下的局部解，未检验全部周向扰动或失谐叶盘。

复算使用下方的 `--split 5 --compare roots` 命令。对照只需在三根共享的检验频率额外组装全列柔度。

## 复算与故障定位

先按[网格说明](disk_refinement.md)准备输入。在仓库根目录执行。原网格用 SciPy 即可。配置 PARDISO 后可加密。

```bash
python -m unittest tests.test_shroud_port_folds -v
python -m papers.2018_instability_boundary.port_folds --split 1 --compare all
python -m papers.2018_instability_boundary.port_folds --solver pardiso --split 1 2 3 --compare all
python -m papers.2018_instability_boundary.port_folds --solver pardiso --split 5 --compare roots
```

省略 `--compare` 仅计算局部校正和独立全阶复核。`roots` 额外组装同频三根处的全部端口列。`all` 再组装三个极值处的全部端口列。输出 `papers/2018_instability_boundary/results/fem/port_roots.csv` 和 `port_turns.csv`。`load_delta_um` 与 `tangent_delta_um` 均指位移系数差，分别采用净载荷和加入切线后的方向集。`rhs_shared` 是三个根共享的列数，不能按行再求和。重复运行覆盖同名表。
