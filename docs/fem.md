# 有限元矩阵如何接入谐波平衡

[主页](../README.md) · [设计](architecture.md) · [输入文件](../nhp/models/fem/) · [回归测试](../tests/test_fem.py)

## 四面体与六面体的统一装配

`assemble_t4` 和 `assemble_h8` 均接受从零开始的节点编号。H8 采用 Abaqus C3D8 的局部节点顺序和八点 Gauss 积分，代码检查每个积分点的 Jacobian 行列式。输入保持原网格，调用时可以切换装配后端。

| 装配 | 关键字 |
|---|---|
| scikit-fem CPU | `backend="skfem"`，默认 |
| Warp CPU | `backend="warp", device="cpu"` |
| Warp GPU | `backend="warp", device="cuda:0"` |

[同网格的速度、矩阵和响应误差](../research/benchmarks/README.md)包含八叶盘 H8、十八叶盘 T4、固定界面降阶和接头摩擦计算。

只做 CPU 计算时安装 `python -m pip install -e ".[fem]"`。对照 NVIDIA GPU 时安装 `python -m pip install -e ".[fem,warp]"`。直接读取 ANSYS 或 Abaqus 导出的矩阵不需要以上可选库。

[assemble_t4](../nhp/fem/assembly.py) 接收三维节点和从零开始的四节点单元连接表，采用各向同性小应变线弹性和一致质量。两种实现分别用 [scikit-fem](https://scikit-fem.readthedocs.io/) 和 [Warp FEM](https://nvidia.github.io/warp/modules/fem.html) 计算相同的弱式

$$
M_{ij}=\int_\Omega\rho N_i\cdot N_j\,dV,\quad
K_{ij}=\int_\Omega\left[2\mu\,\varepsilon(N_i):\varepsilon(N_j)
+\lambda\,\mathrm{div}(N_i)\,\mathrm{div}(N_j)\right]dV .
$$

这里 $N_i$ 为向量形函数，$\varepsilon(u)=(\nabla u+\nabla u^T)/2$。每个节点依次存储 $x,y,z$ 三个平移分量。每个单元需满足 $\det[x_2-x_1,x_3-x_1,x_4-x_1]>0$。

```python
import numpy as np
from nhp.fem import assemble_t4

x = np.vstack((np.zeros(3), np.eye(3), np.ones(3)))
cells = [[0, 1, 2, 3], [1, 2, 3, 4]]
material = dict(young=210e9, poisson=0.3, density=7800.0)
solid = assemble_t4(x, cells, **material)  # backend="skfem" or "warp"
fe = solid.restrict(np.arange(9, 15))      # 节点 0、1、2 固支
print(fe.to_model().natural_frequencies())  # Hz
```

两条路径均返回 CPU 上的双精度 SciPy CSR 矩阵。Warp 可在 CPU 或 CUDA 上装配。使用 CUDA 时只传回有效块，首次调用可能触发编译。装配结果尚未约束，默认 $C=0$。`restrict(free)` 按指定顺序保留零位移约束消元后的自由度。大型问题先在稀疏矩阵上降阶，再调用 `to_model()`。

## 保留接触坐标后再降阶

固定界面 Craig–Bampton 法将自由方程分为保留的物理坐标 $b$ 和内部坐标 $i$。在上面的固支模型中，第一行对应节点 3 的 $x$ 位移，可以把它保留下来施加力和定义间隙。

```python
from nhp.fem import craig_bampton

V, fixed_hz, stats = craig_bampton(fe, boundary=[0], modes=2, enrich=True)
model = fe.project(V).to_model()
print(fixed_hz, stats)
```

[降阶代码](../nhp/fem/reduction.py)求解

$$
K_{ii}\Psi=-K_{ib},\qquad K_{ii}\Phi=M_{ii}\Phi\Lambda,
\qquad V_0=\begin{bmatrix}I&0\\\Psi&\Phi\end{bmatrix}.
$$

$V$ 的物理行序与原矩阵相同，前几列按 `boundary` 的输入顺序排列。`fixed_hz` 是固定界面内部模态频率。求降阶系统固有频率用 `model.natural_frequencies()`。一般外力与接触映射分别变为 $V^T f$ 与 $B V$。

启用 `enrich=True` 时，用相同的刚度分解求 $K_{ii}R=M_{ib}+M_{ii}\Psi$，即内部动态约束关于 $\omega^2$ 的一阶修正。各列先按质量范数缩放，再去掉与 $\Phi$ 重复的方向，避免弱耦合界面被较强列掩盖。返回的 `stats` 含分阶段耗时和各组方程最差列的相对残差。

- 内部 $M_{ii},K_{ii}$ 应实对称正定。代码检查对称性、所求特征值和残差，无法据此证明整个矩阵正定。
- 多求一阶来检查截断处的间隔。当相邻特征值的相对间隔不超过 $10^{-8}$ 时会报错，应调整 `modes` 以保留整组模态。完整重根内的振型可以旋转，复核时比较物理测点响应。
- 默认使用 CPU SuperLU。CUDA 13 环境可安装 `python -m pip install -e ".[cuda]"` 并传入 `cuda=True`，将稀疏逆作用交给 cuDSS。ARPACK 迭代、矩阵投影仍用 CPU。GPU 装配与 GPU 求解可独立选择。
- 已安装 Intel oneMKL 时，将环境变量 `MKL_RT` 设为 LP64 运行库的绝对路径，调用 `craig_bampton(fe, boundary, modes, enrich=True, pardiso_threads=8)` 可在 CPU 上使用 [PARDISO](../nhp/fem/_pardiso.py)。线程数为局部请求，不能与 `cuda=True` 同用。Windows 下应确保 PyTorch 与 oneMKL 共享同一 Intel OpenMP 运行库。检测到重复运行库时应检查安装目录，避免强行放宽加载限制。
- 此接口处理双精度实对称正定的内部刚度块，使用 32 位索引。它不能用来分解跨越共振后的不定动刚度、一般复数行波块或非对称摩擦切线。检查计算模式时见[叶盘与矩阵类型](rotor_fem.md)。
- 每次调用仅分解一次 $K_{ii}$。静力与惯性修正批量回代，ARPACK 每次只取一列。[cuDSS 后端](../nhp/fem/_cudss.py)在同一 CUDA 流上复用这块显存，返回独立的主机数组。分解和求解均检查 cuDSS 状态，退出时释放句柄。改变刚度、约束或界面后须重新分解。

## 从已有矩阵开始

**先核对物理自由度，再比较响应。** 两组教学文件描述同一个系统，方程顺序相反。ANSYS 格式按 $(41,\mathrm{UX}),(7,\mathrm{UY})$ 排列，Abaqus 格式读入后按 $(7,2),(41,1)$ 排列。以下结果来自构造矩阵的实算，尚未用商业软件工程文件验证。

按激励、接触的顺序记 $x=(x_{41,X},x_{7,Y})^\top$，$e_i$ 为单位列向量，$[z]_+=\max(z,0)$。单侧间隙只作用在第二个物理坐标上。

$$
\begin{gathered}
M\ddot x+C\dot x+Kx+100e_2[x_2-0.02]_+=e_1\sin(\omega t),\\
M=\begin{bmatrix}2&0\\0&1\end{bmatrix},\quad
C=\begin{bmatrix}0.4&-0.1\\-0.1&0.3\end{bmatrix},\quad
K=\begin{bmatrix}40&-10\\-10&20\end{bmatrix}.
\end{gathered}
$$

在项目根目录运行。`HBConfig(harmonics=3)` 保留直流和前三阶谐波，内部共有 $N_h=4$ 组系数。接触力按事件区间投影，256 个均匀相位点用于读取时程峰值。

```python
from pathlib import Path

import numpy as np

from nhp.fem.abaqus import read_abaqus
from nhp.fem.ansys import read_ansys
from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, NewtonSolver, SolverError
from nhp.forces import Gap

d = Path("nhp/models/fem")
ansys = read_ansys(d / "M.mtx", d / "K.mtx", d / "C.mtx", dofs=[(41, "UX"), (7, "UY")])
abaqus = read_abaqus(d / "toy_MASS1.mtx", d / "toy_STIF1.mtx", d / "toy_DMPV1.mtx")
sweep = FrequencySweep(
    start=2.5, stop=3.0, endpoints=True, arc_len=0.04,
    max_iter=24, max_err=1e-11, newton_options={"max_err": 1e-11},
)
curves = []
for fe, x, y in [(ansys, "UX", "UY"), (abaqus, 1, 2)]:
    i, j = fe.index(41, x), fe.index(7, y)
    model = fe.to_model()
    load = HarmonicLoad((i,), sine=1)
    for method in ("ad", "analytic"):
        gap = Gap((j,), g=0.02, k=100, integration="event")
        config = HBConfig(harmonics=3, samples=256, derivatives=method)
        problem = HarmonicBalance(model, load, gap, config)
        try:
            NewtonSolver(problem, max_err=1e-11, max_iter=24).solve_w_X(3.0)
        except SolverError as error:
            print(method, error.info.message, error.info.iterations)
        branch = sweep.solve(problem)
        assert branch.failure is None and branch.values[-1] == 3.0
        w = branch.values
        q = branch.coefficients.reshape(-1, problem.Nh, 2, model.Nf)[..., [i, j]]  # 恢复激励、接触顺序
        a1 = np.linalg.norm(q[:, 1, :, 1], axis=1)
        turns = np.flatnonzero(np.diff(np.sign(np.diff(w)))) + 1
        print(fe.dofs, len(w), w[turns], a1[-1], branch.amplitude[-1, 0])
        curves.append((w, q, a1))

for name, values in zip(("ω", "q", "A1"), zip(*curves)):
    print(name, np.ptp(values, axis=0).max())  # 四组中任意两组的最大绝对差
```

**为什么要延拓？** 在 $\omega=3$ rad/s 直接从线性解启动 Newton，容差 $10^{-11}$ 下达到 24 次迭代上限。相同的事件积分下，从 2.5 rad/s 开始，伪弧长法同时校正频率和 Fourier 系数，允许频率沿分支反向变化。越过终点后再用邻近解启动定频校正，四组都到达 3 rad/s。事件积分提高力投影精度，初值与分支跟踪依然影响收敛。

![两自由度间隙接触的频响及折返区放大图](figures/fe_branch.png)

四条曲线重合。实线与虚线叠绘 ANSYS 格式的结果，两种空心符号交替显示 Abaqus 格式的结果。每组 38 个接受点，菱形标出第 12、16 点的频率极值（2.843225、2.832239 rad/s）。这两个离散样点只提示折返，确定精确折点和失稳边界还需分别计算。

- 终点的基频幅值 $A_1=\sqrt{a_1^2+b_1^2}=0.02052924$。包含直流及高阶分量的采样峰值 $\max_j|x_2(2\pi j/256)|=0.04155671$，这里自变量为相位。
- [四组逐点 CSV](../demo/results/reference/fe_branch.csv) 共 152 行。按延拓顺序对齐物理坐标后，$\omega$、$q$、$A_1$ 的最大绝对差分别为 $1.78\times10^{-15}$、$1.04\times10^{-15}$、$5.34\times10^{-16}$。

## 换成自己的导出文件

使用同一线性化状态、相同约束和一致单位的实数装配矩阵。两个读取函数均按 `mass, stiffness, damping` 传参，省略阻尼时取 $C=0$。只将粘性阻尼用于 $C\dot x$。核对约束消元后的方程、力和间隙单位，频率用 rad/s，避免在线性刚度中重复计入同一非线性接触。

**ANSYS MAPDL**　从包含质量和刚度的 `job.full` 导出稀疏 Matrix Market 文件。若文件中还含粘性阻尼，可按相同方式导出 `DAMP`。

```text
*SMAT,MassMat,D,IMPORT,FULL,job.full,MASS
*EXPORT,MassMat,MMF,M.mtx
*SMAT,StiffMat,D,IMPORT,FULL,job.full,STIFF
*EXPORT,StiffMat,MMF,K.mtx
```

[读取器](../nhp/fem/ansys.py) 支持实值 `coordinate`，按文件头展开对称项。建议从含独立实矩阵的模态分析导出，瞬态或谐响应中的 `STIFF` 可能已经包含惯性或阻尼贡献。MMF 不含节点映射，按节点加载时 `dofs` 必须按实际求解器方程顺序提供，不能按节点号猜测。Python 端不直接读 `.full` 或 `.rst`。参阅 [`*SMAT`](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_SMAT.html)、[`*EXPORT`](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_EXPORT.html)、[自由度排序](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_apdl/apdldofordering.html)。

**Abaqus/Standard**　在矩阵生成分析步中请求组装矩阵。选用粘性阻尼文件 `DMPV`，结构阻尼 `DMPS` 不能直接代入 $C$。

```text
*STEP
*MATRIX GENERATE, MASS, STIFFNESS, VISCOUS DAMPING
*MATRIX OUTPUT, MASS, STIFFNESS, VISCOUS DAMPING, FORMAT=MATRIX INPUT
*END STEP
```

- [读取器](../nhp/fem/abaqus.py) 默认读五列「行节点、行分量、列节点、列分量、值」，合并各文件的自由度并排序，保留负编号内部节点。导入后需检查无质量方程和约束乘子。可传 `dofs` 显式指定顺序。
- `FORMAT=COORDINATE` 配合 `format="coordinate"`，三列为从 1 开始的行号、列号和值。用 `size` 或有序 `dofs` 保留末尾全零方程。仅提供规模时无法按节点查找。
- 默认 `storage="full"` 原样装配。仅当所有文件都按所选自由度顺序存储对称矩阵的同一半时，指定 `"lower"` 或 `"upper"` 镜像补齐。参阅 [矩阵生成](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEANLRefMap/simaanl-c-mtxgenerationperturbation.htm) 和 [矩阵输出](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEKEYRefMap/simakey-r-matrixoutput.htm)。

## 大模型先降阶

[`FEMatrices`](../nhp/fem/matrices.py) 用 CSR 保存矩阵。给定按同一方程顺序排列的满列秩基 $V$，令 `reduced = fe.project(V)` 得到 $A_r=V^\top A V$，$A\in\{M,C,K\}$。再调用 `reduced.to_model()` 转为稠密物理矩阵。

`max_matrix_bytes` 默认限制单块为 256 MiB。若有 $n$ 个求解坐标，`to_model()` 先检查一块物理矩阵的 $8n^2$ 字节，创建 `HarmonicBalance` 时再检查一块 Fourier 矩阵的 $8(2N_h n)^2$ 字节。实际求解需要多块矩阵。

若 $x=Vz$，物理接触位移为 $e_j^\top Vz$，对应广义力为 $V^\top e_j f(e_j^\top Vz)$，外载也要左乘 $V^\top$。投影后不继承节点映射。普通模态基下需另行实现这层力和切线变换，不能直接把节点号传给 `Gap`。
