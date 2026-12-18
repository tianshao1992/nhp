# 有限元扩展计划 · 从一对接触节点到叶盘

[现有矩阵接口](fem.md) · [求解流程](architecture.md) · [摩擦分离基准](../demo/contact_peaks.py) · [参考频响降阶](../examples/2010_reduced_frf/README.md)

**第一步保留接触面的物理运动，只压缩结构内部自由度。** 先在固定转速、固定接触方向、单切向与单法向下验证一对叶冠接触点。然后扩到共享节点的多接触面、行波激励和变转速。已完成[十八叶盘扇区与整盘对照](rotor_fem.md)、[八叶盘叶冠摩擦研究](../examples/shroud/README.md)以及[两种网格的三端计时与降阶校核](../research/benchmarks/README.md)。尚未用工程叶盘文件核验，也未复现 [Petrov 2006 图 8–10](../examples/2006_direct_resonance/README.md)。

```text
ANSYS / Abaqus 组装矩阵、约束与工作点
              ↓ 线性模态、静柔度、复频响核对
       全阶稀疏 M、C、K ──→ 保留接口的降阶基 V
              ↓             ↓
       激励 Vᵀfₗ     接触 BᵢV、测点 LV
              └───────┬─────┘
            谐波平衡与伪弧长扫频
                      ↓
        受迫共振峰、稳定边界、参数灵敏度
```

## 1　今天能做的最小试验

把[两自由度接触模型](../demo/contact_sensitivity.py)改写为两个节点，每个节点有两个平移自由度。设 $x=(x_L,y_L,x_R,y_R)^\top$。用正交矩阵 $R$ 旋转到切向、法向坐标。$Bx$ 是两侧相对运动，$Sx$ 是两侧运动之和。

$$
B=[R,-R],\qquad S=[R,R],\qquad V=B^\top/2,\qquad BV=I,\quad SV=0.
$$

给每块结构矩阵构造 $A=B^\top A_rB+S^\top A_sS$。只沿相对方向施加 $B^\top f_l$，共同运动无激励且与相对运动解耦，因此 $x=Vz$ 是精确约化，$z$ 恰好等于接触处的切、法向位移。这里可以直接复用 `Friction((0, 1), ...)`。这个特例便于发现漏转置、符号颠倒或遗漏系数 $1/2$。

安装演示依赖后，在仓库根目录运行。`paths()` 现场扫频并在 $\omega=10.3$ rad/s 校正三支参考解，无需下载结果文件。用每支系数的 99.9% 作初值，分别用解析微分与自动微分再求一次。

```python
import numpy as np

from demo.contact_peaks import build, response
from demo.contact_sensitivity import paths
from nhp import HarmonicBalance, HarmonicLoad, NewtonSolver
from nhp.fem import FEMatrices

R = np.array([[0.8, -0.6], [0.6, 0.8]])
B, S = np.c_[R, -R], np.c_[R, R]
V = B.T / 2


def lift(a, b):
    return B.T @ np.diag(a) @ B + S.T @ np.diag(b) @ S


fe = FEMatrices(
    M=lift([1, 1], [1, 1]),
    C=lift([0.4, 0.4], [1, 1]),
    K=lift([40, 80], [160, 200]),
)
rom = fe.project(V).to_model()
load = HarmonicLoad((0, 1), sine=V.T @ (B.T @ [100.0, 100.0]))
_, section = paths()
np.testing.assert_allclose(B @ V, np.eye(2), atol=1e-14)
for method in ("analytic", "ad"):
    ref = build(derivatives=method)
    hb = HarmonicBalance(rom, load, ref.fn, ref.config)
    for row in section:
        seed = row.numpy().ravel()
        solver = NewtonSolver(hb, max_iter=40, max_err=1e-11)
        q = solver.solve_w_X(10.3, X0=0.999 * seed)
        np.testing.assert_allclose(q.numpy().ravel(), seed, atol=1e-9, rtol=1e-9)
        print(method, solver.last_info.residual_norm, response(hb, q))
```

| 穿越截面的顺序 | 切向基频幅值 | 法向基频幅值 | 单周期分离时间占比 |
|---|---:|---:|---:|
| 1 | 2.650035 | 6.893069 | 0.0000% |
| 2 | 1.835435 | 15.611894 | 36.1376% |
| 3 | 2.072424 | 24.175781 | 43.0084% |

两种后端均通过上面的系数断言。表中是构造模型的实算值，三个初值来自已知分支。这个试验验证了结构与载荷的投影，并未验证一般的 $BV\ne I$ 接触映射，也不能证明自动找全了分支。

## 2　接入实际导出文件前要核对什么

导出命令和小文件示例见[矩阵接入说明](fem.md)。第一批真实文件各选一个可在原软件独立重算的小模型，先固定转速与工作点，关闭待替换的非线性力，比较同一线性系统。

| 输入 | 现有能力 | 下一步检查 |
|---|---|---|
| ANSYS MAPDL | [read_ansys](../nhp/fem/ansys.py) 读取实数 Matrix Market 坐标文件 | 从同一 `.full` 导出独立的 `MASS`、`STIFF` 和可用的粘性 `DAMP`。附求解器方程顺序的 `dofs`。核实 `STIFF` 未混入惯性、阻尼或重复的接触刚度 |
| Abaqus/Standard | [read_abaqus](../nhp/fem/abaqus.py) 读五列 `MATRIX INPUT` 或三列 `COORDINATE` | 五列核对节点与分量，三列附方程表和总维数。核实半矩阵存储方向与内部负节点。阻尼区分 `DMPV` 与结构阻尼 `DMPS` |
| 约束和载荷 | [FEMatrices](../nhp/fem/matrices.py) 保存 CSR 及可选方程标签 | 多点约束消元时保存物理位移恢复矩阵 $E$，用 $u=Ex$ 和 $f_x=E^\top f_u$。识别乘子、无质量行及刚体模态，未处理的描述系统不直接交给常规模态法 |
| 工作点 | 阻尼省略时读取器生成零矩阵 | 记录软件版本、边界条件、坐标系、预应力、静态法向力、初始切向历史，以及阻尼是假设值还是导出值。缺失信息单列，不能用零阻尼冒充实测值 |

统一长度、质量、时间及对应的力矩单位。压力先按面元积分成力，单位面积接触刚度也按相同权重换算，避免重复乘面积。模型固有频率接口返回 Hz，扫频使用 rad/s。转速 $n$ 用 rpm 时，$\Omega=2\pi n/60$。固定 $\Omega$ 扫激励频率 $\omega$，与按发动机阶次 $m$ 沿 $\omega=m\Omega$ 扫速应分别验证。后者还要计入预载、离心刚化、陀螺矩阵和外载随转速的变化。

**验收**　对两个独立载荷方向，比较原软件与读入模型的静位移、低阶固有频率及测点复频响。频率接近的振型比较子空间。打乱方程顺序并同步变换映射，物理结果应保持不变。缺少约束恢复关系时暂停节点级对比。工程文件和原始输出保留在本地，公开回归使用可重建的教学矩阵。

## 3　保留接触自由度，控制内存

按接触边界 $b$ 与内部 $i$ 排列全阶未知量。第一版采用 Craig–Bampton 固定界面法，静态约束模态 $\Psi$ 和内部模态 $\Phi$ 满足

$$
K_{ii}\Psi=-K_{ib},\qquad K_{ii}\Phi=M_{ii}\Phi\Lambda,\qquad
V=\begin{bmatrix}I&0\\\Psi&\Phi\end{bmatrix},\qquad A_r=V^\top A V.
$$

用稀疏分解分批解右端，避免显式求逆。先检查 $K_{ii}$ 的零空间和 $V$ 的列秩，再恢复原方程顺序，调用 `fe.project(V).to_model()`。`project` 只投影 $M,C,K$，不会继承节点标签。将测点写成 $y=Lx$，其中 $L$ 已包含约束恢复。额外保留接口、载荷和测点的投影，扫频时只重构所需节点。

[当前稠密求解层](../nhp/harmonic/balance.py)保留直流正弦占位。最高阶 $H$、降阶维数 $r$ 下，单个双精度 Fourier 方阵占 $8[2(H+1)r]^2$ 字节。$H=10,r=256$ 时，**一块就需 242 MiB**。`max_matrix_bytes` 默认 256 MiB，仅限制单块。还要计入基矩阵、分解填充、切线、自动微分图及稳定性特征矩阵。分别记录峰值内存和耗时。

若仅界面自由度就超预算，下一步按阶次对 $D_h=K-(h\omega)^2 M+\mathrm{i}h\omega C$ 做稀疏凝聚。复系数取 $a_h-\mathrm{i}b_h$。固定 $h$ 后，联立求解

$$
D_{ii}[X,Y]=[D_{ib}, f_i],\qquad
D_b=D_{bb}-D_{bi}X,\qquad f_b^*=f_b-D_{bi}Y.
$$

由 $x_i=Y-Xx_b$ 恢复内部测点。频率导数复用分解，例如 $D_{ii}X'=D_{ib}'-D_{ii}'X$。在内部共振附近检查条件数，保留临近模态或切回更大的系统。若物理接触面本身仍过大，需再用界面基压缩边界运动，并对每个接触点恢复局部位移。固定频率的凝聚结果不能直接替代稳定性扰动算子。

## 4　让切向、法向和力使用同一坐标变换

设 $P_L,P_R$ 从物理节点插值得到接触两侧位移。规定相对法向位移为正表示压紧，按切向 $\mathbf t$、法向 $\mathbf n$ 排列。对于第 $i$ 个接触点，

$$
B_i=\begin{bmatrix}\mathbf t_i^\top\\\mathbf n_i^\top\end{bmatrix}
(P_L-P_R)E,\qquad W_i=B_iV,\qquad
u_i=W_i z,\qquad f_r=\sum_i W_i^\top f_i.
$$

[现有 Jenkins 元件](../nhp/forces/friction.py)在平衡工作点附近使用 $N=[N_0+k_n u_n]_+$，法向增量为 $N-[N_0]_+$，切力满足 $|T|\le\mu N$。分离时实际 $N=T=0$，法向增量仍包含预载补偿。若导出刚度含同一接触的线性化切线，要先分离这部分贡献，再加入完整增量力。初始切向预载、全粘历史和双切向摩擦圆需另行建模。

`HarmonicBalance` 当前绑定一个力对象，`DOF` 要求互异。[叶片示例](../nhp/models/blade.py)已经按相对位移装配多对**采样**摩擦。计划在 `nhp.forces` 中复用这个思路，给每个接触独立的事件与历史，先在力对象内求和，再交给现有求解器。下列为**拟议算法伪代码**。

```text
把 q 视作 (H+1, 2, r)，初始化 F 和 J 为零
对每个接触 i
    U ← q Wᵢᵀ                         # 逐阶提取切向、法向系数
    f, Kloc ← 事件积分及其局部切线(U)
    F ← F + f Wᵢ                      # 共享节点的贡献累加
    J ← J + 𝓦ᵢᵀ Kloc 𝓦ᵢ              # 𝓦ᵢ = kron(I[2(H+1)], Wᵢ)，实际分块应用
返回展平的 F 与 J
```

**下一项单测**　把第 1 节的 $V$ 换成 $VU$，其中 $U$ 为非平凡可逆矩阵，故 $W=U$。比较回到物理坐标后的三支响应。然后加入共用节点的第二对接触，核对作用反作用、虚功 $\delta z^\top f_r=\sum_i\delta u_i^\top f_i$、单周期耗散及事件序列。用解析微分、自动微分及独立方向差分验证切线，更新状态后复核历史的周期闭合。

## 5　从频响到工程判据

以下各阶段先在小型全阶模型做交叉验证，再逐步增加模态数、谐波阶数和接触点数。各误差阈值应按目标量及参考解精度预先设定，不能从一次收敛残差推断工程误差。

| 阶段 | 实现要点 | 通过条件 |
|---|---|---|
| 频响 | 对比全阶与降阶在直流至 $H\omega_{\max}$ 的接口频响，再做伪弧长延拓 | 同一物理分支上比较基频幅相、折返位置、分离时长和耗散。分别加密空间基和时间谐波，保留失败点与事件变化 |
| 共振峰 | 将单一坐标的选择器改为测点 $LV$，令 $P$ 取其指定阶余弦与正弦系数。光滑峰解 $Jq_\omega=-R_\omega$ 与 $(Pq)^\top Pq_\omega=0$ | 核对负曲率和同支两侧降幅。状态切换尖峰用单侧斜率，折点改用弧长。把受迫峰轨迹叠在相应工况的频响上，缺口分段显示 |
| 稳定性 | 无记忆力先比较 Hill 与时域变分。摩擦力将滑块记忆纳入单周期映射，传播事件时刻和状态重置 | 与直接扰动一周期比较主乘子。分别追踪 $+1$、$-1$ 和共轭对穿越单位圆。擦边、重根或事件顺序不确定时保留未判定状态 |
| 灵敏度 | 正则点解 $Jq_p=-R_p$，其中 $R_p=A_pq+F_{n,p}-F_{l,p}$。参数改变 $B,V,L$ 时，补全力映射和观测量的导数 | 减半扰动步长，在同支重算，比较位移、峰频和主增长率。折点用增广方程，接触状态改变时报告两侧结果 |
| 叶盘 | 先组装少扇区全环，再引入节径相位、扇区边界与发动机阶次。失谐时保留全环作参照 | 校验扇区旋转方向、行波相位与跨首尾界面受力。调谐条件下用全环核对扇区法，再评估失谐和多接触 |

[现有摩擦稳定性专用求解](../nhp/analysis/contact_stability.py)要求两自由度、对角结构矩阵、单向法切耦合，且每个周期发生滑移或分离。一般叶盘不满足这些条件。[通用 Hill 求解器](../nhp/analysis/stability.py)也会拒绝未包含内部历史的摩擦模型。在全耦合单周期变分通过验证前，叶盘摩擦轨道的稳定性应标为待核验。
