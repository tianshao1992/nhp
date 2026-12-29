# Warp 无矩阵 T4 静力求解

[有限元入口](fem.md) · [算子实现](../nhp/fem/warp_t4.py) · [算例](../research/cuda_fem/warp_t4.py) · [测试](../tests/test_warp_t4.py)

给定三维各向同性线弹性体，使用线性四面体 T4，约束部分位移为零，以 Jacobi 预条件共轭梯度法求解自由坐标上的 $K u = b$。目标是在迭代中省去全局稀疏矩阵，并用另一套显式装配独立核实位移、残差和柔度。材料、网格、节点编号和每节点 xyz 排序与 [现有装配](../nhp/fem/assembly.py) 一致。该接口独立于返回质量矩阵和刚度矩阵的 assemble_t4。

## 算子与预条件

每个单元体积 $V=\det J/6$，其中 $J$ 各行是节点 1、2、3 相对节点 0 的边向量。形函数梯度 $g_1,g_2,g_3$ 为 $J^{-1}$ 的列，$g_0=-g_1-g_2-g_3$。每个 Warp 线程处理一个单元，按约束映射取四个节点位移，计算

$$
L=\sum_i u_i g_i^T,\qquad
\sigma=\lambda\,\mathrm{tr}(L) I + \mu(L+L^T),\qquad
f_i=V \sigma g_i .
$$

在自由分量上原子累加 $f_i$。约束分量的位移视为零，该处反力不参加自由残差。Jacobi 对角的单元贡献为

$$
D_{ia}=V\left[\mu\lVert g_i\rVert^2+(\lambda+\mu)g_{ia}^2\right].
$$

主机预计算梯度、体积和对角并上传。求解期间单元数据、预条件器和 Krylov 向量留在所选设备。Warp 仅定期回读标量判断停机。返回前重新执行一次刚度作用，把 $K u$ 和 $u$ 回到主机计算真残差。CPU 与 CUDA 均使用双精度。GPU 的共享节点原子加法顺序可能变化。

令 $S=D^{-1/2}$。分别检查 $\lVert r\rVert/\lVert b\rVert$ 与 $\lVert Sr\rVert/\lVert Sb\rVert$，其中 $r=b-Ku$。两个比值都不大于 rtol 才接受。Warp 内部按未缩放残差判断，采用 $\mathrm{rtol}\min(1,\lVert Sb\rVert/(\max_i S_{ii}\lVert b\rVert))$ 的保守相对阈值。每十步检查一次，预算先到则立即检查。记录的步数包括检查间隔内的已发出步骤，不能由步数直接推断两条路径的浮点运算量相同。零载荷直接返回零解，达到预算后仍不合格会返回 converged=False。

## 调用方法

安装可选依赖后，在仓库根目录运行示例。固定坐标用全局标量自由度编号，输入载荷与返回位移均按 op.free 顺序。

~~~python
import numpy as np
from nhp.fem.warp_t4 import WarpT4

x = np.vstack([np.zeros(3), np.eye(3)])
op = WarpT4(x, [[0, 1, 2, 3]], [0, 1, 2, 6, 7, 8, 9, 10, 11],
            young=10.0, poisson=0.25, device="cpu")
result = op.solve([2.0, 2.0, 2.0])
assert result.converged
np.testing.assert_allclose(result.x, [1.0, 3.0, 3.0])
~~~

在这个单位四面体中，仅节点 1 自由，$V=1/6$、$\lambda=\mu=4$。其沿 x 的拉伸刚度为 2，沿 y 和 z 的剪切刚度均为 2/3。单测还使用斜网格、分量约束、共同节点、制造位移、单步预算和非法输入。

~~~bash
python -m unittest tests.test_warp_t4
python -m research.cuda_fem.warp_t4 --device cpu --size 10 --repeat 3
python -m research.cuda_fem.warp_t4 --device cuda:0 --size 10 --repeat 3
~~~

## 对照与代价

长宽高为 2、1、1 米的悬臂，$E=210$ GPa，$\nu=0.3$，左端固支，右端节点等分总载荷 1000 N，方向为负 z。每个立方体划为六个 T4。默认 12,000 个单元，7,260 个自由坐标。按固定种子 42 核对一次刚度作用。两端使用同一载荷、零初值、Jacobi 和双残差验收，默认容差 $10^{-8}$。

| 比较项 | 显式 CPU 基线 | Warp 无矩阵 |
| --- | --- | --- |
| 准备 | 独立 Voigt 装配，生成质量与刚度，约束后构造 CSR 和 PCG | 约束检查，梯度、体积和对角计算，设备数据初始化 |
| 每次作用 | CSR 稀疏乘法 | 单元应力与节点累加 |
| 求解计时 | 含真残差检查 | 含单载荷传入、结果传回和真残差检查 |
| 独立复核 | 用原始 CSR 重算两种残差 | 用同一 CSR 重算两种残差，核对位移及 $b^T u$ |

准备阶段工作量有差别，不能把其比值视为同任务加速比。第 0 轮预热，其后交替运行，报告每次求解时间的中位数。独立 CSR 复核置于计时之外。最后一行 JSON 记录分项时间、步数、误差及原始轮次。刚度作用相对误差须低于 $10^{-12}$，跨路径位移和柔度相对差须低于 10 倍求解容差。柔度 $b^Tu$ 具有能量量纲，静力线性加载的储能为其一半。

适用前提是连接良好、没有机构的实体，约束使刚度正定。逐个连通分量检查六个刚体模式的约束秩，仍需独立排查局部零能机制。近不可压缩材料还可能有体积锁死。显式基线需要额外内存，本算例验证同网格离散解和运算路径，不能证明连续体网格收敛、大规模速度优势或非线性接触解支。
