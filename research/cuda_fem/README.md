# 叶盘有限元怎样接回 nhp，哪些步骤值得上 GPU？

可选 Warp 求解与验证 · [常驻 T4/H8 静力](../../docs/warp_static.md) · [无矩阵 T4](../../docs/warp_t4.md) · [单切向摩擦](../../docs/warp_contact.md) · [双切向叶冠与伴随](../../docs/warp_distributed.md)

现行实现与复算命令见[CPU 与 Warp 实验](../../docs/rotor_fem.md)。下表保留早期专用 NumPy 装配的计时，以便与新增 scikit-fem 基线区分。

验证降阶精度时，在取得公开网格后运行 `python -m research.cuda_fem.harmonics`。程序对[整盘降阶模型和完整扇区](harmonics.py)分别求解摩擦接触，按谐波核对柔度、位移和反力，另检查采样相位与功平衡。

建议保留 SciPy CSR 作为交换格式。大矩阵阶段可选择 Warp 和 cuDSS，降阶后调用现有 PyTorch 谐波平衡和 Newton。这样 CPU 环境仍能独立运行。工程级离心预应力、摩擦静力和几何非线性可先交给已有有限元软件。这个分工也适合[相邻叶冠模型](../sector_mesh/README.md)。

## 仓库位置与分工

| 工作 | 已有入口 | 边界 |
|---|---|---|
| 有限元矩阵交换 | [nhp/fem](../../nhp/fem/)，[使用说明](../../docs/fem.md) | ANSYS 实数 Matrix Market，Abaqus 三列或五列矩阵。没有通用 APDL 或 INP 求解器 |
| 稀疏投影 | [FEMatrices](../../nhp/fem/matrices.py) | 实数 CSR 及节点方程号，调用 **project(V)**，再调用 **to_model()**。复数节径矩阵保留在研究区 |
| 单元装配 | [assemble_t4、assemble_h8](../../nhp/fem/assembly.py) | 四节点四面体和八节点六面体。默认用 scikit-fem，选择 `backend="warp"` 后可指定 `device="cpu"` 或 `device="cuda:0"` |
| 周期性与整盘 | [assembly.py](../full_annulus/assembly.py) · [academic.py](../full_annulus/academic.py) | 非匹配周期面插值、整环与节径块。H8 和 H20 叶冠算例见[独立研究](../sector_mesh/run.py) |
| 降阶与界面柔度 | [craig_bampton](../../nhp/fem/reduction.py) · [柔度与频率导数](../interface_reduction/interface.py) | `cuda=True` 选择 cuDSS 求解内部线性系统，`enrich=True` 追加独立的惯性修正方向。两项可分别启用 |
| 非线性平衡 | [谐波包](../../nhp/harmonic/) · [Newton](../../nhp/local/newton.py) · [相邻叶片](../../nhp/models/blade.py) | 本文调用采样 Jenkins 元件及解析切线。双切向接触研究另见 [jenkins.py](../blade_contact/jenkins.py) 和 [petrov.py](../blade_contact/petrov.py) |

## 不下载叶盘网格，怎样核对装配和降阶？

[装配测试](../../tests/test_fem_backends.py)用共享面的四面体和六面体比较各后端的质量与刚度矩阵。[降阶测试](../../tests/test_fem_reduction.py)还检查两个容易漏掉的情况。

- **弱耦合**　两个边界坐标的耦合刚度分别为 0.5 和 $10^{-8}$。若共用一个幅值阈值，较弱的独立方向会被舍弃。先按列用质量范数归一化，再判断线性相关性，六自由度模型能保留两个边界坐标、一个固定界面模态和两个修正方向。
- **重根**　截断位置落在一组重根内部时，保留的子空间会随特征向量的选取改变。此时 `craig_bampton` 会报错，需增大 `modes` 至包含整组模态。

在仓库根目录运行以下命令。可选后端缺失时，对应测试会跳过。

~~~bash
python -m unittest discover -s tests -p test_fem_backends.py
python -m unittest discover -s tests -p test_fem_reduction.py
~~~

## 本机实测

以 [Academic Rotor](../full_annulus/academic.md) 的 4,467 个 T4 单元装配一个扇区，生成 18 叶、60,912 自由度的实数整盘。每扇区保留原节点 459 的局部 x、z 两个分量。共 36 个边界自由度和 60,876 个内部自由度。CPU 和 GPU 都使用双精度。

[运行脚本](run.py) 在 Windows、RTX 5090 Laptop、CUDA Toolkit 13.3、Python 3.11、NumPy 2.4.6、SciPy 1.17.1、PyTorch 2.13.0+cpu 上执行。三次独立 Python 进程，CPU 路径在前，BLAS/OMP 线程数设置为 1。下表是实测秒数的中位数。

| 计算阶段 | CPU | GPU 辅助 |
|---|---:|---:|
| T4 扇区装配 | 0.0487 | 已有内核缓存的进程首次调用 0.4670，同进程第二次 0.0084 |
| 内部刚度分解、36 个静力右端及 36 个惯性修正右端 | 8.486 | 0.710 |
| 前 18 个固定界面模态 | 6.768 | 1.182 |
| 以上两个稀疏求解阶段合计，逐次相加再取中位数 | 15.335 | 1.901 |
| 90 维基底的矩阵投影，均在 CPU | 0.205 | 0.218 |
| 90 维模型单频 Newton，均在 CPU | 0.131 | 0.130 |

**约 8.1 倍是旧版两次分解的历史计时，仅适用于两段稀疏求解。** CPU 使用 SuperLU 的 MMD_AT_PLUS_A 排序，GPU 使用 cuDSS 的正定模式，两者分解算法不同。GPU 模态求解仍由 CPU 的 ARPACK 控制，稀疏逆作用交给 GPU。计时含求解器初始化、相应数据传输和第二次分解，未包含读网格、周期拼接、提取子阵、基底正交化及残差检查。未对比多线程 CPU Cholesky。Warp 首次无缓存编译和装配约 13 秒。一次小模型计算可以直接走 CPU。

- 两条路径的 T4 质量和刚度矩阵相对 Frobenius 差分别约为 $1.89\times10^{-15}$ 和 $1.05\times10^{-15}$。
- 静力相对残差低于 $1.4\times10^{-14}$，固定界面模态最大相对残差低于 $1.6\times10^{-11}$。三轮 CPU/GPU 最大相对频差低于 $1.8\times10^{-13}$。
- 加入**人为定义的相邻叶片连接**后，两个降阶维数下，36 个物理坐标的全部 Fourier 系数向量在 CPU/GPU 两条路径间的相对差均低于 $2\times10^{-11}$。重复特征值的振型可在子空间内旋转，因此直接比较物理坐标。

## 刚度分解怎样重复利用

令 $b$ 为保留坐标，$i$ 为内部坐标。第一步计算

$$
K_{ii}\Psi=-K_{ib},\qquad K_{ii}\Phi=M_{ii}\Phi\Lambda,\qquad
V_0=\begin{bmatrix}I&0\\\Psi&\Phi\end{bmatrix}.
$$

只取 $V_0$ 的 54 个坐标时，140 Hz、节径 2、无接头的线性响应相对误差为 **4.61%**。参照值为相同网格的全阶复数节径方程在第 0 扇区两个保留坐标的响应。即使两后端完全一致，截断误差仍可能很大。

在无内部外载的无阻尼模型中令 $s=\omega^2$，由 $(K_{ii}-sM_{ii})U(s)=-K_{ib}+sM_{ib}$ 得

$$
U(s)=\Psi+sR+O(s^2),\quad
K_{ii}R=M_{ib}+M_{ii}\Psi,\quad
R_\perp=R-\Phi(\Phi^TM_{ii}R).
$$

对 $R_\perp$ 做质量正交化，去掉数值相关方向，追加到内部基底。这里 $C=4M$，同一推导可用复变量 $s=\omega^2-4\mathrm i\omega$。实际用的是实数基底。修正右端和原静力块形状相同，复用分解，只多一次批量回代。90 维基底在相同测点的线性相对误差降到 **$3.16\times10^{-6}$**。这只验证了一个频点，完整频带和各高次谐波还要分别比较。

~~~python
from nhp.fem import craig_bampton

# fe 为已约束实数 FEMatrices，boundary 是保留的物理方程编号
V, fixed_hz, stats = craig_bampton(fe, boundary, modes=18, cuda=True, enrich=True)
reduced = fe.project(V)
model = reduced.to_model()
# 对一般载荷、接触点和测点，另算 V.T @ f、B @ V、L @ V
~~~

**当前实现每次降阶只分解一次。** nvmath 1.1 的高层接口要求右端同形。[CUDA 后端](../../nhp/fem/_cudss.py)通过公开绑定为同一块列主序显存创建多列与单列描述符。求 $\Psi$、$R$ 时整块回代，ARPACK 求 $K_{ii}^{-1}v$ 时只使用第一列。两者都使用同一组稀疏因子。用 `python -m unittest discover -s tests -p "test_fem_reduction.py" -v` 检查分解次数、切换列数和端口柔度，CUDA 测试需要可用的可选后端。

内部 $K_{ii}, M_{ii}$ 应实对称正定。实现检查对称性、分解状态与结果残差，无法为任意输入证明正定。未约束的刚体、乘子、转速相关陀螺项和复数行波矩阵不能直接套用此路径。变频复动刚度一般不再正定，不能继续复用静力分解代替动力解。

**非线性接回试验。** Academic Rotor 没有叶冠接头。这里假设 $C=4M$，各扇区局部行波力幅值为 $(1,0.1)$ N，节径 2。用现有 BladeFriction 在相邻扇区局部坐标间接入教学元件，$k_t=10^6$ N/m、$k_n=2\times10^6$ N/m、$N_0=1$ N、$\mu=0.3$、角度 $45^\circ$。140 Hz，直流与基波、128 相位点。54 维和 90 维的第一个保留坐标基波分别为 0.679214 和 0.686761 μm，均需 4 次 Newton 校正。这里只检验数据流和后端一致性，不代表真实叶冠，未验证非线性全阶误差。

## 开源组件与替换成本

| 组件 | 可用程度和限制 |
|---|---|
| [Warp FEM](https://github.com/NVIDIA/warp/tree/main/warp/examples/fem) · Apache-2.0 | [Warp 装配](../../nhp/fem/warp.py) 已跑通三维弹性、一致质量、GPU 块稀疏转 SciPy CSR。周期约束与整环拼接仍复用现有代码 |
| [nvmath-python](https://docs.nvidia.com/cuda/nvmath-python/latest/host-apis/sparse/generated/nvmath.sparse.advanced.DirectSolver.html) · Apache-2.0 | 可直接传 SciPy CSR 与列主序 NumPy 右端。底层 [cuDSS](https://pypi.org/project/nvidia-cudss-cu13/) 采用 NVIDIA 专用许可。Python 接口仍属实验性 |
| [scikit-fem](https://github.com/kinnala/scikit-fem) | CPU 装配依赖少，已用于独立 H8 与 H20 计算。适合核对单元和边界 |
| [AMfe](https://github.com/AppliedMechanics/AMfe/blob/913d14efca4ac130c137afeee55027c785830b9d/amfe/mor/reduction_basis.py) · BSD-3 | 有 Craig–Bampton 和可替换线性求解函数。当前研究保留显式分块，便于批量回代、处理保留坐标顺序 |
| [torch-fem](https://github.com/meyer-nils/torch-fem/blob/main/src/torchfem/sparse.py) · MIT | 可用 PyTorch 装配和求导。核过的 0.16.0 版中部分直接解和广义模态仍经 CPU。与现有纯 CPU PyTorch 共用时要另备 CUDA 环境 |
| [CuPy eigsh](https://docs.cupy.dev/en/v14.3.0/reference/generated/cupyx.scipy.sparse.linalg.eigsh.html) · MIT | 14.3.0 未实现广义质量矩阵传参。可另试 [LOBPCG](https://docs.cupy.dev/en/stable/reference/generated/cupyx.scipy.sparse.linalg.lobpcg.html)，其中 B 是质量矩阵，M 是预条件器。勿对 $M^{-1}K$ 直接使用普通对称特征值算法 |
| [PETSc / SuperLU_DIST](https://petsc.org/release/manualpages/Mat/MATSOLVERSUPERLU_DIST/) 和 [SLEPc](https://slepc.upv.es/release/documentation/manual/extra.html) | 若要求底层求解器源码也可审查，可优先评估这一路线。MPI、编译和设备端预条件器使接入成本较高，未在本机试跑 |

## 复算

在仓库根目录运行。默认使用 scikit-fem 装配，CPU 计算无需 CUDA 或 Warp。数据准备见 [Academic Rotor](../full_annulus/academic.md)。以下 GPU 安装示例适用于独立的 CUDA 13 环境。实测使用系统 Toolkit、临时安装目录和 cuDSS 1.0.0.35，未替换原项目的 PyTorch。

~~~bash
python -m pip install -e ".[fem]"
python -m research.full_annulus.academic --download
python -m research.cuda_fem.run
python -m pip install -e ".[fem,warp,cuda]"
python -m research.cuda_fem.benchmark --warp
python -m research.cuda_fem.run --compare
~~~

首次调用 --compare 会依次执行 CPU 和 GPU 两条路径。API 版本、显存、稀疏填充和实际线程数均会影响速度。将降阶模型送入现有非线性迭代时仍用 CPU，保留静态基底并不自动提供它对几何或转速的导数。
