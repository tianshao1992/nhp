# 哪些公开叶片有限元模型适合验证 Petrov 接触算法？

**后续研究**　[三维叶根摩擦接触的收敛性](study.md) · [12、18 和 22 叶完整叶盘](../full_annulus/README.md)

2026-12-17 至 18 日核验 · [运行入口](run.py) · [矩阵和接触映射](turbotopo.py) · [三维接触对照](dlft.py) · [另外两套模型的线性核验](modes.py)

**先用 TurboTopo 做叶根受迫响应，再用双燕尾试件验证摩擦耗能，最后用 NLstep 检查叶尖碰摩和大规模降阶。** 前两套适合研究叶根。第三套是压气机叶尖与机匣，物理边界不同。三套均已读取原始数值文件。公开的数值算例和实验试件都不能直接代表某台发动机。

| 数据和出处 | 已拿到的输入 | 本次实际核验 | 能回答的问题 |
|---|---|---|---|
| [Safran pyHarm · TurboTopo](https://gitlab.com/drti/pyharm/-/tree/ce9588a84e3e702317c30d8663ae527c26c522f0/tests/nonregression/NonRegressionData/turbotopo) | 三维叶片、盘扇区两个超单元，268 个广义坐标，36 对摩擦接触点，输入、参考曲线 | 40 点非线性频响复算，直流项、方向和步长对比 | 界面装配是否正确，频响能否对上公开数值解 |
| [Botto · 双燕尾模拟叶片](https://doi.org/10.17632/xkssd7gr92.1) | 三个部件，16 档轴载，132 对接触点，CAD、自由衰减及损耗因子 | 读入 MAT，约束底座，三档全粘模态 | 预载对频率和摩擦耗能有什么影响 |
| [NLstep · Example 03](https://github.com/maltekrack/NLstep/tree/08cec47b8795e18bac070841ead413bf10e7f6f4/EXAMPLES/03_bladeCasingRubbing) | 全阶有限元矩阵、自由度表、网格、16 个叶尖接触点 | 61,098 自由度稀疏模态与投影 | 接触自由度能否保留，降阶后能否描述机匣碰摩 |

## 1　TurboTopo 的复算结果

[配套教程第 2 节](https://gitlab.com/drti/pyharm/-/blob/ce9588a84e3e702317c30d8663ae527c26c522f0/Tutorials/Tuto_007_SuperElements_3D_Blade.ipynb)明确给出叶片和盘扇区的摩擦连接。叶片网格有 600 个节点、315 个单元，盘扇区有 786 个节点、485 个单元。HDF5 提供的是已降阶的质量和刚度矩阵。叶片保留 $40\times3+20=140$ 个坐标，盘扇区保留 $36\times3+20=128$ 个坐标。原始全阶组装矩阵、整圈周期边界及实机转速工况没有随这四个文件提供。

输入中的两个部件均用 $C=4M$。叶片保留点索引 4、方向 1 对应实体节点 1055 的全局 Y 向，余弦激励幅值 0.1，同点同向观测。每个连接器设 $N_0=70,\ \mu=0.4,\ g=0$，每周期 64 个相位点。这里保留输入文件单位，避免将幅值或法向力误标为已经校准的试验量。

参考 CSV 有 40 行，实际范围 5430 至 5465.745753 rad/s。最大采样值 **1.624044182** 出现在 **5452.299511 rad/s**。表中各行都取这一频率，未进行连续峰值校正。按教程计算测点 Fourier 系数的二范数，含直流时 $A=\sqrt{a_0^2+a_1^2+b_1^2}$。它与基波幅值、位移时程最大值和 RMS 的定义均有区别。

| 模型与设置 | 该频率下的 $A$ | 相对公开曲线的最大逐点绝对相对差 |
|---|---:|---:|
| 保留直流与基波，沿用发布的接触方向 | 1.624044672 | 0.018142% |
| 只保留基波 | 1.671190447 | 2.926279% |
| 直流与基波，仅改变 937 / 271 这一对的局部坐标系 | 1.628764395 | 0.290646% |
| 三个方向全部刚性绑定 | 2.101919645 | 39.600167% |

**直流分量影响滑移阈值。** [最初的输入](https://gitlab.com/drti/pyharm/-/blob/e7fe633664d62090a3b30decb7a8f45a48ff3eb8/tests/nonregression/NonRegressionData/turbotopo/input_file.json)与教程都用 `nh=1`，包含直流项。[当前核验版本](https://gitlab.com/drti/pyharm/-/blob/ce9588a84e3e702317c30d8663ae527c26c522f0/tests/nonregression/NonRegressionData/turbotopo/input_file.json)用 `nh=[1]`，按[阶次定义](https://gitlab.com/drti/pyharm/-/blob/ce9588a84e3e702317c30d8663ae527c26c522f0/src/pyHarm/DynamicOperator.py)只含基波。两个版本的 `ref_sol.csv` 字节相同。即使外力均值为零，时变法向力和切向记忆也会产生常值项。删除常值项会改变整个周期内的力平衡。

**一对方向值得复核。** 由 `LOCF` 和 `LOCA` 独立核对节点和分量，36 对坐标逐一重合。按网格两斜面各有 18 对，发布的坐标系标签为 19 和 17。节点 937 / 271 位于正 Y 接触面，给定法向与该面拟合法向的绝对点积约 $1.1\times10^{-6}$。第一行保留原输入，第三行将这一对从 `leftside` 换到 `rightside`。该变化对参考最高点造成约 0.291% 的幅值变化。几何检查本身无法确定作者的建模意图。

### 如何从矩阵求到频响

对第 $i$ 对接触点，用 $P^a_i,P^d_i$ 提取两个部件的三向平移。将局部法向及两个切向归一化，按行组成 $R_i$。叠放 $B_i=R_i(P^a_i-P^d_i)$ 得 $B\in\mathbb R^{108\times268}$。本例各对不共用节点，满足 $BB^\top=2I$。先将两侧平移绑定，构造 $BV=0$，用 `FEMatrices.project(V)` 得到 160 维模型。一阶固有频率为 **867.887930 Hz**，即 **5453.100693 rad/s**。在首、尾和参考最高点分别用投影与约束反力方程交叉核验全粘幅值。

在静态与基波分别构造动刚度。给定相对位移 $d_h$ 时，解以下线性方程，得到位移和约束反力关于 $d_h$ 的仿射关系。

$$
Z_h=K-(h\omega)^2M+\mathrm{i}h\omega C,\qquad
\begin{bmatrix}Z_h&B^\top\\ B&0\end{bmatrix}
\begin{bmatrix}x_h\\\lambda_h\end{bmatrix}
=\begin{bmatrix}f_h\\ d_h\end{bmatrix}.
$$

按 [pyHarm DLFT3D 离散规则](https://gitlab.com/drti/pyharm/-/tree/ce9588a84e3e702317c30d8663ae527c26c522f0/src/pyHarm/Elements/NodeToNodeElements/DLFTElements)，取 $q=\varepsilon d$，在时域对试算乘子 $\lambda+q$ 作法向截断和双切向摩擦圆修正。令 $\mathcal C$ 表示修正量投回所选 Fourier 阶次，求 $\mathcal C(\lambda(q)+q)-q=0$。这里 $\varepsilon=387828$ 是 DLFT 的数值罚参数，不能用作 Petrov 模型的物理接触刚度。

本研究脚本以局部前向差分组成切线，定频 Newton 用上一频点的解启动。对目标落在 5446 至 5461 rad/s 的区间细分至步长不超过 0.1 rad/s。只把 CSV 的频率交给求解器。回代到 268 维结构后，基准 40 点的最大平衡残差范数为 $4.78\times10^{-9}$。以上属于独立数值对照，未执行上游原生测试，也没有实测频响用于校准。

### 为什么还要检查路径和历史

- **残差小仍可能走到另一条响应。** 从 5430 跳到 5449.3 rad/s 后以约 0.5 rad/s 前进，在同一个 5452.299511 rad/s 处得到 1.425419379，残差 $1.28\times10^{-9}$，8 对触发法向截断。基准路径的 40 个输出点均未检出截断。粗步长结果有待独立验证，无法据此认定存在物理孤立支或稳定分离轨道。
- **步长变小可能遇到新的困难点。** 步长上限改成 0.05 时，新增 5454.00189117 rad/s 处，按照上游三周期历史更新，Newton 在 30 次内未收敛。保持同一初值，将历史循环改成 6 和 12 次后分别得到 1.546325879 和 1.546321400。6 次循环完成加密扫频，与基准 40 点最大相对差 0.018356%。这说明离散接触历史值得单独检查，仍需检验周期闭合、相位采样和谐波截断的收敛。
- **分离需要专门测试。** 当前脚本严格针对这个算例。上游法向试算量达到预载时将其清零，切向半径依其离散公式计算。将这个规则外推到真实分离工况前，必须核实实际法向力、切力卸载和预载补偿。基准数据尚未验证真实分离段。

## 2　双燕尾试件能验证什么

[原始数据及说明](https://data.mendeley.com/datasets/xkssd7gr92/1) · [完整 ZIP，约 2.43 GB](https://data.mendeley.com/public-api/zip/xkssd7gr92/download/1) · 许可 CC BY 4.0。数据集登记人为 Daniele Botto，试验工作见该页所列 Glorioso 与 Botto 文献。下载包中已核验 `FE_Reduced_Model.mat`、作者示例脚本与表格。本节只核验全粘模型。另见[74 条原始衰减的时间配准与损耗辨识](../mistuning/botto.md)和[16 档有限元与两种约束](../mistuning/botto_fe.md)。

试件两端都有燕尾槽。全局顺序是负 X 槽座、叶片、正 X 槽座，维数为 $673+622+673=1968$。依据 `View_FE_reduced_Model.m` 固定两底座共 702 个坐标后余 1266 个。`CONNECTIVITY` 提供四面各 33 对三向平移。再作刚性全粘绑定，余 870 个坐标。轴向载荷为 1 N 及 2 至 30 kN、每档 2 kN。轴向总载荷不能直接当作每点法向预载。

| 轴载 | 作者脚本使用固定 `M_GLOB` 的一阶频率 | 同档 `Blade.M` 与刚度配对 |
|---|---:|---:|
| 1 N | 544.93902 Hz | 544.93902 Hz |
| 4 kN | 550.38400 Hz | 550.38566 Hz |
| 30 kN | 584.41873 Hz | 584.43184 Hz |

两列均为本次计算的全粘极限。全局质量矩阵中的叶片块对应第一档轴载。后续建议保留固定质量作为复算对照，同时评估按档更新的影响。模型需要补充或辨识接触刚度、摩擦系数、压力分布和结构阻尼。实测数据是撤去激振杆后的前两阶弯曲自由衰减，适合比较幅值相关频率和损耗因子。若再计算强迫频响，需要另行定义激振与测量条件。

## 3　叶尖与机匣的模型

[NLstep 脚本](https://github.com/maltekrack/NLstep/blob/08cec47b8795e18bac070841ead413bf10e7f6f4/EXAMPLES/03_bladeCasingRubbing/bladeCasingRubbing.m) · [有限元输入和矩阵压缩包](https://github.com/maltekrack/NLstep/tree/08cec47b8795e18bac070841ead413bf10e7f6f4/EXAMPLES/03_bladeCasingRubbing/FEmodel) · [方法论文](https://doi.org/10.1016/j.compstruc.2021.106698)。NLstep 脚本为 GPL-3.0-or-later。脚本称 NASA Rotor 37，`blade.inp` 标题为 NACE blade。这里沿用算例编号，未独立认证 NASA 原尺寸几何。

`blade.dof` 给出方程顺序，`blade.mas` 和 `blade.sti` 为从 1 起始的上三角三列坐标。以 `read_abaqus(format="coordinate", storage="upper", dofs=...)` 读入，确认 16 节点共 48 个界面坐标。固定根部、无离心刚化、无接触时，前六阶为 **312.123、922.806、1165.622、1749.990、2323.005、2542.124 Hz**。稀疏特征方程的最大相对残差为 $1.06\times10^{-8}$，用六模态投影复核。仅保留六阶不能用于预测碰摩。原例使用 MacNeal 降阶、时变间隙和相对速度、三维刚性接触及时间步进，尚未复算这些响应。

## 4　如何进入 Petrov 分析

| 顺序 | 可复用部分 | 新增工作和验收 |
|---|---|---|
| 叶根多点接触 | 现有 [FE 投影](../../nhp/fem/matrices.py)、[2003 接触算法](../../papers/2003_friction_interface/README.md)与本文的 $B$ | 保留两个切向和一个法向，用 $W_i=B_iV$ 提取相对位移，以 $\sum_i W_i^\top f_i$ 回装。先检查虚功、力平衡、全粘和完全分离极限 |
| 有限刚度与分离 | [Petrov 与 Ewins 的摩擦界面](https://doi.org/10.1115/1.1539868)、[平面摩擦轨迹](../../papers/2003_time_domain_friction/README.md) | 为每点独立保存滑移历史，约束 $\|\mathbf T_i\|\le\mu_i N_i$。全分离时实际力归零，补偿静预载。以面刚度乘分摊面积得到节点刚度，先明确是否包含预应力切线 |
| 受迫峰与导数 | [2006 驻值条件](https://doi.org/10.1115/GT2006-90147)、[2010 柔度修正](https://doi.org/10.1115/GT2010-23295) | 扫 $N_0,\mu,k_n,k_t$ 和激振，比较弧长支、校正峰、耗能与接触状态。对同一分支做参数差分核验，之后再比较解析和自动微分 |
| 试验和大系统 | [2020 叶根接头](https://doi.org/10.1115/GT2020-15225)、[2022 ContaDyn](https://doi.org/10.1115/GT2022-82040) | 双燕尾试件先辨识再留出载荷验证。叶盘还需节径相位、转速相关刚化和失谐。稳定性须在变分方程中保留各点历史，现有两自由度摩擦稳定性程序不能直接用于叶盘 |

**当前接口的边界。** `nhp.forces.Friction` 处理单切向和单法向。两个独立 Jenkins 元件会给出方形切向力域，无法代替三维摩擦圆。现有 [有限元计划](../../docs/fem_plan.md)中的逐阶凝聚可降低高阶 Fourier 矩阵的成本。268 维结构若直接保留直流至 10 阶并保留直流正弦占位，单块双精度稠密矩阵约 265 MiB，已超过默认 256 MiB。应先做接口凝聚，再扩大谐波阶数。

检索还核对了 [Academic Rotor 的 Dryad 记录](https://doi.org/10.5061/dryad.crjdfn360)和[同题 Zenodo 记录](https://doi.org/10.5281/zenodo.5985624)，适合旋转失谐研究，目录说明未给出可直接复算的摩擦连接器。[UPD-2BM](https://github.com/dptrias/UPD-2BM) 可用于双叶片和平台下阻尼器的低维验证。本次没有找到与上述三套同等完整、可公开下载且直接包含 Petrov 工业整盘、叶冠或平台下阻尼器接触数据的模型。

## 5　复算与文件边界

在仓库根目录执行。`h5py` 是本研究读取 HDF5 所需的可选依赖。大型矩阵计算可将 BLAS 线程数设为 1 或 2，避免小型线性求解反复调度多线程。

```bash
python -m pip install -e ".[demo]" h5py
python -m research.blade_contact.run --download --check-path
python -m research.blade_contact.run
python -m unittest discover -s tests -p "test_research_blade_contact.py"
```

第一条求解命令只下载缺失的四个数据文件，并校验固定版本 SHA-256。后续运行可离线完成。输出 `results/comparison.png`、`results/frf.csv`。`--check-path` 另打印粗步长、困难点及加密结果，三周期未收敛的检查保留原始提示。独立的 [离线单元测试](../../tests/test_research_blade_contact.py) 无需下载数据。

另两套输入按上文来源单独取得，MAT 文件从 Mendeley 数据包提取，NLstep 矩阵 ZIP 保持压缩。放入本主题 `results/` 后运行。

```bash
python -m research.blade_contact.modes dovetail research/blade_contact/results/FE_Reduced_Model.mat
python -m research.blade_contact.modes casing research/blade_contact/results/matrices.zip
```

[pyHarm 软件许可](https://gitlab.com/drti/pyharm/-/blob/ce9588a84e3e702317c30d8663ae527c26c522f0/LICENSE)为 Apache-2.0。pyHarm 与 NLstep 仓库的模型文件未核实有单独的数据授权。此处提供出处、独立核验脚本和计算说明，原始数据与运行输出只保存在 Git 忽略的 `results/`，不随源码分发。
