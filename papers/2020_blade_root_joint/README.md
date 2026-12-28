# 叶根接头建模

[Blade Root Joint Modelling and Analysis of Effects of Their Geometry Variability on the Nonlinear Forced Response of Tuned and Mistuned Bladed Disks](https://doi.org/10.1115/GT2020-15225)

## 算例和图号

- 图1–10　接触压力、模态截断、谐波截断及多点约束
- 图11–24　接触离散、刚度、调谐与各向异性失谐响应

## 复算所需输入

缺少面片面积、预压分布、节点对应、约束、模态和失谐数据。原文工况尚未复算。下方叶冠实验使用独立设置。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
k_i=\kappa_i A_i,\qquad K_c=S^T\operatorname{diag}(k_i)S
$$

文中 $10^4$–$10^8$ MPa/mm 是面刚度。先乘节点分摊面积得到 N/mm，再分开检查网格、模态和谐波收敛。

## 八叶盘叶冠扩展 · 接触面分组与局部滑移

[加密算例](patches.py)复用下面的双切向接触定律，在四档网格上分别对照等宽分区和节点求积。运行 `python -m papers.2020_blade_root_joint.patches --split 1` 可从原网格开始。详见[面积分摊、频响对比与三种离散误差](../../docs/shroud_patches.md)。

原文图 6、10–17 改变谐波截断和叶根接触节点数，观察受迫响应、滑移与分离。这里保持八叶盘的 H8 网格、结构方程、外力和总法载不变，仅把一个叶冠上的 16 对接触点合并为 1、4 或 16 个分区。

预载 3 N、保留基波时，三种离散的最大采样幅值为 7.174、7.140、7.129 µm，都在 2805 Hz。局部状态更敏感。2800 Hz、三阶谐波、0.105 N 下，单分区没有分离，16 区中有 4 区出现分离。4.6 N 下，单分区全粘，16 区中有 4 区出现滑移。

令 $a_i$ 为节点面积分数，$\Omega_j$ 为第 $j$ 个分区，$A_j=\sum_{i\in\Omega_j}a_i$。分区运动取面积均值，分区反力乘相同权重回传到节点，

$$
L_{ij}=\mathbf{1}_{i\in\Omega_j}\frac{a_i}{A_j},\qquad
u_{\mathrm{patch}}=L^T u,\qquad f_{\mathrm{node}}=L f_{\mathrm{patch}}.
$$

三向分量分别应用同一矩阵。每区的法、切刚度与预载同时乘 $A_j$，虚功与总量保持不变。沿用[分布接触算例](../2019_anisotropic_response/fem.py)的逐谐波稀疏回代和双切向 Jenkins 模型。每个频点从全粘初值独立求解，曲线只连接采样点，无法据此区分相邻分支或证明峰频不变。

在 2800 Hz、3 N、16 区和 128 相位下，谐波数取 1、3、5 时幅值为 7.10285、7.09896、7.10776 µm。截断误差未单调下降。扫频的 39 个工况全部保持 64 相位。若 Anderson 在 75 步内未收敛，从相同全粘预测出发改用阻尼 Newton。表中 `first_failure` 保留首次失败，`iteration` 标明最终方法。详见[固定网格的成对试验](../../docs/distributed_balance.md)。增大相位数属于精度试验，另行比较。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2020_blade_root_joint.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
