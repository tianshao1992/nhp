# Academic Rotor 的 18 扇区整盘

**可用它检验整盘稀疏装配和行波计算。** 公开数据给出一个 20° 的三维叶片–轮盘扇区。这里用相同扇区构建了 60,912 自由度的调谐整盘，求解静止时的线性模态。盘体的两侧切面需要传递连续位移。它们没有物理间隙，不能直接当作叶根或叶冠摩擦面。

## 文件和运行入口

[原论文](https://doi.org/10.1098/rspa.2021.0833)研究随机失谐。[Dryad 网格](https://doi.org/10.5061/dryad.crjdfn360)采用 CC0 1.0，[Zenodo 代码包](https://doi.org/10.5281/zenodo.5985624)标注 MIT。Dryad 下载 API 本次要求身份验证，故读取了 Zenodo ZIP 内的 `Codesupdated/Blade.xlsx`。工作簿的 SHA-256 与 [Dryad 文件清单](https://datadryad.org/api/v2/versions/250689/files)完全一致。脚本仅解析已校验的数值表，没有运行下载的 MATLAB 程序。

在仓库根目录运行以下命令。首次下载约 267 kB，原始文件留在本地 `research/full_annulus/results/academic/`。

```bash
python -m research.full_annulus.academic --download
python -m research.full_annulus.academic --order 9
python -m research.full_annulus.academic --file /path/to/Blade.xlsx --order 2
python -m unittest discover -s tests -p test_academic_rotor.py
```

[读取和自检](academic.py)支持独立工作簿或原始 ZIP。[装配函数](assembly.py)用 NumPy 和 SciPy 生成实稀疏矩阵。以下代码在内存中构建完整整盘和节径 2 的复矩阵。

```python
from nhp.fem import FEMatrices
from research.full_annulus.academic import PITCH, SECTORS, make_blocks, read_sector
from research.full_annulus.assembly import cyclic, ring, tetrahedra

mesh = read_sector()
sector = tetrahedra(mesh.x, mesh.cells, young=210e9, poisson=0.3, density=7800)
free, m, k = make_blocks(mesh, sector)
annulus = FEMatrices(M=ring(*m, SECTORS), K=ring(*k, SECTORS))
M2, K2 = cyclic(*m, 2 * PITCH), cyclic(*k, 2 * PITCH)
print(annulus.K.shape, K2.shape)  # (60912, 60912) (3384, 3384)
```

整盘保留稀疏格式。稠密谐波平衡求解前应先投影到低维实基底。节径块是复数 Hermitian 矩阵，直接使用 SciPy 求解。不要把虚部丢掉后交给实数型的 `FEMatrices`。

## 节点、材料与单位

工作簿给出几何和单元拓扑。公开包没有直接提供组装好的 $M,K$。本次取 MATLAB 主程序 `bladeddiscAcad.m` 中的平均弹性模量 $E=210$ GPa、$\nu=0.3$、$\rho=7800$ kg/m³，坐标按 m 使用。采用各向同性线性四面体和一致质量矩阵，令转速为零，各扇区材料均匀，忽略结构阻尼和随机场。单扇区质量为 16.318960 kg，复制后整盘为 293.741284 kg。

| 原始表 | 读取与编号 |
|---|---|
| `Node_coord`、`node_dof`、`nodes_dofs` | 原节点标签至 1248，其中 12 行未参与单元且自由度为零。使用后两表核对并压紧至 1236 个有效节点。节点 $i$ 的原标签为 `mesh.labels[i]`，未约束的 xyz 方程号为 $3i+(0,1,2)$ |
| `ele_node` | 4467 个四节点四面体，按原标签映射至 `mesh.cells`，检查有向体积为正 |
| `fixed_node` | 固定内孔 29 个节点的三个平移分量。每侧切面上另含的 7 个固定节点参与几何插值，位移固定为零 |
| `left_edge`、`right_edge` | 盘体两侧各有 79 个自由节点，方位角约 83.5° 和 103.5°。默认保留左侧，右侧由相邻扇区左侧插值 |
| `load`、`disp_node` | 原标签分别为 459、884。零起点扇区 0 的独立 xyz 方程分别是 1125–1127 和 2391–2393。保留载荷、测点位置，本次无外力 |

约束后的独立节点用 `mesh.labels[free]` 找回原标签。扇区 $s$ 的独立节点 $j$ 对应整盘方程 $3384s+3j+(0,1,2)$，$s=0,\ldots,17$。向量分量采用各扇区局部直角轴，扇区 $s$ 转到全局需左乘 $R_z(s\,20^\circ)$。不在 `free` 中的从面节点须用下面的插值关系恢复。

## 切面为何必须检查

把左侧几何绕 $z$ 轴正向转过 20° 后，按两个表的行号一一配对，最远的节点相距 **193.0171 mm**。即便对每个左侧节点取最近右侧节点，最大距离仍有 **4.5883 mm**。公开 MATLAB 脚本用单位块连接连续扇区，因此本次几何处理会改变连接关系。

对每侧，从原四面体提取仅出现一次、位于该切面上的 132 个外表三角形。对每个从面节点，在 $(r,z)$ 平面求主面三角形的重心权重 $w_i$，使

$$
\sum_{i=1}^3 w_i(1,r_i,z_i)=(1,r,z).
$$

选择最小权重最大的三角形，保持网格坐标不变。少数外边界点略微越界，允许微小线性外推。若最小权重低于 $-10^{-3}$ 或旋转插值后的三维位置误差超过 $5\,\mu\mathrm m$，脚本报错。这两个阈值只用于本数据。默认主从方向实算最小权重为 $-0.000696$，最大位置差为 $1.936\,\mu\mathrm m$。单面节点插值只保证从侧节点满足位移约束，未强制两个三角剖分上处处相同。

用 $T_0$ 放置本扇区独立坐标，$T_1$ 合并相邻扇区的插值与向量旋转。对每个扇区和任一对称结构矩阵 $A\in\{M,K\}$，

$$
u_s=T_0q_s+T_1q_{(s+1)\bmod 18},\qquad
D=T_0^\top A T_0+T_1^\top A T_1,\qquad
B=T_0^\top A T_1 .
$$

于是整盘每一行块的作用是 $Dq_s+Bq_{s+1}+B^\top q_{s-1}$。对节径 $h$，取 $\phi=2\pi h/18$ 和 $q_{s+1}=e^{-i\phi}q_s$，对应矩阵为

$$
A_h=D+e^{-i\phi}B+e^{i\phi}B^\top.
$$

实整盘与复节径块由同一组 $D,B$ 构成。若后续加入失谐或非周期接触，单个节径块通常无法独立描述响应。

## 数值核验

每扇区保留 $3(1236-29-79)=3384$ 个方程。实际组装的整盘 $M,K$ 分别含 864,846 和 2,394,216 个非零项。对每个独立节径 $h=0,\ldots,9$，用确定性随机向量构造行波，比较整盘矩阵乘积与节径块乘积，最大相对差小于 $5\times10^{-16}$。再解 $K_hv=\lambda M_hv$，前四个特征对的最大相对残差 $\|K_hv-\lambda M_hv\|/\|K_hv\|$ 小于 $4\times10^{-10}$。

| 节径 $h$ | 第 1 阶 Hz | 第 2 阶 Hz | 第 3 阶 Hz | 第 4 阶 Hz |
|---:|---:|---:|---:|---:|
| 0 | 149.9969 | 546.4467 | 858.6468 | 1109.3724 |
| 1 | 150.4709 | 542.6543 | 857.4279 | 1137.8912 |
| 2 | 150.6578 | 563.6681 | 856.3056 | 1167.6926 |
| 3 | 150.9387 | 623.2517 | 857.0043 | 1209.9414 |
| 4 | 151.0535 | 654.7971 | 857.8188 | 1230.5277 |
| 5 | 151.0970 | 670.3009 | 858.3496 | 1240.2725 |
| 6 | 151.1143 | 678.8127 | 858.6806 | 1245.4832 |
| 7 | 151.1209 | 683.6749 | 858.8817 | 1248.4064 |
| 8 | 151.1231 | 686.2280 | 858.9905 | 1249.9242 |
| 9 | 151.1237 | 687.0274 | 859.0249 | 1250.3969 |

同一节径内按频率升序排列。交换主从面、反转扇区编号再计算，40 个频率中相对变化最大的一项为节径 0 的第 4 阶，从 1109.3724 Hz 降至 1108.9144 Hz，约 0.0413%。这是插值方向敏感度，不能作为网格收敛误差上界。上述数值来自本仓库的均匀材料模型，未比较论文的随机响应或物理试验。

[离线单元测试](../../tests/test_academic_rotor.py)另用小型合成算例核对刚体运动、均匀应变、切面仿射场、旋转符号、固定边位移和全环能量。要研究 Petrov 式摩擦分离，仍需独立的接触双面、局部坐标、静态预载与本构参数。可先用 [TurboTopo](../blade_contact/README.md) 验证接触求解器。
