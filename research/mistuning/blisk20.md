# 20 叶整体叶盘，从 MED 网格复核离心刚化

[只读入口](blisk20.py) · [预应力与几何刚度](prestress.py) · [合成测试](../../tests/test_blisk20.py) · [原项目固定版本](https://github.com/DNezzar/Turbomachine_modal_analysis/tree/d83c470dc0d915a27bb7b401d6bb4e3ca4fa8b9b)

**同一网格，静止和 10,000 rpm 各算一次。** 参考端为 code_aster 全轮计算，复核端为 NHP 旋转周期扇区。原项目使用参数化的一体式钛合金叶盘，能检验预应力、边界、分区和模态重数。没有逐叶制造偏差、叶冠接触、发动机实测或气动反馈。后续引入失谐时，建议把本例作为调谐极限检查。

## 输入、许可与核验范围

[DNezzar 的公开仓库](https://github.com/DNezzar/Turbomachine_modal_analysis/tree/d83c470dc0d915a27bb7b401d6bb4e3ca4fa8b9b)在所查版本未声明许可证。这里只提供独立的本地读取程序和合成测试。使用已有且获准使用的输入，复制、改编或再分发上游文件前需另行确定权限。检查器不会联网，不执行上游脚本，也不写出结果。

| 输入 | 核验用途 |
|---|---|
| [modal_roue.resu](https://github.com/DNezzar/Turbomachine_modal_analysis/blob/d83c470dc0d915a27bb7b401d6bb4e3ca4fa8b9b/modal_roue.resu) | 两组前 20 个频率和按排名计算的增幅，印刷精度为三位小数 |
| [modal_roue.mess](https://github.com/DNezzar/Turbomachine_modal_analysis/blob/d83c470dc0d915a27bb7b401d6bb4e3ca4fa8b9b/modal_roue.mess) | code_aster 17.4.0 日志中的全精度表、转速、约束、求解规模 |
| [roue_aubagee.med](https://github.com/DNezzar/Turbomachine_modal_analysis/blob/d83c470dc0d915a27bb7b401d6bb4e3ca4fa8b9b/roue_aubagee.med) | 38,360,367 字节的 Gmsh MED 网格，先核对 Git LFS 指针声明的 SHA-256 |
| [modal_roue.comm](https://github.com/DNezzar/Turbomachine_modal_analysis/blob/d83c470dc0d915a27bb7b401d6bb4e3ca4fa8b9b/modal_roue.comm) 和 [技术说明](https://github.com/DNezzar/Turbomachine_modal_analysis/blob/d83c470dc0d915a27bb7b401d6bb4e3ca4fa8b9b/note/note_modale.tex) | 核对假设。复算无需命令文件、704 MB 振型场或商业有限元软件 |

日志最终状态为 `<A>_ALARM`。`CALCCHAMP_1` 指出积分点应力 `SIEF_ELGA` 已经存在，跳过重复计算。本文保留这项告警，独立核查内力和频率。对照两个文本文件只能检出工况或数据传递问题，不能代替重新求解。

## 从 919,440 个自由度到每个行波 45,972 个

原模型采用 mm、t、s。读取坐标后乘 $10^{-3}$ 转为 m。弹性模量 $E=110$ GPa、泊松比 $\nu=0.31$、密度 $4430$ kg/m³。MED 连通表按局部节点的列存放，索引从 1 开始。转换至 C3D8 正方向时两面同时反序，采用零基排列 `[0,3,2,1,4,7,6,5]`。在扇区内的八个积分点逐单元检查雅可比，最小行列式为 $1.15\times10^{-11}$ m³。

- 全轮有 316,481 个节点，289,440 个实体 H8，其中叶片 84,480 个，轮盘 204,960 个。总网格数 342,081 另含 52,640 个表面四边形和 1 个轴心点。
- 上游 `SOLIDE` 将 10,000 个孔壁节点刚性连接至全固支的六自由度轴心点。删除中心点并直接约束孔壁后，$3(316481-1-10000)=919440$。日志中的 1,009,458 是加入对偶约束的方程总数。`RBE3` 允许不同的局部变形，不能这样消元。
- 以单元重心的方位角 $[-9^\circ,9^\circ)$ 选取完整单元。实际切面不平整。把全轮节点、单元重心绕 Z 轴旋转 $18^\circ$ 后做一一匹配，检查单元连接、固支集合不变，并检查 20 个扇区的像恰好覆盖每个实体一次。不能简单按节点角度裁掉跨界的单元。
- 扇区有 16,110 个节点和 14,472 个 H8。513 个节点固支，286 对周期节点中 13 对已固支，独立自由度 $3(16110-513-286+13)=45972$。

## 为什么上升了 5% 到 7%

转速为 $n$ rpm，角速度 $\Omega=2\pi n/60$ rad/s。使用未变形几何、线弹性和一致质量矩阵。先用零空间阶次 $T=T_0+T_1$ 求静力平衡，不能用受迫响应的相位替代静态相位。

$$
a_i=\Omega^2(x_i,y_i,0)^T,\quad f=M a,\quad
(T^T K T)q=T^T f,\quad u=Tq,\quad r=Ku-f .
$$

这里 $r$ 包含孔壁反力和周期切面上的约束力。单扇区切面力在不同方向，不能只用孔壁反力平衡体力。取拉应力为正，在 $2^3$ 个积分点计算

$$
\varepsilon=\tfrac12(\nabla u+\nabla u^T),\quad
\sigma=\lambda\,\mathrm{tr}(\varepsilon)I+2\mu\varepsilon,\quad
(K_g)_{ab}=\int_V (\nabla N_a)^T\sigma\nabla N_b\,dV\, I_3 .
$$

径向拉伸会增加横向弯曲的恢复力。对每个空间阶次 $j=0,\ldots,10$，取 $T_j=T_0+e^{-2\pi i j/20}T_1$，分别用零初应力和离心初应力求解

$$
T_j^H(K+K_g)T_j v=(2\pi f_j)^2T_j^H M T_j v .
$$

每个阶次保留两根，先要求最低的第二根与最高的第一根之间留有可分辨的间距。第 0 和 10 阶各出现一次，其余九阶各有两条共轭行波。按此重数还原第一族，排序后与原日志对照。原作者按排名比较，本文未读取振型场进行 MAC 配对，不据频率次序判断跨转速的模态交换。

## 为什么不能只看频差正负

设第 $j$ 个节径的两根是 $f_{j1}, f_{j2}$，相对残差 $r_j$ 取这两根的最大值。整环有比选取的扇区更高的旋转对称性时，一个重根可能被折叠到同一节径。即使所有向量残差都小，舍入也能让第二根略高。只判断原始差为正，可能在重根中间截断。

每个节径先按自己的残差和频率数据类型的机器精度 $\epsilon$ 留出半宽，再求所有节径的包络。

$$
b_j=\max(32\epsilon,r_j),\qquad
g=\min_j f_{j2}(1-b_j)-\max_j f_{j1}(1+b_j).
$$

只有 $g>0$ 才比较排名。所有频率须为有限正实数，残差须为非负有限实数。半宽给相邻两根合计约 $64\epsilon f$ 的最低间距。它是用来拒绝可疑分裂的经验筛选量。普通欧氏残差没有给出质量矩阵诱导范数的特征值误差界。筛选未过时应检查整环重数、精度和振型子空间。

| 可复算的情况 | 只看正间距 | 给两侧留出半宽 |
|---|---|---|
| 第十节径 22,400 Hz 和朝正无穷方向的下一个浮点数，残差为零 | 通过 | 拒收 |
| 同一起点，第二根增加 2 Hz | 通过 | 通过 |
| 第一族最高 20 Hz，另一节径的第二根为 20.0000002 Hz，残差为 2×10⁻⁸ | 通过 | 拒收 |
| 同一频谱，后者残差降至 10⁻¹⁰，其余为零 | 通过 | 通过 |

在第三、四行还保留一根 20.0000001 Hz 的第二族频率。原始最小间距并不来自残差较大的节径，所以要检查每条波。新筛选对每条波只做标量运算，不重复分解或求特征向量。运行以下命令可核对单精度、双精度、三种频率尺度、跨节径边界和非法数据。

```shell
python -m unittest tests.test_blisk20
```

## 同一工况的对照

以下为本机对原网格独立装配的结果摘要。10,000 rpm 时只启用离心刚化，增幅约 5.264% 至 6.524%。未加入旋转软化、陀螺矩阵或大变形。这里的误差衡量同一有限元离散在两套程序间的一致性，无法证明网格收敛或实物精度。

| 指标 | 静止 $K$ | 10,000 rpm，$K+K_g$ |
|---|---:|---:|
| 最低频率，节径 1 | 963.81285 Hz | 1014.55116 Hz |
| 节径 0 的第一根 | 988.03078 Hz | 1046.21970 Hz |
| 第一族最高频率 | 1028.49882 Hz | 1095.59917 Hz |
| 第二族最低频率 | 1249.66665 Hz | 1285.27634 Hz |
| 对原日志 20 个排名的最大绝对差 | $2.74\times10^{-8}$ Hz 以内 | $2.49\times10^{-8}$ Hz 以内 |
| 22 个特征对最大相对残差 | $9.64\times10^{-9}$ 以内 | $3.30\times10^{-8}$ 以内 |
| 含扇区装配的单次墙钟时间 | 156.3 s | 192.0 s |
| 进程工作集峰值 | 2288 MiB | 2499 MiB |

特征对残差定义为 $\|Kv-\lambda Mv\|_2/\|Kv\|_2$，这里的 $K,M$ 指本工况投影后的矩阵。接受条件为残差低于 $10^{-7}$ 且频率最大差小于 $10^{-3}$ Hz。实测在 Intel Core Ultra 9 290HX Plus，Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1、scikit-fem 12.0.2，单线程 oneMKL PARDISO 下各运行一次，计时包含装配和特征求解，排除文件读取及切分。原程序求解整轮，软件、硬件、线程、预处理及输出范围不同，不用其日志推算加速倍数。

旋转静力解的扇区体力合力约 $(51891.02,-111.68,0)$ N，最大位移 201.66 µm。核对 $T^T r$ 相对右端的残差得到 $5.68\times10^{-12}$。另从积分点应力重建内力，与 $Ku$ 的相对差为 $6.14\times10^{-13}$。体力加约束力的合力相对外载合力为 $8.23\times10^{-14}$，合矩除以 $\|Ku\|_2\max_i\|x_i\|_2$ 为 $4.70\times10^{-13}$。

**保留的失败路径。** 在 SciPy SuperLU 路径，静止节径 0、10、1 依次通过后，后续计算触发了按私有提交量设置的内存保护。当时工作集约 2.24 GiB，私有提交量约 8.47 GiB。该次没有跑完，不能据此推断其全程时间。完整两工况的实测采用 PARDISO，峰值仅供规划，不保证其他版本的资源上限。

## 本地复核

在仓库根目录运行。将 `CASE` 替换为本地输入目录。只检查文本需 NumPy 和 SciPy。`--mesh` 另需 h5py 和校验通过的二进制 MED，Git LFS 文本指针会明确报错。完整复算时，按[稀疏求解接口](../../nhp/fem/_pardiso.py)要求将 `MKL_RT` 配置为本机兼容的 oneMKL LP64 运行库绝对路径，启动前将 OpenMP、MKL、OpenBLAS 线程数设为 1。

~~~bash
python -m pip install -e ".[fem]" h5py
python -m unittest discover -s tests -p "test_blisk20.py" -v
python -m research.mistuning.blisk20 CASE
python -m research.mistuning.blisk20 CASE --mesh
python -m research.mistuning.blisk20 CASE --stationary --rotating --solver pardiso
~~~

预载和初应力可独立调用。`x` 以 m 为单位，`u` 的形状为 $(N,3)$。`t0+t1` 为已含固支与周期约束的实映射。矩阵和位移在同一套节点编号下计算。

~~~python
from research.mistuning.prestress import geometric, preload

state = preload(x, K, M, t0 + t1, rpm=10000, solver="pardiso")
kg, internal = geometric(
    x, cells, state.displacement, young=110e9, poisson=0.31, return_force=True
)
~~~

`geometric` 支持 C3D8 和采用[此编号与积分规则](../sector_mesh/h20.py)的 SOLID186。合成测试覆盖均匀单轴拉伸、剪切、刚体转动、H8、H20 及折叠为 15 个不同节点的楔体。测试还检查转速加倍时静位移变为四倍，检查整环直接特征值与扇区特征值，并保留孔壁不周期、错误转速、丢失单元、频率表不一致和模态族重叠的反例。真实 20 叶模型采用 H8。将算法移至不同材料、积分点、接触边界或退化单元时，仍需针对该模型验证预应力和内力。
