# Rotor 67 薄边两侧的复压力如何影响叶尖峰值？

**插值主要改变振幅，激振方向还会改变控制叶片。** 在同一套静止、失谐、330 维模型中，固定 $3\times3$ 求积，仅把全点云 IDW4 换成考虑两侧的插值，代码中 EO $+2$ 的峰值从 456.79 降到 396.42 μm。若改用反向行波，控制叶片由第 15 片变为第 19 片。以下逐项区分插值、求积和相位，均为规定载荷下的数值试验。

## 复算

[原网格及文件来源](../full_annulus/td45.md) · [静止结构与降阶](../../docs/blade_mistuning.md) · [压力对照](pressure.py) · [测试](../../tests/test_pressure_map.py)

按来源条款将未改动的 TD-45 ZIP 放在 `research/full_annulus/results/td45/td-45.zip`。不分发原始网格、CFX 数据或厂商命令流。脚本读取数值文件，不运行 MAPDL。第一条只核对几何、压力和积分。第二条在配好 oneMKL 并将 BLAS、OpenMP、MKL 线程数各限为 1 后，额外运行静止扫频。

```bash
python -m research.mistuning.pressure
python -m research.mistuning.pressure --solver pardiso
python -m unittest discover -s tests -p test_pressure_map.py -v
```

```python
from research.mistuning import rotor67, pressure

x, cells, _, _, panels, samples, tip, delta = rotor67.inputs()
f = pressure.mapped_force(x, cells, panels, samples, method="shared", order=9)
force, moment = pressure.resultants(x, f)
```

## 1　先核对复数和方向

[TD-45 第 45.6 节](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecmistuningbcload.html) 使用 `CFX_ExportResults_FT_10P_EO2.csv`。23,585 个点含三维位置、实压力和虚压力。转速约 1680 rad/s，轴频约 267.38 Hz，二倍频 534.760010 Hz。下面的静止扫频固定使用这一复压力空间分布。没有逐频更新气动载荷。

按 $e^{i\omega t}$ 约定取 $p=p_R+ip_I$，实时间信号为 $p_R\cos\omega t-p_I\sin\omega t$。全环文件 `full_360_FE_model.dat` 的 NBF1 至 NBF22 各有 6,992 个表面节点。将扇区绕 $+Z$ 依次转 $\theta_j=2\pi j/22$ 后，最大配对误差 $1.17\times10^{-10}$ m，$j$ 从 0 开始。

`full_pre_tun_resp_analysis.dat` 的全环**调谐**示例对已映射实虚部采用以下旋转。[SFE 命令](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_SFE.html) 的压力键 1、2 对应实部和虚部。

$$
\begin{bmatrix}p_{R,j}\\p_{I,j}\end{bmatrix}
=\begin{bmatrix}\cos 2\theta_j&-\sin 2\theta_j\\\sin 2\theta_j&\cos 2\theta_j\end{bmatrix}
\begin{bmatrix}p_R\\p_I\end{bmatrix}.
$$

这对应 $p_j=e^{+2i\theta_j}p$。NHP 使用 $p_j=e^{-ie\theta_j}p$，故若保持同一复数定义，显式全环相位对应 **NHP 的 $e=-2$**。厂商扇区命令写作 `CYCFREQ,EO,2`。随包没有导出后的复载荷，尚未逐节点确认 [CFXTBR 读入](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_FTYPE.html) 与扇区内部相位变换。历史 $+2$ 与反向 $-2$ 分列保留。压力取共轭只翻转输入的虚部，若阻尼符号保持不变，这与改变整套时间约定有区别。

## 2　薄边为什么会混合两侧压力

在两张相距 0.01 m 的平行方形面上取八个对应采样点，边长 2 m，上下面的常值压力分别为 $1+2i$ 和 $3-i$ Pa。按向内压力，精确合力为 $F_z=8-12i$ N。全局四近邻可能同时拿到上下两个点，$9\times9$ 求积得 $0.7804-1.1706i$ N。分侧插值恢复精确值。这个合成反例也检查了对原点的复力矩。

真实模型用以下步骤推断两侧，完全不使用压力数值判定侧别。

1. 以面四角定位所属 H20 实体，检查 2,280 个 Q8 中心法向均朝实体外侧。按共用边中点建立邻接图。相邻面法向夹角达到 60° 时切断连边，得到两组各 1,140 面。改成 45° 或 75°，本例分组未变。
2. 对每个 CFX 点分别搜索两组最近的四个面中心。在每个候选曲面上用五次 Gauss–Newton 更新求近似最短距离。自然坐标限定在 $[-1,1]^2$，触边时使用切向度量修正另一个坐标。改取八个候选后，本例按最小距离归类的结果未变。
3. 记两侧距离为 $d_A,d_B$。当 $g=|d_A-d_B|$ 不超过阈值时，两侧插值都可以使用该点。其余点仅供距离较小的一侧使用。$g$ 衡量归类的明确程度，不能代替真实叶片厚度。CFX 文件没有侧别和表面连接表。由几何推断的 A、B 不能直接认定为压力面、吸力面。

对同一组点固定随机种子 67，分五折，每次只用其余四折预测留出复压力。表中为 $\|\hat p-p\|_2/\|p\|_2$，各点等权。归属模糊的留出点可从所有训练点插值。

| 插值 | 全部 23,585 点 | $g<1$ mm 的 8,741 点 | $g\le 50$ μm 的 1,093 点 |
|---|---:|---:|---:|
| 最近邻 | 27.90% | 29.79% | 11.56% |
| 全局 IDW4，权重 $1/r^2$ | 25.67% | 30.14% | 9.78% |
| 分侧 IDW4，10 nm 内共享，`skin` | 13.32% | 16.76% | 11.89% |
| 分侧 IDW4，50 μm 内共享，`shared` | 13.15% | 16.44% | 9.78% |

最模糊的点反而不宜强行归类。最后一列中，`shared` 的留出点按定义全部回到普通 IDW4，误差相同是算法预期。50 μm 为本例的试验设置。相邻采样点相关，随机留出误差不能当成独立实测载荷误差，或证明这一阈值在其他叶片上最优。

## 3　正压力、合力和力矩

[默认 SURF154 面 1](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_elem/Hlp_E_SURF154.html) 的正压力沿局部负法向。映射复用 `rotor67.pressure`，检查节点力与积分点的合力及对全局原点的力矩一致。

$$
f_a=-\int N_a\,p\,(x_{,u}\times x_{,v})\,du\,dv,\qquad
F=\sum_a f_a,\quad M=\sum_a x_a\times f_a.
$$

按 $9\times9$ 求积和 50 μm 共享准则，全局 IDW4 在 8.83% 的受压面积上至少取到一个判为对侧的点。下表列出同一扇区的轴向合力和绕 X 轴的力矩，命令行输出全部分量。

| 插值 | $F_z$，N | $M_x$，N·m |
|---|---:|---:|
| 最近邻 | 1.6570 − 1.2192i | 0.3118 − 0.3227i |
| 全局 IDW4 | 3.3859 − 0.6942i | 0.7033 − 0.2061i |
| `skin` | 1.4125 − 1.2767i | 0.2515 − 0.3370i |
| `shared` | 1.4073 − 1.2717i | 0.2502 − 0.3359i |

合力和力矩守恒只检验积分点到结构节点的传递。输入脚本的 [MAP 命令](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_MAP.html) 选用面内插值和源区域外置零，默认考察 20 个邻近点。本研究的 IDW4 允许外推，缺少源网格时不能复现其覆盖边界。

## 4　同一失谐系统，只改变载荷

采用既有全局 IDW4、$3\times3$ 求积建立的固定 330 维空间。只改各空间阶次第一 Ritz 方向及其余方向的投影 $\Psi_e^H f$，保持 22 片叶的给定刚度偏差、静止绑定结构和损耗因子 0.01。扫 338–410 Hz，间隔 0.02 Hz。表中激励是扇区质量归一化后投影第一分量的模，未乘整环归一化因子 $\sqrt{22}$。叶尖为 BLADETIP 的全局 Z 位移。

| 插值，$9\times9$ | $+2$ 激励 | $+2$ 峰值 μm | $-2$ 激励 | $-2$ 峰值 μm |
|---|---:|---:|---:|---:|
| 最近邻 | 6.2095 | 368.21 | 6.6491 | 431.10 |
| 全局 IDW4 | 7.7037 | 457.53 | 8.1012 | 525.49 |
| `skin` | 6.6363 | 393.48 | 7.0356 | 456.30 |
| `shared` | 6.6188 | 392.44 | 7.0163 | 455.05 |

| 每面求积 | 全局 IDW4，$+2$ | `shared`，$+2$ | 全局 IDW4，$-2$ | `shared`，$-2$ |
|---|---:|---:|---:|---:|
| 3×3 | 456.79 | 396.42 | 524.80 | 459.33 |
| 5×5 | 461.84 | 396.02 | 530.18 | 458.86 |
| 9×9 | 457.53 | 392.44 | 525.49 | 455.05 |
| 13×13 | 458.80 | 392.30 | 526.86 | 454.90 |

以上峰值单位均为 μm。四种插值和四档求积中，$+2$ 均在 367.88 Hz 对应第 15 片，$-2$ 均在 367.42 Hz 对应第 19 片。将全局 IDW4 的 $3\times3$ 压力改成共轭时，两方向幅值分别为 479.62 和 498.78 μm。共享方案从 $9\times9$ 加到 $13\times13$ 的峰值变化约 0.04%，但邻域切换会造成不光滑，不能据此保证单调收敛。

本脚本未对每种新载荷重做整环全阶校正。原文档的全阶误差只适用于其标注工况。[厂商第 45.8 节](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecmistuningresults.html) 表 45.2、45.3 分别给出静止与预应力模态频率，图 45.19 和图 45.27 分别给出预应力调谐和含气动阻尼的失谐叶尖响应。本节的静止峰值无法直接验证这两张运行工况图。
