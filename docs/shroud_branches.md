# 同一频率下的三条叶冠响应怎样连起来？

[叶冠接触](shroud_patches.md) · [单切向折点](disk_refinement.md) · [2018 年论文对照](../papers/2018_instability_boundary/README.md) · [相位延拓代码](../papers/2018_instability_boundary/distributed_folds.py) · [回归测试](../tests/test_shroud_branches.py)

**从同一个全粘初值出发，定频迭代得到一个低幅解。沿平均法向位移的相位继续走，同一条曲线还能两次回到这个频率。** 在公开 NDCSI4-2018 八叶盘原网格上，预载 0.31 N，频率 3232.446862 Hz，三个周期解的平均法向基幅分别为 1.450、4.926 和 24.810 µm。每个解都通过逐谐波全阶回代。低残差能验证一个解，无法单独判断漏掉了多少解。

这个算例把 Petrov 的[摩擦分离](../papers/2003_friction_interface/README.md)、[共振驻点](../papers/2006_direct_resonance/README.md)和[边界分析](../papers/2018_instability_boundary/README.md)放在同一片叶冠上检验。分布式双切向接触、相位参数化及下列数值属于 NHP 的替代算例。**这里验证了同一解支上的共存解和折点。** 未穷尽孤立支、次谐波和破坏调谐对称性的解，也未计算 Floquet 乘子。不能据此给三条响应标记稳定性。

## 一条曲线上有三类特殊点

盘静止，内孔固支，八个扇区调谐，相邻扇区的 EO4 激励反相。每叶基波载荷 $[0.4,0,1]^\mathsf T$ N 在两侧均分。叶冠整面法向和切向刚度分别为 0.22 和 0.10 N/µm。各节点对按面积份额 $w_j$ 分摊刚度和预载，径向、轴向切力共享半径 $\mu N_j$ 的摩擦圆，$\mu=0.30$。闭合区间内法向力解析投影，切向力在每个闭合弧用 128 个间隔作返回映射，分离清零。结构、阻尼和单位见[叶冠模型](disk_contact.md)。

把第 $j$ 对节点的法向基波实系数记作 $(a_j,b_j)$。先按面积求和，再取复幅的模。

$$
z=\sum_j w_j(a_j,b_j)^\mathsf T,\qquad
q_n(\theta)=z_1\cos\theta+z_2\sin\theta=A\cos(\theta-\varphi).
$$

这里 $\varphi$ 是正的滞后角，复幅表示为 $z_1-\mathrm i z_2$。取 $e=(\cos\varphi,\sin\varphi)^\mathsf T$、$n=(-\sin\varphi,\cos\varphi)^\mathsf T$。在该频带内相位可以作局部坐标。给定 $\varphi$，同时求全部节点的实谐波系数 $q$ 和频率 $f$（Hz）。

$$
R=q+G(f)F(q,P)-g(f)=0,\qquad C=n^\mathsf T z=0,\qquad A=e^\mathsf T z>0 .
$$

正幅值条件排除了反相的另一半平面。$G$ 和 $g$ 是按奇偶谐波分别凝聚的界面柔度和开口响应。对上式关于 $\varphi$ 求导，得

$$
B=\begin{bmatrix}R_q&R_f\\ C_q&0\end{bmatrix},\qquad
B\begin{bmatrix}q_\varphi\\f_\varphi\end{bmatrix}
=\begin{bmatrix}0\\A\end{bmatrix},\qquad A_\varphi=e^\mathsf T z_\varphi .
$$

| 目标 | 标量方程 | 独立核对 |
|---|---|---|
| 同频解 | $f-f_\mathrm{ref}=0$ | 用不同初值定频迭代，再反算有限元场 |
| 频率折点 | $f_\varphi=0$ | 两侧频率同向偏移，$R_q q_\varphi$ 接近零 |
| 法向幅值峰 | $A_\varphi=0$ 且 $f_\varphi\ne0$ | 两侧幅值都更小，$A_\varphi$ 由正变负 |

折点处 $R_q$ 奇异。若先求 $R_q^{-1}$ 再作消元，不能通过这个点。直接用 GMRES 求完整的 $B$，只调用切线乘向量。若相位自身折返、均值趋于零，或者接触状态在目标点不可微，也不能保证这个坐标可用。此时应重新选截面或检查非光滑事件。

```python
# model 是用全阶柔度和频率增量构造的 papers.shroud.Anchor
from importlib import import_module

branch = import_module("papers.2018_instability_boundary.distributed_folds")
first = model.balance(model.ref).solve()
path = branch.scan(model, first.displacement)
other = branch.events(model, path[1:], lambda p: p.hz - model.ref)
folds = branch.events(model, path, lambda p: p.tangent[-1])
peaks = branch.events(model, path, lambda p: p.rate)
```

每次试步取当前滞后角的 8%，上限 4°。校正时同时要求 $R$ 和 $C$ 的最大绝对值小于 $10^{-10}$ µm。识别符号变化后用 Brent 法在相位上定位，试探点均重新校正。三倍加密网格 H7 的一次试步在约 5.22° 遇到滑移切线歧义，折半后到达 5.0267°，再继续到 148° 以外。代码只在扫相位时捕获 `TangentError`，最多折半六次。最终极值和敏感性不允许用含糊切线通过验收。临界点的位置及退步次数可能随舍入误差改变。

## 对照与误差

每档 $f_\mathrm{ref}$ 取[单切向平均接头](disk_refinement.md) H7 的两个折点频率中值。它只给出比较频率。相位扫描只用双切向模型自己的全粘初值。另一路将单切向三个解分别映射到所有节点，令径向初值为零，以同一个 Anderson 求解器定频校正。两路都求同一个双切向分布模型。有限元网格不同，比较频率也随之改变。

| 每边等分 | 节点对 | 检验频率 Hz | 定频全粘初值 µm | 相位延拓得到的三根 µm | 分布式折点 Hz，由低到高 |
|---:|---:|---:|---:|---|---|
| 1 | 16 | 3232.447 | 1.450 | 1.450、4.926、24.810 | 3219.583、3247.840 |
| 2 | 49 | 3091.799 | 1.451 | 1.451、4.971、26.092 | 3077.964、3107.885 |
| 3 | 100 | 3053.962 | 1.452 | 1.452、4.989、26.482 | 3039.906、3070.217 |

低幅根上局部分离已经出现。原网格三根的周期摩擦耗能分别为 0.14684、0.01085、0.34385 µJ。中幅根反而耗能最低，说明法向相对位移幅值不能单独描述切向滑移损失。

比较两种初始化时，必须先统一谐波阶次。高阶相位延拓解直接截去高次项后，低阶平衡一般不再成立。表中 `truncated_delta_um` 记录直接截断的差异，`phase_delta_um` 则在原频率重新做低阶牛顿校正后比较。后者对所有阶次使用同一个 $10^{-6}$ µm 门槛。

| 对照，只改变所列因素 | 直接做法 | 加入相应技巧 | 额外代价 |
|---|---|---|---|
| 原网格同频解 | 全粘初值收敛至低根 | 相位扫描沿单支再找出两根 | 64 个相位点，另需交点校正 |
| 原网格法向峰 | 扫相位样点最大值 30.33555 µm | 解驻点得 30.34332 µm | 反复校正相位和切线 |
| 固定 90° | 3223.38804 Hz，30.34320 µm | 驻点在 89.83774°、3223.36259 Hz | 本例振幅差很小，频率仍偏约 0.0255 Hz |
| 只以中频柔度为锚点 | 上、下折点预测解代回全阶界面方程，最大实系数残差约 $8.04\times10^{-9}$、$2.34\times10^{-8}$ µm | 各在预测频率重算全阶柔度，再校正驻值，独立净载荷回代跳量误差均小于 $2\times10^{-9}$ µm | 每个极值每阶再分解一次，直流复用 |

曲线中间点采用 48 模态的频率增量 $G(f_0)+G_{48}(f)-G_{48}(f_0)$。全阶检查只覆盖标记点。每个极值用预测频率的新锚点，低阶谐波共用高阶柔度的前缀。对收敛解另用实际载荷减接触反力，逐阶解稀疏场，重算反力和能量。要求位移跳量误差小于 $2\times10^{-9}$ µm、非线性场残差上界小于 $10^{-6}$ N、每周期能量差小于 $10^{-6}$ µJ。这些指标检查离散方程，不能替代离散加密。

原网格固定检验频率，H3、H5、H7 的最大幅值根分别为 24.81496、24.80954、24.80958 µm。二倍加密网格 H7 中幅根将每弧间隔从 64 增至 128、256，法向幅值都约 4.97120 µm，摩擦耗能却从 0.011980 增至 0.012059、0.012106 µJ。判断角度采样是否充分，至少还要看耗能。

## 预压改变时，峰和折点往哪边走？

固定相位解 $B(q_P,f_P)^\mathsf T=(-R_P,0)^\mathsf T$。若跟踪量为 $Y=f$ 或 $A$，沿实际极值的变化满足

$$
\frac{dY_*}{dP}=\left.\frac{\partial Y}{\partial P}\right|_\varphi+
Y_\varphi\frac{d\varphi_*}{dP}
=\left.\frac{\partial Y}{\partial P}\right|_\varphi .
$$

最后一步只在所求量的驻点成立。折点取 $f_P$，峰幅取 $e^\mathsf T z_P$。用全阶有限元净载荷场求 $R_f$，用节点切线对法向直流项求 $R_P$，并扣除预压力本身的导数。再将预压分别改动 $\pm10^{-5}$ N，在同一局部插值模型中重新定位两侧极值做中心差分。后者共用了频率增量近似，属于求导核对。

| 等分数 | 低频折点 Hz/N | 高频折点 Hz/N | 法向峰频 Hz | 峰幅 µm | 峰幅导数 µm/N |
|---:|---:|---:|---:|---:|---:|
| 1 | 58.066 | 429.181 | 3223.363 | 30.3433 | −0.38656 |
| 2 | 55.061 | 448.439 | 3081.564 | 33.5593 | −0.42243 |
| 3 | 54.279 | 453.807 | 3043.460 | 34.5071 | −0.43285 |

在这三档网格和当前预压附近，增加预压会让两个折点都向高频移动，高频端移动更快，峰幅略降。这里只计算局部导数，不能外推到大范围预压或其他分离模式。

这三档 H7 的折点导数与差分相差不到 $2\times10^{-6}$ Hz/N，峰幅导数相差不到 $7\times10^{-6}$ µm/N。用全阶场频率导数复核，峰处 $|A_\varphi|$ 最大约 $1.4\times10^{-6}$ µm/rad。峰的位置由局部频率增量模型确定，位移回代通过后，斜率仍存在近似误差。表格按可核验精度取舍小数。

## 复算

仓库根目录执行。初次下载按[网格说明](disk_refinement.md)核对来源，后续共用本机缓存。先用原网格和 SciPy，若已配置 MKL PARDISO，再逐档扩大规模。

```bash
python -m pip install -e ".[fem,demo]"
python -m papers.fem --download --paper 2010_reduced_frf
python -m papers.2018_instability_boundary.distributed_folds --split 1 --harmonics 3 --samples 64
python -m unittest tests.test_shroud_branches -v
python -m papers.2018_instability_boundary.distributed_folds --split 1 2 3 --solver pardiso
```

输出位于 `papers/2018_instability_boundary/results/fem/`。`phase_branch.png` 左图为相对各自检验频率的法向频响，右图为滞后角。圆点表示同频解，菱形为频率折点，星号为峰。`phase_path.csv` 记录最高阶的相位扫描和退步，`phase_roots.csv` 保存同频复核，`phase_turns.csv` 保存每阶极值及其灵敏度。`phase_delta_um` 在最高阶对比两种寻根方式，在较低阶还包含截断差异。每次运行覆盖同名文件，比较不同采样数时请分别留存。
