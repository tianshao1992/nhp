# Rotor 67 的失谐响应为何在共振区偏低、两端偏高

**先核对压力落在哪里，再核对究竟把哪一项刚度乘上了失谐量。** 在 TD‑45 的同一热态工作点，按面映射能将调谐频响的相对误差从 9.42% 降到 1.01%，但失谐逐叶误差反而升到 13.37%。将旋转软化计入每片叶的刚度变化方向后，频带两端偏高、中心偏低的现象大幅消退。

[热态结构与积分规则](../research/mistuning/rotor_steady.md) · [逐图量纲和分辨率](../research/mistuning/rotor_reference.md) · [压力映射](../research/mistuning/rotor_mapping.py) · [物理坐标入口](../research/mistuning/rotor_transfer.py) · [对照程序](../research/mistuning/rotor_controls.py) · [离线测试](../tests/test_rotor_mapping.py)

## 1　同一基底，逐项替换

采用 [ANSYS TD‑45 数值算例](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecmistuningresults.html)的 22 叶模型、原叶序及刚度偏差。转速 $1680$ rad/s，温升 28 K，结构损耗因子 $0.01$，EO2 外激励，输出每个叶尖节点 74 的全局 $Z$ 向幅值。调谐组无气动反馈，失谐组有反馈。两组使用各自的原始 50 个频点。保持同一个 396 维 Ritz 基，比较 50 点最大逐叶幅值组成的包络，以及 522.76 Hz 的 22 根柱高。

| 逐项替换 | 50 点包络相对差 | 单频 22 叶相对差 | 网格峰值 μm | 峰频 Hz |
|---|---:|---:|---:|---:|
| 调谐，原压力 | 9.42% | 9.13% | 103.81 | 522.76 |
| 调谐，按面映射 EO2 | 1.01% | 0.63% | 95.73 | 522.76 |
| 失谐，原压力与原刚度方向 | 17.48% | 7.80% | 85.06 | 516.76 |
| 仅替换诱导压力 | 16.66% | 7.85% | 84.21 | 516.76 |
| 仅替换 EO2 | 11.39% | 12.81% | 78.46 | 516.76 |
| 两组压力均按面映射 | 11.08% | 13.37% | 77.67 | 516.76 |
| 再计入叶片旋转软化 | 0.80% | 0.45% | 80.17 | 517.76 |
| 再用热态叶片恢复反馈坐标，默认 | 1.30% | 0.36% | 80.86 | 517.76 |
| 在上一行基础上改用两阶 CMM | 1.27% | 0.38% | 80.85 | 517.76 |

相对差为 $\|x-x_{\mathrm{fig}}\|_2/\|x_{\mathrm{fig}}\|_2$。先固定模型，再用官方图 45.19、20、27、28 读数核对，不按图拟合压力、阻尼、转速或刚度。原图失谐峰约 80.0 μm，位于第 10 叶，表内各失谐组均给出第 10 叶。默认模型同时给出单频第 2、5 叶约 56.79、56.70 μm，原柱图约 56.67、56.49 μm。两根柱只差约一像素，无法据此确认可靠排序。频率轴移动两像素即可让读图包络变化约 3.3%。这里的百分数只表示对给定读图方法的差异。

## 2　使用一个面压力和一致节点力

原方法在高斯点插值。EO2 用[双侧四近邻及薄边共享](../research/mistuning/pressure.md)，诱导压力用单一云的四近邻。[载荷传递指南 §4.2](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cou/couunidirprmap.html)明确将压力映射到 SURF154 质心。[元素质心说明](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_GET.html)采用原始坐标与形函数。因而取 Q8 的 $x_c=\sum_a N_a(0,0)x_a$，每面只插值一次。对外法向排列的面 $e$，正压产生内向力

$$
p_e=\sum_{k=1}^3 l_k p_k,\qquad
f_{ea}=-p_e\int_{[-1,1]^2}N_a(\xi,\eta)
 (x_{,\xi}\times x_{,\eta})\,d\xi d\eta .
$$

$l_k$ 是把质心正交投到候选三角形平面后的重心坐标。按输入的 [MAP](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_MAP.html) 设置，在 20 个近邻里搜索，找不到包含三角形即置零。[MOPER](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_MOPER.html)说明三角形内线性插值，未给出多个三角形同时包含时如何择优。这里按三个顶点从远至近的邻居序号做字典排序，取首个可用三角形。正交投影和排序属于本项目的几何假设。极薄边缘仍可能跨面。原始三角连通和厂商生成的面载荷表均未取得。

2,280 个面使用 $3\times3$ 求积。23,585 个 EO2 源点与诱导源点有亚微米级坐标差异，各建一张稀疏插值表。外力和诱导压力分别有 78 和 75 个面未覆盖。16 组诱导压力共用后者，按[单叶虚功](../research/mistuning/aero.md)投影并补齐 6 个未计算节径。图 45.21 的 22 个复刚度相对二范数差由 4.22% 降到 0.75%。常压力下合力、力矩和虚功的测试只验证一致节点力，不能保证点云插值跨网格保守。

### 怎样减少候选三角形的计算

一次穷举需每面检查 $\binom{20}{3}=1140$ 个三角形。保持原排序，先查最远顶点不超过第 5 位的前 10 个候选。只对未命中的面继续检查到第 10 和第 20 位。每轮只增加新候选，先前接受的三角形不可能被后续候选替换。

| 两张插值表的建表时间 | 最短 s | 中位 s | 最长 s |
|---|---:|---:|---:|
| 20 邻居全枚举 | 3.93 | 4.03 | 4.45 |
| 分段检查 5、10、20 | 0.271 | 0.331 | 0.336 |

Intel Core Ultra 9 290HX Plus，单线程，预热一轮后交替顺序测五次，两张稀疏表每次逐项相同。约 12.2 倍仅指建表，未包含文件读取、面求积、静力、模态、扫频或联网读图。每批最多同时处理 64 个面，稀疏表每行最多 3 项。

## 3　失谐应乘在哪一个刚度上

[理论手册 §14.13.6，式 14–282](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_thry/thy_tool14.html)说明预应力问题的名义叶片刚度包含预应力效应。只有在没有预应力时，比例刚度变化才等价于仅调整杨氏模量。对当前固定转速、固定调谐平衡点，按节点取 $P=\mathrm{diag}(1,1,0)$。设 $K_{b,\mathrm{int}}$ 为热态叶片内力切线，$M_b$ 仅含叶片的一致质量。对第 $j$ 片叶的相对偏差 $\delta_j$ 取

$$
K_b=K_{b,\mathrm{int}}-\Omega^2 M_bP,\qquad
\Delta K_j=\delta_j K_b.
$$

[旋转软化理论](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_thry/thy_geo4.html)给出了离心载荷切线的来源。整盘调谐刚度始终包含软化，表中开关只改变 $\Delta K_j$。按上述方式把叶片离心载荷切线也纳入比例变化，是对旋转工作点名义刚度的一种解释。文档没有逐项公布厂商失谐算子的内部矩阵，因而不能确认其执行细节。质量矩阵、盘体、转速与平衡位移保持不变。这也不能用来替代已知局部材料散差时重新计算的非周期平衡与切线。

第 2 节径第一支的叶片投影刚度在计入软化后为原值的 83.34%。对这个振型，原方法会同时放大正负失谐的效应，令低频尾端和高频尾端偏强，中心区部分叶片偏弱。仅改变压力无法修正这一现象。可以在对照程序中检查 $\mathrm{Re}(E^{\mathrm{spin}}_{kk})/\mathrm{Re}(E^{\mathrm{old}}_{kk})$，其中 $E$ 对应降阶基的叶片刚度矩阵，零基行号为 $k=2\times18$。

下面的频响约定也会影响最后约一个百分点的差别。取调谐系统质量归一化的特征值阵 $\Lambda_s$，各叶片刚度扰动投影之和为 $\Delta K_r$，气动反馈矩阵为 $A$。默认结构损耗乘整个失谐刚度

$$
[(1+i\eta)(\Lambda_s+\Delta K_r)+A-\omega^2 I]q=f,\qquad \eta=0.01 .
$$

若仅对名义刚度施加损耗，可在同一个降阶系统中以 $A-i\eta\Delta K_r$ 代替 $A$。保持热态参与行与其他参数不变，这一附加对照得到包络 1.21%、逐叶 0.57%，主峰仍在 517.76 Hz、第 10 叶。不据这些读图差异反推阻尼或判定厂商内部实现。

## 4　气动参与和两阶 CMM 对照

分开两种单叶计算。CFX 诱导压力的虚功投影沿用输入指定的独立悬臂叶片计算。默认反馈坐标来自整盘热态平衡下的叶片，固定界面，含旋转软化。两种坐标得到的包络误差和单频误差改善方向不同。选择热态坐标是为了与系统的线化工作点一致。

按 [CYCFREQ 的 BLADE 设置](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_CYCFREQ.html)另做两阶分量模态失谐对照。固定根部后的前两阶为 547.57、1277.95 Hz。把内部与根部坐标分别记为 $i,b$，悬臂振型 $\Phi$ 质量归一化，根部补零，特征值为 $\Lambda$，扇区行波基为 $\Psi$。叶片投影刚度用

$$
Q=\Lambda^{-1}\Phi^T K_b\Psi,\quad
S=K_{bb}-K_{bi}K_{ii}^{-1}K_{ib},\quad
E_{\mathrm{CMM}}=Q^H\Lambda Q+\Psi_b^H S\Psi_b.
$$

子块均取自同一 $K_b$。第一项保留悬臂模态，第二项保留随盘面运动的根部静态变形能。求 $Q$ 时必须保留根部反力行，否则根部静态运动会混入模态坐标。气动反馈只用第一行。直接投影 $\Psi^H K_b\Psi$ 无需形成含 567 个根部自由度的 Schur 补，且与整盘物理坐标的方程直接相容，故作为入口默认选择。

## 5　复算

按[输入说明](../research/full_annulus/td45.md)将有使用权限的官方原包放在本地。以下命令在仓库根目录运行。安装 FEM 可选依赖，联网读图另需 Pillow。示例实测用单线程 oneMKL PARDISO，若无此后端可改为 `--solver scipy`。省略 `--reference` 可离线复算，保留幅值与求解器互验。仓库不分发厂商输入、图像和逐点结果。

```bash
python -m unittest discover -s tests -p test_rotor_mapping.py
python -m research.mistuning.rotor_controls --timing
python -m research.mistuning.rotor_controls --solver pardiso --reference
python -m research.mistuning.rotating --solver pardiso --mapped --reference --verify
```

重新构造降阶基时可以直接接入物理坐标入口。三个开关都关闭即可回到本页的原方法。早期[总拉格朗日模型](rotor_aerodynamics.md)还在叶根约束和积分规则上有差异。

```python
from nhp.fem.mistuning import sweep
from research.mistuning import rotor_transfer, rotor_reference
from research.mistuning.reduction import reduce

solver = "pardiso"
part, delta, feedback = rotor_transfer.operating_point(
    solver=solver, mapped=True, spin=True, hot=True
)
basis, free = reduce(part, len(delta), solver=solver, steps=4)
A = feedback.project(part, free)
hz = rotor_reference.frequency(True)
tip = sweep(*basis.system(delta, -2), hz, 0.01, feedback=A)
```

重新建基后，失谐包络和逐叶相对差仍为 1.30% 与 0.36%。50 点、22 叶复响应与同一降阶方程逐频直接求解的相对差为 $4.92\times10^{-12}$。这项核验只隔离极点展开的代数误差。比较对象为厂商数值图，尚无实验叶片响应、气动反馈原始表或逐点工程测量验证。假设反馈不随频率变化，忽略陀螺项、叶根滑移和接触分离，不能据此判定真实叶轮的稳定性。
