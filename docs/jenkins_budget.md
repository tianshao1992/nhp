# 把一周期的扰动能量分成五项，哪一项造成短时放大？

[速度扰动相位](jenkins_impulse.md) · [整环能量范数](jenkins_ring.md) · [逐项积分](../papers/2018_instability_boundary/jenkins_budget.py) · [解析与反例](../tests/test_jenkins_budget.py)

短时放大的主要来源是**滑移过程中法向压力扰动与摩擦加载速率的相关性**。在上一节的局部峰相位，仅这一项就使增量能量增加了相当于初值 7.67% 的量。阻尼、牵引力方向的转动和入滑投影使结果降至 3.14%。在零相位沿同一方向施加扰动，这项正贡献只有 0.74%，不足以抵消耗散。

采用公开 NDCSI4 八叶盘的 EO4 受迫周期解，原 H8 网格、每个接头 16 个点。固定在全柔度 H7 第一峰 2805.29305989 Hz，$P=3$ N、$\mu=0.30$、$k_n=0.22$ N/µm、$k_t=0.10$ N/µm，以 H7 解为初值做事件射击。下文主算例在 0/4 两个波数各保留 6 阶模态。相邻运动都受到同样的外力，考察两条运动之差的二次能量。这项诊断不能代替名义轨道的机械功平衡，也不表示干摩擦向叶片持续供能。

## 1　连续项来自哪里

令扰动 $z=(\delta x,\delta v,\delta c)$，$Q=z^\mathsf{H}Wz$ 为[前文增量能量](jenkins_ring.md)的两倍，$W$ 按相位速度的动能归一。初始条件为单位速度扰动，位移、切向力偏置扰动均为零，因而 $Q_0=1$。以下各项均可直接换算成相对初值的能量百分比。

记滑移点的切力为 $T_i=R_i u_i$，$R_i=\mu N_i>0$，$p_i$ 为垂直于 $u_i$ 的单位向量。令 $E_i=k_t B_{t,i}x$，$T_i=E_i+c_i$。相位导数用撇号表示。正向加载时有

$$
c_i'=-\lambda_i u_i,\qquad
\lambda_i=u_i^\mathsf{T} E_i'-R_i'>0,\qquad
\delta\phi_i=p_i^\mathsf{T}\delta T_i/R_i,
$$

$$
\delta\lambda_i=u_i^\mathsf{T}\delta E_i'-\delta R_i'
   +p_i^\mathsf{T}E_i'\,\delta\phi_i,\qquad
\delta c_i'=-u_i\delta\lambda_i-\lambda_i p_i\delta\phi_i .
$$

对 $Q$ 微分。弹性力功率与弹性储能变化抵消，切向弹簧仅余偏置变化的贡献。把权重写成 $b_i=a_i/k_t$，其中 $a_i$ 含面积份额、单位换算和波数归一。对滑移点用 $\delta T_i=u_i\delta R_i+p_iR_i\delta\phi_i$，得到

$$
\begin{aligned}
Q' &=-2\delta v^\mathsf{H}D\,\delta v+
  2\sum_{i\in \mathcal S} b_i\operatorname{Re}(\delta T_i^\mathsf{H}\delta c_i') \\
 &=-2\delta v^\mathsf{H}D\,\delta v
 -2\sum_{i\in\mathcal S} b_i\lambda_i R_i|\delta\phi_i|^2
 -2\sum_{i\in\mathcal S} b_i \operatorname{Re}(\overline{\delta R_i}\,\delta\lambda_i).
\end{aligned}
$$

$\mathcal S$ 是当时的滑移点集合。第一项为粘性阻尼，第二项为切力方向转动，两项都非正。第三项由压力反馈决定，可以为正，也可以为负。对复波数组取共轭后再取实部。

## 2　为什么还需要两项离散贡献

进入滑移时，沿摩擦圆法线的切力扰动由 $u_i^\mathsf{T}\delta T_i^-$ 置为 $\delta R_i$，垂直分量、位移和速度保持不变。每个事件给出一对跳量

$$
Q^+-Q^-=-b_i |u_i^\mathsf{T}\delta T_i^-|^2+b_i|\delta R_i|^2 .
$$

第一项移除旧径向分量的贡献，第二项加入与当前压力相容的新分量。两者都要记录。释放时 $\lambda_i=0$，没有跳量。这里的径向指摩擦圆半径方向，与叶片的径向坐标无关。

`balance` 只传播所选扰动向量，并在每条光滑段上同步积分三个连续项。每次入滑前计算两个离散项，再实际执行 `Variation.entry`，核对投影前后的能量差。最后检查

$$
e=(Q_\mathrm{end}-1)-\left(\int Q'\,d\theta+
\sum_\mathrm{entry}(Q^+-Q^-)\right).
$$

同时保留各段及各次投影的最大绝对收支差，避免正负误差相互抵消。回归测试故意关闭投影，解析振子即使完成时间积分也无法通过这项检查。

## 3　保持方向不变再比较

在 0/4 组通过[相位导数修正](jenkins_impulse.md)得到 $\theta_*=0.68239932$ rad，记相应的单位速度方向为 $r_*$。表中各项均为相对初始增量能量的百分数，因四舍五入，分项之和与合计有微小差别。

| 初始条件 | 阻尼 | 方向转动 | 滑移压力反馈 | 移除旧分量 | 加入新分量 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| $\theta_*,r_*$ | −4.08085 | −0.00166 | +7.66699 | −3.13614 | +2.68881 | +3.13715 |
| 同相位同方向，冻结 $\delta R$ | −4.03343 | −0.00008 | 0 | −0.06381 | 0 | −4.09731 |
| 零相位，方向仍取 $r_*$ | −4.08888 | −0.00062 | +0.73521 | −3.15206 | +3.62113 | −2.88522 |
| 零相位，重新优化方向 | −4.06718 | −0.00033 | +1.82372 | −4.18125 | +3.62529 | −2.79975 |

- 若只累加连续项，第一行会得到约 +3.5845%，漏掉了入滑时的净损失 0.4473%。沿同一方向在零相位，入滑项反而净增 0.4691%。只看离散项也无法解释总变化。
- 冻结组保持名义轨道和法向弹簧响应，仅在变分中令 $\delta R=\delta R'=0$。本表保持 $r_*$ 不变，因此得到 −4.097%。[上一篇](jenkins_impulse.md)允许冻结后重新选择方向，得到 −3.451%。冻结会改变后续扰动轨迹，不能简单删去表中两列就预测冻结的结果。

### 改变模态数与空间波数

每次重新校正相位峰。下表仍为相对初值的百分数，两项入滑贡献合并为一列。

| 每个波数的模态数 | 阻尼 | 方向转动 | 滑移压力反馈 | 入滑合计 | 总变化 |
|---:|---:|---:|---:|---:|---:|
| 2 | −4.0335 | 约 0 | +8.9604 | −4.6547 | +0.2721 |
| 6 | −4.0809 | −0.0017 | +7.6670 | −0.4473 | +3.1371 |
| 12 | −4.0814 | −0.0017 | +7.6878 | −0.4578 | +3.1470 |
| 24 | −4.0815 | −0.0017 | +7.6869 | −0.4565 | +3.1472 |

两阶模型的正反馈甚至比高阶模型强，结果却只增长 0.27%。其主要差别是过大的入滑净损失。这一比较包含各模型各自的最不利相位与方向，无法把差异单独归因于某一阶模态。

换成 1/5 复波数组，以 64 个相位点中前半周期最高的网格点 $\pi/4$ 为起点，6 阶模型的方向转动贡献为 −0.700%，远大于上表 0/4 组的 −0.0017%。不能在所有波数组中都忽略第二切向的影响。此组只检查了采样点，未修正峰位。

## 4　验证和复算

~~~bash
python -m unittest tests.test_jenkins_budget
python -m papers.2018_instability_boundary.jenkins_budget
python -m papers.2018_instability_boundary.jenkins_budget --order 1
python -m papers.2018_instability_boundary.jenkins_budget --count 2 6 12 24 --rtol 1e-12 --steps 128
~~~

已有[相位搜索](jenkins_impulse.md)对象 `launch` 和局部峰 `peak` 时，只需调用 `balance(launch, peak.phase, peak.velocity)`。下面的四分区、两阶短示例直接使用一个单位速度方向，不需要为这个滑移相位另组整周期矩阵。

~~~python
from importlib import import_module
import numpy as np

study = import_module("papers.2018_instability_boundary.jenkins_budget")
impulse = study.impulse
model = impulse.ring.modes(2, divisions=2)
system, shot, _ = impulse.base.solve(model.nominal)
paths = impulse.ring.arcs(system, shot)
launch = impulse.Impulse(model, system, paths, impulse.base.HZ, 0)
data = study.balance(launch, 1.0, np.eye(launch.n)[-1])
print(data.change, data.residual, data.entries)
~~~

- 解析振子的每段均用常系数矩阵指数求解，核对两次入滑损失和总变化。关闭投影的反例由局部能量检验拒绝。四分区 H8 测试再比较实数和复数波数组的 $Q_\mathrm{end}$ 与整周期矩阵的奇异值平方。
- 原始 H8 的每个方向在一周期内有 64 次代表点入滑。6 阶模型采用 DOP853，默认最大步长 $2\pi/64$，相对容差 $10^{-10}$、绝对容差为其 0.02 倍。0/4 与 1/5 的四种输入中，总收支差和局部收支差均小于 $4\times10^{-13}$。将方向积分最大步长减半、相对容差收紧至 $10^{-12}$，0/4 主算例表中的位数保持不变。`--steps` 和 `--rtol` 仅控制这项方向积分。
- 本次使用 Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1，CPU 单线程。H8 案例需要 scikit-fem 和公开网格，缺少时跳过实网格测试。给定脉冲方向后只需传播一个状态向量和五个标量，另行搜索最不利方向仍需前文的矩阵传递。收支闭合验证该模型内的能量计算，不能替代网格与模态收敛、非线性时域扰动或分离接触研究。
