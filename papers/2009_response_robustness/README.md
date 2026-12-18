# Petrov 2009 · 受迫响应灵敏度与鲁棒性

[E. P. Petrov, *Analysis of sensitivity and robustness of forced response for nonlinear dynamic structures*, MSSP 23 (2009), 68–86](https://doi.org/10.1016/j.ymssp.2008.03.008)

**自设两自由度间隙振子的算法验证。** 原文三组算例都采用有限元结构，现有资料无法重建。这里用透明的小模型核对式 (8)–(9)、(11)、(17)–(25)、(29)–(37)，下文所有曲线及数值均为本模型实算。频率扫描中，响应最高的频率与最不稳健的频率相差 0.225 rad/s。

在仓库根目录运行 `python -m papers.2009_response_robustness.run`。

[求解代码](run.py) · [频响与各参数的鲁棒性](results/response.csv) · [一、二阶导数核验](results/derivatives.csv) · [扰动后完整重算](results/perturbations.csv)

![两自由度模型响应、四个相对灵敏度以及联合鲁棒性](results/robustness.png)

## 1. 物理矩阵与激励也可以变化

设 $e_i$ 为第 $i$ 个单位向量，$[u]_+=\max(u,0)$，$\theta=\omega t$。计算

$$
M\ddot x+C\dot x+Kx+12e_2[x_2-0.01]_+=F e_1\cos\theta,
$$

$$
M=\begin{bmatrix}2&0\\0&1\end{bmatrix},\quad
C=\begin{bmatrix}0.9&-0.1\\-0.1&0.7\end{bmatrix},\quad
K=\begin{bmatrix}40&-10\\-10&20\end{bmatrix},\quad F=2 .
$$

参数为 $K_{11},M_{22},C_{11},F$。令 $\delta_i=(b_i-b_i^0)/b_i^0$，依次允许相对变化 $\pm1\%,\pm1\%,\pm2\%,\pm1\%$。程序用小数表示，如 0.01 代表 1%。保留直流及六阶谐波，采用事件积分与解析微分，512 个相位样本用于初识别周期最大值，再按驻值条件细化相位。

与仅改变力元参数的计算相比，固定 $q,\omega$ 对外载和线性块求偏导会产生两项。将原文 $Z,P$ 分别写为 $A,f$，有

$$
R=Aq+F_n(q)-f=0,\quad J=A+F_{n,q},\qquad
Jq_i=f_i-A_i q .
$$

矩阵和载荷对本例参数均为仿射函数。按每阶余弦、正弦排列，

$$
A_{h,i}=
\begin{bmatrix}
K_i-(h\omega)^2M_i & h\omega C_i\\
-h\omega C_i & K_i-(h\omega)^2M_i
\end{bmatrix},\qquad
J q_{ij}=-A_iq_j-A_jq_i-F_{n,qq}[q_i,q_j].
$$

例如 $K_1=40e_1e_1^T$，$f_4$ 仅在第一自由度基频余弦槽为 2。`partials` 用 `Model.harmonics` 装配导数块。`sensitivities` 对标称解的 $J$ 进行一次 LU 分解，先批量求四列一阶导数，再用同一分解求十六列二阶导数。力元的方向导数由 `problem.aft.get_jacobian(vec2=...)` 给出。

```python
_, J = problem.equilibrium(q, w, True)
lu = torch.linalg.lu_factor(J[0])
dA, df = partials(problem, w)
dq = torch.linalg.lu_solve(*lu, (df - dA @ q[0]).T)
```

## 2. 从系数导数到最大位移

令 $u=x_2(\theta)$，$g=\max_\theta |u|$，$\theta_*$ 为取得绝对峰值的相位，$\sigma=\mathrm{sign}(u(\theta_*))$。在孤立、非退化极值处，$u_\theta=0$。按式 (20)–(24) 求导，

$$
g_i=\sigma u_i,\qquad
g_{ij}=\sigma\left(u_{ij}-\frac{u_{\theta i}u_{\theta j}}{u_{\theta\theta}}\right).
$$

第二项保留峰值相位随参数移动的影响。程序复用 `SensitivitySolver.sen1_cal` 和 `sen2_cal`。若两个极值交换主导地位、事件擦边或 $J$ 奇异，需逐侧检查导数。图中相对灵敏度 $g_i/g_0$ 表示对应物理参数上升 1% 时，峰值的一阶相对变化百分数。

## 3. 不确定区间内的鲁棒性

对固定的频率，令 $s=\nabla_\delta g,H_g=\nabla_\delta^2 g$，$d_i$ 为相对变化限值。

$$
\Delta g_\mathrm{I}=s^T\delta,\qquad
\Delta g_\mathrm{II}=s^T\delta+\tfrac12\delta^TH_g\delta,\qquad
\mathcal R=100\left(1-\frac{\max_{|\delta_i|\le d_i}|\Delta g|}{g_0}\right).
$$

线性预测的最大绝对变化为 $\sum_i |s_i|d_i$。二次预测逐一枚举每个变量处于下界、上界或自由状态，共 $3^4$ 种组合。在各个面上检查自由方向的驻点和可行性，保留绝对变化最大的候选点。若自由子块奇异且存在平坦驻点，可沿零空间到达更低维边界。仅变化一个参数时同样检验内点和端点。此枚举适用于小维参数集，维数升高应使用带界优化器。

## 4. 实算核验与边界

在 3.2–6.2 rad/s 取 121 个频率，步长 0.025 rad/s。最大未缩放平衡残差为 $5.07\times10^{-15}$。网格上最大位移为 0.398144，出现在 3.875 rad/s。二次近似下最低联合鲁棒性出现在 3.65 rad/s，预测值 91.8566%。

| 3.65 rad/s 的量 | 结果 |
| --- | --- |
| 标称峰值 | 0.27521446 |
| 二次模型的最不利参数变化 | $(-1\%,+1\%,-2\%,+1\%)$ |
| 一阶预测 / 二阶预测 / 重求解峰值 | 0.29662850 / 0.29762634 / 0.29764177 |
| 重新求解各角点得到的鲁棒性 | 91.8510% |

每隔十个频点并加上上述最小值位置，共抽查 14 个频率。逐个重建扰动后的模型，以标称系数热启动，再完整求解非线性平衡方程。

- **导数核对** 对四个坐标和联合方向 $(1,-1,1,-1)$，用步长 $10^{-4}$ 的中心差分检验。140 条记录中，一阶与二阶 Fourier 系数方向导数最大相对误差分别为 $8.87\times10^{-7}$ 和 $2.94\times10^{-4}$。后者出现在激励二阶导数很小的 3.2 rad/s 处。
- **有限扰动核对** 每个频率重算 16 个角点，同时检查二次预测最不利点，重合则去重。224 组重算中，预测误差相对标称峰值的最大值分别为 0.418% 和 0.0407%。图中空心圆表示这些重算样本的最差值。有限采样无法保证覆盖真实非线性问题的全部内部极值。该指标衡量参数不确定性下的响应变化，周期解稳定性需另行计算。

## 原文算例还缺什么

| 位置 | 原结构与研究内容 | 未能重建的输入 |
| --- | --- | --- |
| §5.1，图 1–3 | 37,600 自由度悬臂梁，间隙、摩擦接触的一阶和二阶导数 | 原网格与矩阵、接口节点映射、载荷和观测坐标 |
| §5.2，图 4–6 | 92 个带冠叶片，第四发动机阶次，过盈和摩擦系数的不确定性 | 扇区模型、冠部接触对及局部坐标、行波载荷 |
| §5.3，图 7–11 | 24 叶片整体叶盘，每扇区 21,555 自由度，叶下阻尼器参数和联合鲁棒性 | 真实扇区矩阵、阻尼器耦合模型、离心预载及接口映射 |

## 八叶盘叶冠扩展 · 响应峰和最弱稳健性是否重合

对照式 (29)–(37)，用一、二阶导数构造局部预测，并重算参数盒角点和二次模型的极值候选。

预压 1.15 N 和 μ = 0.30 各扰动 ±5%。标称幅值网格峰在 2710 Hz，最低样本稳健性为 52.39%，出现在 2690 Hz。有限样本上的最大预测误差由 8.54% 降到 1.72%，连续参数域的最坏情形仍待证明。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2009_response_robustness.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
