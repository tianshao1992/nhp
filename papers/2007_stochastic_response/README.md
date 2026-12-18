# 2007 · 摩擦参数不确定性与二阶响应近似

**自设两自由度验证。** Petrov，[GT2007-27981](https://doi.org/10.1115/GT2007-27981)。本文对照式 (3)、(4)、(24) 及图 7、11、12 的计算思路。原文使用带缘下阻尼器的整体叶盘，19 阶行波激励、五个奇次谐波和多个接触参数。缺少相同的几何、矩阵和载荷，以下频率与振幅均属于独立试验。

仓库根目录运行 `python -m papers.2007_stochastic_response.run`。

## 模型

$$
M\ddot x+C\dot x+Kx+e_2T=100 e_1\sin\omega t,\quad
M=I_2,\quad C=0.7 I_2,\quad
K=\begin{bmatrix}200&-100\\-100&140\end{bmatrix}.
$$

第二质量块连接 Jenkins 元件，$N=200$，粘着时 $\dot T=k_t\dot x_2$，滑移时 $|T|=\mu N$。标称 $b=(\mu,k_t)=(0.3,100)$。法向力固定，无分离。以第一个质量块的全波形峰值 $a=\max_\theta |x_1(\theta)|$ 为输出，使用事件积分、解析导数和 $h=0,\ldots,5$ 谐波，计算 6–15 rad/s 的 37 个频点。每次参数扰动均从对应标称周期解开始牛顿迭代。

## 从频域微分到统计量

调用 [run.py](run.py) 中的 nominal 函数。SensitivitySolver.solve2 计算 $q_i,q_{ij}$，sen1_cal 和 sen2_cal 计入峰值相位随参数的移动，得到梯度 $g$ 和 Hessian $H$。依照式 (3)、(4) 写成

$$
a_1=a_0+g^\top\Delta b,\qquad
a_2=a_1+\tfrac12\Delta b^\top H\Delta b.
$$

当两个参数独立正态、变异系数均取 5% 时，令 $\Sigma=\mathrm{diag}[(0.05b_i)^2]$。对这个二次多项式，

$$
E[a_2]=a_0+\tfrac12\mathrm{tr}(H\Sigma),\qquad
\mathrm{Var}[a_2]=g^\top\Sigma g+\tfrac12\mathrm{tr}(H\Sigma H\Sigma).
$$

这里给出的是多项式的矩。另用 $5\times5$ Gauss–Hermite 求积，在每个节点重新求非线性 HB。图 12 类比试验单独采用正态摩擦系数和均匀切向刚度 $k_t\in[95,105]$，对应原文中正态与均匀变量的组合，原文中的均匀变量是阻尼器质量。令 $s=|g_\mu|0.015,\ d=|g_{k_t}|5$，式 (24) 的一阶密度为

$$
p(a)=\frac{\Phi((a-a_0+d)/s)-\Phi((a-a_0-d)/s)}{2d}.
$$

$\Phi$ 为标准正态分布函数，两个频点各用 256 个扰动 Sobol 样本逐次求解验证，种子为 2007。

## 运行结果

| 核查量 | 一阶 | 二阶 |
|---|---:|---:|
| 摩擦系数 ±10% 时的最大峰值相对误差 | 3.664% | 1.886% |
| 37 点均值最大相对误差 | 0.909% | 0.297% |
| 37 点标准差最大相对误差 | 9.040% | 6.536% |

7.5 rad/s 靠近粘滑转换，二阶标准差 0.020495，直接求积 0.019238。将求积加密至 $9\times9$ 后标准差为 0.019188，滑移概率估计从 0.761 变到 0.682。切换指示量不连续，这两个概率值仍受求积节点影响。11 rad/s 的两种求积均给出标准差 0.040252，此时二阶近似为 0.040263。局部导数在接触状态固定的频段更可靠。

![自设两自由度随机响应](results/stochastic.png)

[统计量与导数](results/moments.csv) · [加密检查](results/refinement.csv) · [摩擦偏移](results/friction_shift.csv) · [解析概率密度](results/pdf.csv) · [直接样本](results/sobol.csv)

## 八叶盘叶冠扩展 · 分离附近，线性误差传播还可靠吗

式 (3)–(4) 从局部导数估计随机响应。本例给全盘共用的预压和摩擦系数施加独立对数正态扰动，变异系数为 10% 与 5%。

2725 Hz、两档预压、三组 Gauss–Hermite 求积共 662 次重求解。相对最高阶求积，0.50 N 和 0.085 N 时一阶标准差分别低估 2.28% 和 47.52%。后一工况跨越分离边界，高阶求积本身也有截断误差。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2007_stochastic_response.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
