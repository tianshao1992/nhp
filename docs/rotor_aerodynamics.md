# 旋转叶盘的热预载与气动反馈

**全带最大值接近，能否说明每片叶的幅值都算准了？** 在 TD-45 的同一组 50 个频点上，按下述模型计算，最大值和厂商图都指向第 10 片，幅值相差 6.0%。在 522.76 Hz，最大值却相差约 25%。此处直接求解和极点展开的差异远小于这两个数字。

[静止结构基线](blade_mistuning.md) · [输入与求解](../research/mistuning/README.md) · [旋转程序](../research/mistuning/rotating.py) · [官方图的读法](../research/mistuning/rotor_reference.md)

## 1　先求叶盘在转速下的形状

采用 [TD-45 的 Rotor 67](../research/full_annulus/td45.md)，在旋转坐标下固定 $\Omega=1680$ rad/s，温度从 22 升至 50 °C，$\alpha=1.2\times10^{-5}$ K$^{-1}$。取 $\boldsymbol x$ 为原始节点位置，$P$ 逐节点取出垂直于转轴的两个分量，$T$ 将独立静位移展开为包含周期面和绑定面的全坐标。预载阶段为调谐结构，全环只需零阶次。对载荷比例 $a$ 求解

$$
r=T^T[f_{\mathrm{int}}(u,a)-a\Omega^2 MP(x+u)-a f_0]=0,\qquad u=T y .
$$

本例 $f_0=0$。谐波压力留在下一阶段。采用总拉格朗日描述与 St. Venant–Kirchhoff 材料，允许有限转动，限于小弹性应变。均匀热膨胀用一阶自由应变。令 $F=I+\nabla_X u$，

$$
E=\tfrac12(F^TF-I)-a\alpha\Delta T I,\quad
S=\lambda\,\mathrm{tr}(E)I+2\mu E,\quad
f_{{\mathrm{int}},b}=\int F S\nabla_X N_b\,dV .
$$

对虚位移方向 $\delta u$，令 $H=\nabla_X\delta u$。则

$$
\delta E=\tfrac12(F^T H+H^T F),\qquad
\delta(F S)=H S+F[\lambda\,\mathrm{tr}(\delta E)I+2\mu\delta E] .
$$

第一项含已有应力，第二项含变形后的应变梯度。两项给出 [内力切线](../research/mistuning/finite_spin.py) $K_{\mathrm{int}}$。外力随位移变化，故扰动刚度为 $K_t=K_{\mathrm{int}}-a\Omega^2 MP$。把离心拉应力引起的增刚和旋转软化混在一起，容易漏掉后者。以同一网格的小变形离心初应力近似为例，单独加初应力时二节径首频约 568.14 Hz，再扣除离心载荷切线后约 523.97 Hz。这一对照不含温升。

### 第一步为何采用上个载荷点的切线

热应变已增加、节点尚未伸长时，试探状态会产生额外压应力。将热应变、离心加速度与外力按同一比例分步施加。每步第一次先用上一步已经平衡的切线预测，随后完全恢复当前状态的 Newton 切线和原残差。第一步采用未受载结构的刚度。预测不改变目标平衡方程。

| 同一热态目标 | 求解表现 |
|---|---|
| 两步，直接使用试探切线 | 本次 oneMKL PARDISO 在数值分解阶段报告 −4，未得到静平衡 |
| 两步，先预测 | 最大位移 2.742934 mm，末步归一残差 $6.3\times10^{-13}$ |
| 十步，先预测 | 与两步的位移向量相对差 $7.78\times10^{-11}$ |

每步以初始残差范数、该步外载范数和 1 N 三者最大值归一化，阈值 $10^{-8}$。故障码不能单独证明物理失稳。若仍失败，应检查刚体模态、约束矛盾、变形后 Jacobian、载荷步长与屈曲分支。预测不能跨越所有极限点。

## 2　压力如何进入响应方程

采用 $e^{i\omega t}$。外部 EO2 复压力按[薄边分侧四近邻插值](../research/mistuning/pressure.md)和 $9\times9$ 面求积得到 $f$。在 NHP 的负指数行波约定下，整环输入的正相位用 $e=-2$ 表示。振动诱导的压力是另一套数据，按[固定界面单叶模态](../research/mistuning/aero.md)先生成复刚度 $a_d$，默认沿用单叶的全局四近邻、$3\times3$ 面求积。两组输入随扫频保持不变。

设 $w=K_b\phi/\lambda_b$ 为单叶坐标的恢复向量，$w^T\phi=1$，保留根部反力行。对按正角度排列的物理扇区，

$$
q_j=w^Tu_j,\qquad g=\mathrm{IFFT}(a\odot\mathrm{FFT}(q)),\qquad
f_{{\mathrm{aero}},j}=w\,g_j .
$$

该力放在残差左侧。物理波形 $e^{-2\pi i n j/N}$ 在正向 FFT 中落在 $(-n)\bmod N$。若该阶次的扇区物理基为 $\Psi_n$，则降阶气动块为

$$
A_n=a_{(-n)\bmod N}(w^T\Psi_n)^H(w^T\Psi_n).
$$

调谐基态上的叶片内力切线按给定相对偏差 $\delta_j$ 缩放，盘体和离心软化不随之缩放。未对每一种失谐排列重求非周期静平衡。保持[所有阶次耦合](blade_mistuning.md)形成 $K_r$，取损耗因子 $\eta=0.01$，输出 $C$ 为 22 个 BLADETIP 的全局 Z 分量。忽略陀螺和旋转过程中随频变化的流体反馈。

## 3　非对称反馈下的快速扫频

$$
D=(1+i\eta)K_r+\mathrm{diag}(A_n),\qquad
D V=V\,\mathrm{diag}(\lambda_\ell),\qquad
u_{\mathrm{tip}}(\omega)=\sum_\ell
\frac{(CV)_{:\ell}(V^{-1}f_r)_\ell}{\lambda_\ell-\omega^2}.
$$

投影后的质量为单位阵。$D$ 通常非正规，左投影通过解 $Vb=f_r$ 得到，直接用 $V^H f_r$ 会改变残量。实测本例 $\kappa_2(V)\approx3.14$。当其超过 $10^6$ 时，`sweep` 发出警告并回到逐频线性方程直接求解。阈值为双精度经验保护，不能给出所有近极点工况的误差上界。单测用 Jordan 块和零阻尼奇点检验回退及失败。

~~~python
import numpy as np
from nhp.fem.mistuning import sweep
from research.mistuning import aero, reduction, rotating

part, delta = rotating.operating_point(solver="pardiso")
basis, free = reduction.reduce(part, len(delta), solver="pardiso", steps=4)
feedback = aero.study(solver="pardiso").project(part, free)
system = basis.system(delta, eo=-2)
hz = np.linspace(503.76, 553.76, 251)
u = sweep(*system, hz, 0.01, feedback=feedback)
ref = sweep(*system, hz, 0.01, feedback=feedback, direct=True)
print(np.linalg.norm(u-ref) / np.linalg.norm(ref))
~~~

同机 CPU 单线程，Intel Core Ultra 9 290HX Plus，Python 3.11.18，NumPy 2.4.6，SciPy 1.17.1，复双精度。396 维，251 点，每次都重新分解。各预热一次后交替三轮，另有独立核验作业在运行。

| 频响算法 | 中位时间，范围 | 同一组复响应相对差 |
|---|---:|---:|
| 逐频直接求解 | 2.301 s，2.038–2.499 s | 基准 |
| 一次复特征分解与极点展开 | 0.265 s，0.236–0.266 s | $1.78\times10^{-11}$ |

扫频部分约快 8.68 倍。本次读入、装配与预载用 65.46 s，降阶与气动数据处理另用 59.23 s。首次只算一条曲线，节省约两秒。载荷空间、预载和气动系数不变时，重复研究激励或刚度偏差排列更有价值。每次刚度变化仍须重算极点。

## 4　哪些量已经核对

第一组为本模型 503.76–553.76 Hz 内间隔 0.02 Hz 的网格最大值。只改变表中列出的条件。反向波保留原有复压力。

| 激振阶次 | 结构 | 气动项 | 控制叶片 | 峰所在频率 Hz | 幅值 μm |
|---:|---|---|---|---:|---:|
| −2 | 调谐 | 关 | 全部 | 524.12 | 103.69 |
| −2 | 失谐 | 关 | 10 | 518.34 | 140.58 |
| −2 | 失谐 | 开 | 10 | 518.42 | 85.08 |
| +2 | 失谐 | 关 | 15 | 517.00 | 139.17 |
| +2 | 失谐 | 开 | 15 | 516.68 | 78.91 |

对负二阶激励分别关闭和打开气动项，均在 504.76、517.76、518.42、522.76、524.12 和 553.76 Hz 以 747,120 个独立自由度复查。在物理空间直接重算各扇区气动力及接缝平衡，12 点均在 6 次校正后满足 $\|f-Zu\|_2/\|f\|_2<2.84\times10^{-7}$。22 个叶尖组成的复响应向量相对全阶差，关闭时最高 $3.92\times10^{-5}$，开启时最高 $1.60\times10^{-5}$。这 12 次检查只针对同一组输入、离散与线性化。

第二组严格采用[原文图 45.19、20、27、28](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecmistuningresults.html)对应的各 50 点，比较 50 个最大幅值构成的包络以及 522.76 Hz 的 22 个逐叶幅值。相对差均以厂商读图向量的二范数为分母。

| 量 | 调谐无气动 | 失谐有气动 |
|---|---:|---:|
| 全带峰，本程序 / 读图，μm | 约 103.5 / 94.8 | 84.81 / 79.99 |
| 包络相对差 | 24.51% | 18.17% |
| 固定频率最大值，本程序 / 读图，μm | 92.18 / 95.13 | 70.84 / 56.67 |
| 固定频率逐叶相对差 | 3.10% | 10.89% |

厂商图在固定频率的第 2、5 片仅差约一个像素，本程序分别为 70.84 和 61.87 μm。最大值误差明显大于整圈平均误差。频率轴配准、振型归一、载荷空间插值、积分规则和接触绑定都需要分开评估。未运行 MAPDL 或 CFX，也未取得运行实测。不能据此评定疲劳寿命或任意失谐盘的稳定性。

## 5　频率对了，振幅也会对吗？

将前面的总拉格朗日模型保留为默认基线。加入 `--solid-tie` 后，整盘采用[叶根体插值、对数应力与自动积分](../research/mistuning/rotor_steady.md)。三项改动的单独影响见链接中的四组同网格试验。外力、失谐值、损耗、单叶气动系数及求解精度不变。失谐仍只作用于同一热态的叶身刚度。下面逐行使用相同的厂商频点。

| 量 | 原模型 | 修订模型 | 参考 |
|---|---:|---:|---:|
| 调谐 EO2 首频，Hz | 524.138 | 522.694 | 522.69、522.70 |
| 调谐 50 点包络相对差 | 24.51% | 9.42% | 图 45.19 |
| 调谐 522.76 Hz 逐叶幅值相对差 | 3.10% | 9.13% | 图 45.20 |
| 失谐含气动 50 点包络相对差 | 18.17% | 17.48% | 图 45.27 |
| 失谐含气动 50 点最大值，μm | 84.81 | 85.06 | 79.99 |
| 失谐含气动 522.76 Hz 最大值，μm | 70.84 | 59.88 | 56.67 |
| 失谐含气动 522.76 Hz 逐叶幅值相对差 | 10.89% | 7.80% | 图 45.28 |

修订模型把调谐共振移近 522.76 Hz，改善了整带曲线，却让这个频点的调谐振幅偏大。含气动的失谐盘在更密的 0.02 Hz 网格上于 517.00 Hz 达到 85.19 μm，第 10 片控制。把气动反馈关掉，变为 516.92 Hz 的 140.88 μm，仍由第 10 片控制。固定频率 522.76 Hz 下，第 2、5 片分别为 59.88 和 55.91 μm。只核对一个频点容易误判控制叶片。

对修订模型重复前述 12 次物理空间检查，最大相对残差 $2.88\times10^{-7}$ 以内，叶尖复向量相对差在无气动和有气动时分别低于 $3.47\times10^{-5}$ 和 $1.40\times10^{-5}$。这些离散方程误差比读图差异小得多。优先查压力映射、气动投影和约束假设。分块加速约 8.24 倍的测量只涉及同一物理模型的内力和刚度装配，不计求解及扫频。

## 6　复算

按[数据说明](../research/full_annulus/td45.md)取得原包。只在 `--reference` 时联网读取公开图片。先设置单线程和 [PARDISO](../research/sparse_solvers/README.md) 环境。最后一条是预期可能失败的对照。

~~~bash
python -m unittest tests.test_finite_spin tests.test_wave_feedback tests.test_rotor_reference
python -m research.mistuning.rotating --solver pardiso --timing --verify
python -m research.mistuning.rotating --solver pardiso --reference
python -m research.mistuning.rotating --solver pardiso --solid-tie --timing --reference --verify
python -m research.mistuning.rotating --solver pardiso --steps 10
python -m research.mistuning.rotating --solver pardiso --no-predictor
~~~

可用 `--legacy-load` 恢复全点云外力插值，`--cold` 仅去除整盘温升。`--blocks` 改变各空间阶次的载荷块数。`--verify` 输出每个频点通过与否、迭代步数、原方程残差、复位移相对差和耗时。残差超限或抽查点复位移相对差超过 $10^{-3}$ 会使该次核验失败。
