# 极硬接触，位移平衡后为什么还要复核力？

[端口方程](../nhp/harmonic/receptance.py) · [接触时序比较](../nhp/analysis/contact_order.py) · [三个回归算例](../tests/test_refine_reaction.py) · [摩擦单元](../nhp/forces/friction.py)

求解接触问题时，常常先得到局部位移，再把接触力送回结构恢复应力。如果局部刚度是 $5\times10^6$ N/μm，只需要 $2\times10^{-12}$ μm 的位移偏差，闭合段就可能多出 $10^{-5}$ N 的力差。下面的校正只在**已求得的邻近解**上使用。原来的 `solve_receptance` 保持不变。

## 1　两个有量纲的残差

令 $g$ 是外载在接触端口产生的自由响应，$G$ 是同一组端口的线性动柔度，$F$ 表示接触力的 Fourier 投影。每阶的 $G_h$ 独立，$F$ 的切线会耦合所有阶次。采用真实的余弦、正弦系数计算导数，复数存储为 $a-ib$。

$$
R_d(d)=d+G F(d)-g,\quad r=F(d),\quad \hat d=g-Gr=d-R_d(d).
$$

结构回代得到的位移是 $\hat d$。将其重新送入力定律可得到**力缺陷**

$$
R_r(r)=r-F(g-Gr)\approx F'(d)R_d(d).
$$

最后的近似要求事件次序未改变，且导数存在。即使事件积分精确，浮点舍入也可能造成明显的 $R_r$。分别测量同一 $d$ 下两种投影之差、$F(d)$ 与 $F(\hat d)$ 的差，以及从全场恢复的 $F(d_{\mathrm{FE}})$ 与 $F(\hat d)$ 的差，可以区分积分、局部平衡和结构回代三个误差来源。

## 2　把接触力作为最后一步的未知数

$$
J_d=I+G F'(d),\qquad J_r=I+F'(\hat d)G,\qquad J_r\Delta r=-R_r.
$$

切线中的 $G$ 从左侧改到右侧。程序复用同一力投影和稠密 LM 校正器。正弦直流分量为占位符，校正中始终为零。无需对柔度求逆，允许某一阶完全受约束。`force_tol` 与 `motion_tol` 分别限制力和位移的实系数最大绝对值。

```python
from nhp.harmonic import solve_receptance, refine_reaction

d0, r0 = solve_receptance(G, g, law, config, max_err=1e-9, polish=True)
d, r = refine_reaction(G, g, law, config, r0, force_tol=1e-8, motion_tol=1e-9)
```

`polish=True` 尝试在位移方程内修正小步停机。`refine_reaction` 则改用力方程，默认最多八次残差调用。成功后保留**同一对** $(d,r)$，用 $r$ 回代结构。重新用 $F(d)$ 覆盖 $r$ 可能再次放大误差。验收时分别计算 $\|r-F(d)\|_\infty$ 和 $\|d+GF(d)-g\|_\infty$。只检查 $d+Gr-g$ 没有意义，它由构造自动成立。

对于事件摩擦还可以执行以下检查。`switch_change` 比较模式、滑移方向、切换相位和各段时长，允许起始相位处的循环换序。模式不一致会返回无穷大。阈值应由本算例分辨率和目标量决定。

```python
from nhp.analysis import switch_change
phase_rad, relative_duration = switch_change(law, d0, d)
```

## 3　一个无需网格的反例

下面保留一阶和直流，外力只有直流。单位为 μm 和 N。指定一个已满足 $10^{-9}$ μm 位移要求的初值，以便单独观察最后的回代。

```python
import numpy as np
from nhp import HBConfig
from nhp.forces import Gap
from nhp.harmonic import refine_reaction

k = 5e6
d0 = 2.0**-22
epsilon = 5 * 2.0**-41
G = np.ones((2, 1, 1))
g = np.array([[d0 + k*d0 - epsilon], [0.]])
r0 = np.array([[k*d0], [0.]])
law = Gap([0], 0., k, integration="event")
d, r = refine_reaction(G, g, law, HBConfig(1, 32, "analytic"), r0,
                       force_tol=1e-8, motion_tol=1e-9)
print(abs(k*(g-r0)-r0).max(), abs(k*d-r).max(), abs(d+k*d-g).max())
```

| 同一校正前后 | 位移平衡误差，μm | 结构回代后力缺陷，N |
|---|---:|---:|
| 初始闭合解 | $2.27\times10^{-12}$ | $1.137\times10^{-5}$ |
| 力坐标校正，解析或自动微分 | $<10^{-9}$ | $<10^{-9}$ |

这里的目标是满足两个门槛，位移误差未必单调下降。将位移要求收紧到 $10^{-16}$ μm 时，测试要求程序拒绝此解。耦合摩擦测试另给出非对称柔度、零直流柔度、复谐波和两种切线的对照。

## 4　需要保留的失败路径

- 同一状态处有 $\det(I+GF')=\det(I+F'G)$。力坐标无法消除折点或分岔奇异性。必要时仍需弧长延拓或其他增广方程。
- 校正前后若分离、粘着、滑移的顺序变化，需要检查是否跨支。例子中 $y=-10^{-9}+1.25\times10^{-9}\cos\theta$ μm 有接触，将交流项乘以 0.4 就变为全开。两个位移只差 $7.5\times10^{-10}$ μm。`switch_change` 会报告序列不匹配。
- 低阶谐波可以同时满足两种方程。对给定位移用 `contact_cycle` 检查未保留力的 RMS，再增阶重求轨道，比较峰力、开离时长和耗能。两种残差都小仍不足以证明轨道稳定，更不能证明无其他解。

运行 `python -m unittest tests.test_refine_reaction tests.test_receptance`。
