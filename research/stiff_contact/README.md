# 事件积分相同，为什么大刚度仍会不收敛？

在 [Petrov 与 Ewins 2003 式 (35)](../../examples/2003_friction_interface/README.md) 的零间隙模型中，固定 $\omega=20$ rad/s。用线性解直接启动 Newton 和 LM，四档目标刚度都未达到容差。先解较软的接触，再逐步提高刚度，两种导数后端都到达了四个目标。**初值也会影响收敛，即使接触时间窗已经按事件切分。**

![同一事件积分下的三种启动方式与接触时间占比](../../docs/figures/research_stiffness.png)

[运行脚本](run.py) · [同伦](../../nhp/discovery/homotopy.py) · [回归测试](../../tests/test_research_stiff_contact.py) · [均匀采样与事件积分对照](../../docs/notebooks/01_gap_integration.ipynb)

## 固定哪些量

$$
\ddot x+0.4\dot x+40x+k[x]_+=100\sin(\omega t),\qquad
k(t_s)=5(k_*/5)^{t_s},\quad 0\le t_s\le1.
$$

$t_s$ 表示人工路径参数，与物理时间 $t$ 分开。各组均用十阶谐波、事件投影和双精度。取 $\|R\|_\infty/100\le10^{-9}$。线性初值来自去掉单侧力的模型。Newton 上限为 40 次校正，稠密 LM 上限为 40 次残差求值。两者的数字不能作为等成本计时比较。

每个目标 $k_*$ 独立从 5 出发，初始步长 $1/8$。每步以前一接受解为初值，失败时回退并减半步长，成功后允许恢复步长。每个子问题同样最多校正 40 次。该策略用更多子问题换取更接近目标根的初值，属于本项目的实参数同伦试验。

```python
from nhp.discovery import homotopy
from research.stiff_contact.run import model

target = 2.4e6
def family(t):
    return model(5 * (target / 5)**t, "analytic")

for t, q, info in homotopy(family, 20.0, steps=8, max_err=1e-9):
    print(t, info.scaled_residual)
```

## 怎样核对收敛

下表使用解析微分。前两列和同伦列均为退出时的缩放残差，直接校正失败的状态不参与物理量比较。最后两档刚度为额外压力测试。

| 目标 $k_*$ | 直接 Newton | 直接 LM | 同伦末点 | 接受点数 | 基频幅值 | 接触占比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $2.4\times10^3$ | 0.423 | 0.444 | $3.00\times10^{-15}$ | 9 | 0.346831 | 14.678798% |
| $2.4\times10^6$ | 1.758 | 0.712 | $1.68\times10^{-12}$ | 9 | 0.369932 | 1.236667% |
| $2.4\times10^8$ | 4.162 | 0.758 | $5.27\times10^{-10}$ | 10 | 0.370253 | 0.265775% |
| $2.4\times10^{10}$ | 29.283 | 1.069 | $4.03\times10^{-10}$ | 11 | 0.370268 | 0.057253% |

在同一组事件区间上，另用每段 40 点 Gauss–Legendre 求积计算非线性力，用它重组方程。两后端共八个末点，最大未缩放残差约 $5.25\times10^{-8}$，自动微分与解析末点的最大系数差为 $1.07\times10^{-11}$。在 $2.4\times10^6$ 处另与[原 40 档增刚方案](../../examples/2003_friction_interface/cases.py)比较全部系数。

这只验证了规定频率和截断阶数下的离散平衡。复核共用了接触边界，不能排除共同漏检事件的风险。实际冲击峰力和接触时间还需升阶与独立时域验证。最大测试刚度也不代表求解极限。

在仓库根目录运行 `python -m research.stiff_contact.run`。`results/attempts.csv` 记录成功和失败，`paths.csv` 记录所有接受步，`checks.csv` 记录复核量，`stiffness.png` 绘制上图。
