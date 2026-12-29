# 同一 H97 截断，为什么能得到三种接触历程？

[最高阶柔度往返](impeller_transfer.md) · [独立刚度路径](impeller_h97.md) · [弧长实现](../research/mistuning/impeller_order_arc.py) · [解析折点与反例](../tests/test_impeller_order_arc.py)

## 一条走不到 H98 的路径

沿用 TD-13 假想摩擦支座，固定 2963 Hz、首扇区 1 g 附加质量、零预压及法向刚度 $5\times10^6$ N/µm。用 [H97 的刚度回转路径](impeller_h97.md) 找到每周期切换 42 次的起点。在 H98 方程中先将末阶柔度乘以零，再慢慢增加该系数 $\lambda$。H98 没有独立外载，故起点的第 98 阶位移为零，但第 98 阶反力一般不为零。

| 策略 | 初始方向 | 结果 | 代价 |
|---|---|---|---|
| 单调增加，沿用上一点 | H97 向上 | 最后接受约 0.00270806，触及步长下限 | 36 条记录，23 条拒收 |
| 单调增加，切线预测 | H97 向上 | 最后接受约 0.00270797，触及步长下限 | 42 条记录，24 条拒收 |
| 切换到弧长，最大步 $1.5\times10^{-4}$ µm | H97 向上 | 绕回零柔度，重解得到 26 次事件 | 96 个弧长点，弧上重试 1 次 |
| 最大步改为 $5\times10^{-5}$ µm | H97 向上 | 同一个事件数，幅值、峰值力及耗能相符 | 270 个弧长点，弧上重试 4 次 |
| 从低刚度单独求 H98，再降阶和返回 | H98 向下 | 中间得到 24 次事件，回到原 H98 | 往返共 139 条，38 条拒收 |

两条弧长路径在进入弧段前各另有 8 次拒收。细步的相邻两点 $\lambda$ 分别约为 0.002708129、0.002708146，切线的参数分量由正变负。这里看到的是**辅助柔度参数的局部极大值**。两个端点的函数值不能当成极大值的上下界。在这一段强制 $\lambda$ 单调上升，会丢掉向回走的解。

![辅助柔度转向、相邻两档步长与三种 H97 耗能](figures/impeller_order_arc.svg)

## 双坐标校正

把谐波位移实部和虚部展开成实向量 $x$，反力为 $r$，自由响应为 $g$，柔度为 $G(\lambda)$。记 $F$ 为事件接触力的 Fourier 投影。只调制最后一个柔度块，保留反力的完整阶数。为统一延拓单位，取 $u=s\lambda$，试验里 $s=1$ µm。

$$
R_x=x-g+G F(x),\qquad R_r=r-F(g-Gr).
$$

令 $c=(\partial_\lambda G)r/s$，$D=\partial_xF$。在运动坐标中用增广列 $c$ 求切线。由上个点的单位切向量 $t=(t_x,t_u)$ 作预测 $z_p$，校正始终落在同一个截面 $t^\top(z-z_p)=0$ 上。反力坐标中必须把截面对 $G$ 的依赖也算进去。两种增广矩阵为

$$
\begin{bmatrix}I+GD&c\\t_x^\top&t_u\end{bmatrix},
\qquad
\begin{bmatrix}I+DG&Dc\\-t_x^\top G&t_u-t_x^\top c\end{bmatrix}.
$$

直接从原柔度块求导，在 $\lambda=0$ 不做除法。直流虚部受约束。运动校正后切换反力方程精修，同时查原方程、截面误差、切换时刻和短区间长度。若横向校正距离超过预测步长的一半，或新旧单位切线内积小于 0.5，拒绝并缩短步长。回到零柔度后，去掉最后一阶重解，检查保留系数和接触历史。此时才将结果列入 H97。

## 在相同截断系统上看物理量

| H97 解的来路 | 切换事件数 | 轴向基频 (µm) | 峰值法向力 (N) | 每周期耗能 (µJ) | 带外增量力 RMS 占比 |
|---|---:|---:|---:|---:|---:|
| 刚度回转截面 | 42 | 0.72085040 | 38.203903 | 0.08751714 | 30.145% |
| H98 辅助方程折返 | 26 | 0.72553128 | 38.227736 | 0.06702129 | 29.591% |
| 独立 H98 端点向下降阶 | 24 | 0.72594094 | 38.235362 | 0.06526443 | 29.494% |

最大值相对最小值，轴向位移相差约 0.71%，峰值法向力相差约 0.082%，耗能相差 **34.10%**。摩擦功是沿一整周滑移路径的积分。即使压力峰相近，切换次序和滑移持续时间不同也会改变耗能。仅按基频幅值近邻去重容易漏掉这些根。

粗细两步所得 26 事件端点，轴向幅值差 $5.64\times10^{-10}$ µm，峰值力差 $6.06\times10^{-8}$ N，耗能差 $3.30\times10^{-9}$ µJ。从 H98 端点降阶再返回后，逐系数最大位移差 $9.69\times10^{-10}$ µm，最大反力差 $9.20\times10^{-9}$ N。这些差值只核对指定路径和截断阶。尚不能证明根已经找全、连续系统稳定或带外力已收敛。

## 可以用一元方程检查折返吗？

在 H2 小模型中指定法向运动 $q=-1+1.02\cos\theta+b\cos 2\theta$ µm，压力 $2[q]_+$，非零动态柔度为 $G_2=-3$ µm/N。令 $\phi$ 为正半周上的开离角，在接触区间直接积分得

$$
F_2(b)=\frac{2}{\pi}\left[-\sin 2\phi+1.02\left(\sin\phi+\frac{\sin3\phi}{3}\right)
+b\left(\phi+\frac{\sin4\phi}{4}\right)\right].
$$

由 $b=3\lambda F_2(b)$，独立解 $F_2-bF'_2=0$ 得 $b\approx0.05866292$ µm、$\lambda\approx0.86614592$。测试以弧长追踪两侧，逐点与解析力和斜率比较，另用方向差分核对增广反力矩阵。该小模型选择负的动态柔度来构造折返，并未给 TD-13 指定这一数值。

## 复算

先按 [线性场说明](impeller_h97.md) 在新目录准备到 H98 的 99 个线性场。准备过程需要独立取得 TD-13 网格、大内存和磁盘空间。如果已有同配置的场文件，可直接执行后续命令。每次用新文件名。

~~~bash
python -m unittest tests.test_impeller_order_arc tests.test_impeller_transfer
python -m research.mistuning.impeller_joint research/mistuning/results/fields98 --solver pardiso --hz 2963 --order 98 --prepare --preload 0
python -m research.mistuning.impeller_order_arc research/mistuning/results/fields98 --step 0.00015 --csv gain-coarse.csv
python -m research.mistuning.impeller_order_arc research/mistuning/results/fields98 --step 0.00005 --csv gain-fine.csv
python -m research.mistuning.impeller_order_arc research/mistuning/results/fields98 --from-h98 --csv from-upper.csv
~~~

弧长计算要求源端 42 次事件、终端 26 次事件和不同的位移系数。CSV 的 section 行给出降阶重解的终端。反向计算则要求返回差和事件检查都通过。中间 $0<\lambda<1$ 的解只供连接两个方程使用。预测策略和入口区间是这一工况的实验选择。换频率、载荷或材料后，不能把事件数写成普适验收条件。
