# 擦边接触的反力为何会在升阶后反号？

[示例程序](../demo/gap_short_arc.py) · [单谐波闭式公式](algorithms.md) · [端口迭代](contact_krylov.md) · [回归测试](../tests/test_gap_short_arc.py)

单位刚度的单侧限位在极短的接触区间内产生微弱脉冲。给定同一条单位余弦位移，把最高谐波阶次从 1 提到 4 并将新增系数填零，**反力基波应保持不变**。旧的两种投影在这一检查中出现了不同程度的相消。再叠加一个极小的二次谐波，自动微分路径甚至给出反号。

这里单独检验指定轨迹上的力与导数。实际结构的位移误差可能远大于本例的穿透量。本例无法据此判断真实叶片会否接触、频响支路是否稳定或谐波阶次是否足够。

## 1. 一次只改一个因素

采用无量纲相位 $\theta\in[0,2\pi)$、间隙 $g=1-\delta$ 和刚度 $k=1$。定义

$$
x(\theta)=d+A\cos\theta+\varepsilon\cos(2\theta),\qquad
f(\theta)=\max(x(\theta)-g,0).
$$

取 $d=0$、$A=1$、$\delta=2^{-n}$，其中 $n=18,35,48,53$。每个间隙先取 $\varepsilon=0$，在 H1、H2、H4 对照补零。再只改变二次系数，取 $\varepsilon=\pm\delta/2$，在 H2 与 H4 复算。解析和自动微分各 28 组。配置中的 32 个相位样本用于时程诊断，事件法按连续 Fourier 轨迹求积。

![同一轨迹的升阶误差，左图比较最坏相对误差，右图检查基波反力的符号与大小](figures/short_arc.svg)

图 A 在每个 $n$ 对 H2、H4 及三个二次扰动分别取最大相对误差。两条修复后的曲线几乎重合。图 B 取有符号的反力与参考值之比，1 代表一致。负值意味着反力基波方向颠倒。下表列出 H4、$n=53$ 的结果，单位为 $10^{-25}$。

| $\varepsilon/\delta$ | 70 位参考 | 原解析 | 原自动微分 | 修复后解析 | 修复后自动微分 |
|---:|---:|---:|---:|---:|---:|
| −0.5 | 2.482414 | 2.065982 | −2.453846 | 2.482414 | 2.482414 |
| 0 | 7.021327 | 6.973674 | 0 | 7.021327 | 7.021327 |
| +0.5 | 12.899002 | 11.881366 | 2.453846 | 12.899002 | 12.899002 |

## 2. 分别验算力、接触占比和切线

在本组参数下，$x$ 在 $(0,\pi)$ 单调下降。接触发生在 $|\theta|<\alpha$。令 $c=\cos\alpha$，从 $2\varepsilon c^2+c-(g+\varepsilon)=0$ 得

$$
c=\frac{2(g+\varepsilon)}{1+\sqrt{1+8\varepsilon(g+\varepsilon)}} .
$$

示例将输入的二进制浮点值提升到 70 位十进制精度，用上式求端点，再独立积分。令 $F_0$ 是反力的周期平均，$F_1$ 是第一余弦系数。对振幅求导时固定 $g$ 和 $\varepsilon$。

$$
\begin{aligned}
F_1 &= \frac{2}{\pi}\int_0^\alpha (x(\theta)-g)\cos\theta\,d\theta, &
\partial_d F_0 &= \frac{\alpha}{\pi},\\
\partial_A F_1 &= \frac{\alpha+\sin\alpha\cos\alpha}{\pi},&
\partial_A^2 F_1 &= \frac{2\cos^3\alpha}{\pi(\sin\alpha+2\varepsilon\sin(2\alpha))}.
\end{aligned}
$$

第一导数中边界处的力为零。再求导时端点移动要计入。随着接触半角减小，$F_1$ 随 $\alpha^3$ 衰减，主切线随 $\alpha$ 衰减，曲率却按 $1/\alpha$ 增长。仅靠固定绝对容差，很容易把丢失整个微弱脉冲的解也判为通过。

以下取每一组的 $|y/y_{\mathrm{ref}}-1|$，再按列取最大值。验收阈值为 $10^{-11}$，每个参考值都严格非零。原版使用合并提交 `5266a76`。

| 最高阶次与路径 | 组数 | 反力基波 | 接触占比 | 主切线 | 主曲率 |
|---|---:|---:|---:|---:|---:|
| H1 闭式公式，前后相同 | 8 | 2.20×10⁻¹⁶ | 2.41×10⁻¹⁶ | 2.71×10⁻¹⁶ | 3.49×10⁻¹⁶ |
| H2 原版 | 24 | 1.99 | 0.539 | 0.379 | 0.436 |
| H4 原版 | 24 | 1.99 | 0.539 | 0.318 | 0.314 |
| H2 短弧积分 | 24 | 2.15×10⁻¹⁵ | 2.30×10⁻¹⁵ | 2.26×10⁻¹⁵ | 2.27×10⁻¹⁵ |
| H4 短弧积分 | 24 | 2.15×10⁻¹⁵ | 2.30×10⁻¹⁵ | 2.26×10⁻¹⁵ | 2.27×10⁻¹⁵ |

## 3. 何时可以只找一条短弧

[短弧实现](../nhp/forces/gap_arc.py)适用于 `Gap` 和 `DoubleGap` 的事件积分。对每个限位单独看，令 $R_j=\sqrt{a_j^2+b_j^2}$。要求 $H\ge2$、$R_1>0$，并满足

$$
\sum_{j=2}^H j^2R_j\le R_1/4 .
$$

高阶部分的斜率上界随之不超过 $R_1/8$。驻点只能出现在基波两个极值各自半径 $\arcsin(1/8)$ 的邻域中。每个邻域内基波的二阶导数绝对值至少为 $\sqrt{63/64}\,R_1$，高阶扰动无法使它反号。因而峰和谷各只有一个。若几乎整周都在接触，就从整周的线性投影扣去短暂开离的贡献。负刚度的单侧弹簧按 $k(x-g)>0$ 判定，双侧弹簧先按正负位移各算一侧，再乘总刚度。

计算时在极值处建立局部相位坐标 $u=\theta-\theta_*$。有非零高阶项时，用十进制扩展精度沿单位圆迭代求驻点，直流项和间隙分别传入。若高阶项全为零，就复用单谐波几何判定。令 $p_* = x(\theta_*)-g$，$A_j,B_j$ 为转到局部坐标后的系数。由于 $\sum jB_j=0$，可写为

$$
x(\theta_*+u)-g
=p_* -2\sum_{j=1}^H A_j\sin^2(ju/2)
+\sum_{j=1}^H B_j\,[\sin(ju)-ju].
$$

小量 $\sin z-z$ 用级数计算。以 $\sqrt{2|p_*|/|x''(\theta_*)|}$ 缩放根坐标，两边分别用 Brent 法找交点。仅对 $|p_*|/R_1\le10^{-4}$ 且 $H\sqrt{|p_*|/R_1}\le1$ 的实际短弧使用 16 点 Gauss–Legendre 积分。更宽或多峰的情形沿用原来的通用事件路径。采样法保持原样。

- [解析切线](../nhp/forces/analytic/gap.py)按活动弧积分基函数乘积，二阶方向导数使用两端的位移斜率。
- [自动微分](../nhp/forces/auto/gap.py)将高精度极值作为前向值，保留所有系数和间隙的可微增量，用两次 Newton 校正让端点进入计算图。
- [无矩阵乘积](../nhp/forces/analytic/gap_action.py)先把方向投到 16 个局部节点，再投回保留频带。短弧的存储与工作量随 $H$ 线性增长。普通多弧仍沿用卷积。

## 4. 复算和读表

在项目根目录运行，使用 Python 3.11 或更新版本，绘图需要 Matplotlib，高精度参考需要 mpmath。核心短弧实现只使用已有运行依赖和标准库。

~~~bash
python -m pip install -e ".[demo]" mpmath
python -m demo.gap_short_arc
python -m unittest -v tests.test_gap_short_arc tests.test_gap_first_harmonic tests.test_gap_krylov
~~~

默认输出为 `demo/results/gap_short_arc/short_arc.csv` 和同目录的 `short_arc.svg`。`--output` 可另选输出目录。程序会先保存各行，出现非有限误差或任何相对误差超限时以非零状态退出。

| CSV 列 | 说明 |
|---|---|
| `n`、`ratio`、`H`、`backend` | 间隙指数、$\varepsilon/\delta$、最高阶次及投影后端 |
| `force`、`duty`、`tangent`、`curvature` | 上式四个量，依次是 $F_1$、$\partial_d F_0$、$\partial_A F_1$、$\partial_A^2 F_1$ |
| 同名 `_ref`、`_rel` 列 | 参考值及相对误差。误差按 70 位参考计算，展示的参考列已转为双精度 |

要重建图中的前后对照，可把相同的示例脚本分别指向两个版本。以下命令假定已在独立目录 `../nhp-before` 中准备好 `5266a76` 的源码，当前目录为新版项目根目录。首条命令只在该进程中使用旧包，预期因旧版误差超限退出。确认输出 CSV 后再执行第二条。

~~~bash
python -c "import sys,runpy; from pathlib import Path; p=Path('../nhp-before').resolve(); sys.path.insert(0,str(p)); import nhp; assert Path(nhp.__file__).resolve().parent==p/'nhp'; runpy.run_path('demo/gap_short_arc.py',run_name='__main__')" --output demo/results/before
python -m demo.gap_short_arc --baseline demo/results/before/short_arc.csv
~~~

`--baseline` 会按原顺序核对四个输入标识和四个参考值。省略时只画当前版本。另有[回归测试](../tests/test_gap_short_arc.py)覆盖相位旋转、正反向限位、刚体偏移、精确相切以及 H257 非零末项。

## 5. 计算代价和解释边界

普通接触会先经过一个基波与高阶幅值的筛选。若基波峰值处的位移和斜率已能证明接触较宽，程序跳过高精度驻点迭代。极值判别发生严重相消时，十进制精度从 80 位升到 380 位。超出可分辨范围的情形按相切处理。诊断相位仍用双精度，接近 $2\pi$ 的短弧可能没有两个可分辨的端点。恰好相切处不保证存在二阶导数。

在单线程 CPU 上，固定单通道位移，分别测投影与一个切线乘积。取 $x=\cos\theta-0.04\cos(2\theta)+0.09\sin(2\theta),\ g=0.4$ 和 $x=\cos\theta+0.01\cos(2\theta),\ g=0.994$ 两种常规接触。H4、H33 比较稠密解析、无矩阵和自动微分，H129 比较两条解析路径。自动微分计一次转置乘积。16 组各自的力与乘积在原版和新版逐位一致。

每组预热两次，12 轮交替顺序配对，H129 和自动微分每轮 8 次，其余每轮 24 次。两种常规工况下，新旧耗时之比的各组中位数落在 0.956 至 1.067，波动与部分差值同量级。测试使用 Core Ultra 9 290HX Plus、Python 3.11、NumPy 2.4、SciPy 1.17、PyTorch 2.13。极端擦边时旧版已有明显数值误差，不能据此做等精度加速比较。这些开销不包括全局矩阵、扫频或 GPU 运算。
