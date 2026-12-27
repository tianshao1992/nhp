# 增大刚度时，同一个频率为什么会有三次交点？

[三自由度脚本](../papers/2003_friction_interface/stiffness.py) · [伪弧长截面](../nhp/continuation/section.py) · [静态装配](shroud_installation.md) · [求解器测试](../tests/test_section.py) · [接触测试](../tests/test_shroud_stiffness.py)

**先把频率固定到 106 Hz。** 法向刚度从 0.5 N/µm 开始增加。保持两个接触点的自由过盈为 0.15 和 −0.2 µm。H3 直接在 100 N/µm 以全粘预测启动时，阻尼牛顿找不到下降步。换成沿解支走，在 100 处有周期解，继续走到约 266 时刚度转而下降，之后又在约 115 处向上折回。这段曲线在 192 N/µm 经过三次。增加谐波阶数后，三解区的位置大幅移动。

这是为了区分初值、折点与积分误差设计的独立小系统，沿用叶冠接头算法。三个位移自由度的质量矩阵为单位阵，刚度为 $10^6\operatorname{diag}(1.2,1.5,1.8)$ N/m。阻尼沿用[叶盘脚本](../papers/disk.py)的 Rayleigh 系数。力向量为 $(0.5,0.7,1)^\mathsf T\cos\theta$ N。两个局部变换的三行依次为法向、切向一、切向二。

$$
B_1=\begin{bmatrix}1&0.2&0\\0&1&0\\0&0&1\end{bmatrix},\qquad
B_2=\operatorname{diag}(0.8,1.2,1).
$$

面积份额为 0.4 和 0.6，切向刚度 0.4 N/µm，摩擦系数 0.3。对每个试探刚度重新求装配压力。输出的轴向幅值沿用叶冠的两面平均约定，为第三个位移基幅的一半。每周期耗能包含两个接触点。

## 用哪个变量继续走？

求解 $R(q,\eta)=q+GF(q,\eta)-g(\eta)=0$。$q$ 以 µm 为单位，$\eta=\log(k_n/(1\,\mathrm{N/µm}))$，频率保持不变。用自然对数是为了在多个数量级上保持相似的相对步幅。总量坐标中法向过盈固定，切向零点随装配移动，参数列为

$$
R_\eta=k_n R_{k_n}^{\mathrm{fixed\ origin}}-g_\eta,\qquad
(A_{CC}) N_{\eta,C}=(N_i/k_i)_{i\in C}.
$$

$g_\eta$ 只有切向直流项，为静态切向与法向交叉柔度乘 $N_\eta$。如果直接将刚度作为自变量，求 $dq/d\eta$ 要反解 $R_q$，恰好会在普通折点失效。

令 $z=(q,\eta)$，从已知点沿单位切线 $t$ 预测 $z_0=z+s t$。在垂直于 $t$ 的平面上校正

$$
\begin{bmatrix} R_q & R_\eta\\ t_q^\mathsf T & t_\eta \end{bmatrix}
\Delta z = -\begin{bmatrix}R\\t^\mathsf T(z-z_0)\end{bmatrix}.
$$

直接对增广矩阵用 GMRES，避免单独求逆 $R_q$。收敛后把右端换成 $(0,1)^\mathsf T$，归一化所得向量就是下一步的有向切线。若校正量超过半步或相邻切线内积低于 0.8，减半重试，最多减半八次。实系数残差和截面条件要求不超过 $10^{-10}$。相位延拓也可复用同一个增广求解器。

~~~python
from importlib import import_module

s = import_module("papers.2003_friction_interface.stiffness")
frames, model = s.specimen(harmonics=3)
path = s.StiffnessPath(model, s.OVERLAP)
points = list(path.trace(300, step=0.08))
for label, p in s.stiffness_events(path.linearize, points, [192]):
    row = path.check(frames, p)
    print(label, row["kn"], row["work_uJ"], row["violation_N"])
~~~

查找 $t_\eta=0$ 和 $\eta-\log k_\mathrm{target}=0$ 的符号变化。每次用弦向量定义新截面，重解方程后再评价事件函数。表中点逐一用增量和总量坐标重放接触历史，并用净载荷回代结构方程、核对界面跳量和功。此处增量解由总量解平移后检验，独立初值重求见[装配试验](shroud_installation.md)。

## 一个步长内藏着两个交点

只比较延拓步两端的参数会漏根。例如 $R=x^2-p=0$ 从 $x=-0.05$ 走到 $x\approx0.0505$，两端都满足 $p>0.001$。但在中间，$p$ 先降至零又增大，与 $p=0.001$ 相交两次。

若相邻点的 $t_\eta$ 异号，先求一次折点，随后对折点两侧分别判号、回代。在本例把上段程序改为步长 0.14，目标改为 $265.8$ 和 $114.9365$ N/µm。固定 H3、每弧 64 步的返回映射，不改变原始延拓点。

| 对照 | 265.8 处交点 | 114.9365 处交点 | 额外计算 |
|---|---:|---:|---|
| 只检查原始步的端点 | 1 | 1 | 无 |
| 在两处折点分段 | 3 | 3 | 定位折点并重新校正四个交点 |

六个交点的最大结构平衡残差小于 $7\times10^{-11}$ N。这里的两个离散折点约为 265.90029 和 114.93576。下文连续摩擦的第二折点移到 114.93818，已超过目标 114.9365。因此这四个补回的交点只用于验证**给定离散方程**的解支搜索。

切线的变号还可能来自非光滑切换。例如 $p=0.1|x|$ 在尖角两侧的 $|t_p|$ 约为 0.09950。即使平衡残差接近零，也不能接受为光滑折点。程序会在求根后复核事件残差，超过容差就报未分辨。方程与事件都要按所选容差缩放，默认 $10^{-10}$。每步只处理一个可见折返，步内两次折返仍可能没有端点符号变化。增广线性方程通过残差检查也不证明切向量唯一。

## 两个必须分开加密的量

下面先用返回映射跟踪解支，再对折点和交点使用连续滑移的切线重新定位。H3 至 H15 采用每弧 64 个间隔预测，H31 至 H127 用 256 个，H255 用 512 个。折点按弧长先后排列，刚度单位为 N/µm。交点数只计本次穿过的支路。

| H | 第一个折点 | 第二个折点 | 50 处交点数 | 192 处交点数 | 10000 处耗能 µJ |
|---:|---:|---:|---:|---:|---:|
| 3 | 265.89024 | 114.93818 | 1 | 3 | 0.00317182 |
| 7 | 70.98055 | 42.39867 | 3 | 1 | 0.00081147 |
| 15 | 64.06611 | 35.39777 | 3 | 1 | 0.00048608 |
| 31 | 63.91185 | 35.40568 | 3 | 1 | 0.00027855 |
| 63 | 63.90922 | 35.40572 | 3 | 1 | 0.00018145 |
| 127 | 63.90903 | 35.40574 | 3 | 1 | 0.00012773 |
| 255 | 63.90903 | 35.40574 | 3 | 1 | 0.00011137 |

H31 到 H63 第一个折点只改变约 0.004%。但在更高刚度处，耗能仍改变约 35%。从 H63 到 H127 耗能再减少约 30%。H127 到 H255 第一个折点只改变约 $3.46\times10^{-6}$ N/µm，耗能仍减少约 12.8%。应分别判断折点和耗能的收敛。更高刚度下，受力时间变短，截断的高频项可能主导接触脉冲。

再固定 H3 和 192 N/µm，按弧长顺序比较积分。表中的黏着矛盾是闭合弧两端均要求零切力、但同一黏着偏置无法同时满足时的下界，见[推导](shroud_branch_resolution.md)。

| 交点 | 64 步耗能 µJ | 黏着矛盾 N | 连续积分重求 µJ |
|---|---:|---:|---:|
| 1 | 0.013795 | 0.06434 | 0.013842 |
| 2 | 0.016418 | 0.07294 | 0.016506 |
| 3 | 0.031836 | 0 | 0.031905 |

前两根的离散功偏差都在 1% 内，但遗漏了滑移。增加弧长点数无法修复这个错误。相反，仅加密时间积分也无法跨过刚度折点，或补回被截掉的谐波。

## 复算与限制

~~~bash
python -m unittest tests.test_section tests.test_shroud_stiffness -v
python -m papers.2003_friction_interface.stiffness --harmonics 3 --continuous
python -m papers.2003_friction_interface.stiffness --harmonics 7 --continuous
python -m papers.2003_friction_interface.stiffness --harmonics 15 --continuous
python -m papers.2003_friction_interface.stiffness --harmonics 31 --samples 256 --targets 50 192 10000 --continuous
python -m papers.2003_friction_interface.stiffness --harmonics 63 --samples 256 --targets 50 192 10000 --continuous
python -m papers.2003_friction_interface.stiffness --harmonics 127 --samples 256 --targets 50 192 10000 --continuous
python -m papers.2003_friction_interface.stiffness --harmonics 255 --samples 512 --targets 50 192 10000 --continuous
~~~

结果保存在本篇的 `results/fem/`。带 `_path` 的表记录按弧长排列的离散预测支。其余表记录独立校正的特殊点。在 `--targets 192` 后加 `--stop 300` 才能在 H3 越过两个折点。默认走到最大的目标刚度第一次被跨过。符号变化只能检测被步长分辨的简单穿越，建议减半步长复算。本方法不保证找到孤立支、切触交点或相邻采样之间的多次穿越，也未判定摩擦解的稳定性。
