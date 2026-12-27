# 均匀预载下的最低共振峰，还能再降低吗？

[两点手算与程序对照](methods/20_pressure_peak.ipynb) · [2011 年多参数寻优](../papers/2011_multiparametric_peaks/README.md) · [八叶盘计算](../papers/2011_multiparametric_peaks/pressure.py) · [回归测试](../tests/test_shroud_pressure.py)

原始 H8 网格、H7、EO4 第一共振。把整个接头的均匀预载调至 2.242328 N 后，**只把一部分载荷从内侧转到外侧**，峰高从 6.731872 µm 降到 6.683679 µm。再同时调整平均预载和径向分布，降到 6.682986 µm。相对改善约 0.73%。这一结论针对给定参数化和一条光滑峰支，不能用来保证所有峰或所有叶盘都会下降。

## 总载荷、分布和结构模型

沿用[连续轨迹求峰](shroud_continuous.md)的开源八叶盘，每个接头有法向和两个切向，$k_n=0.22$ N/µm，$k_t=0.10$ N/µm，$\mu=0.30$。面积份额为 $w_i>0$，$\sum_iw_i=1$。定义每个节点对的半径 $r_i$、方向 $d_i$ 与预载参数

$$
\bar r=\sum_i w_i r_i,\qquad d_i=\frac{r_i-\bar r}{\max_j|r_j-\bar r|},\qquad
P_i=P+t d_i,\quad \sum_iw_iP_i=P .
$$

$P$ 和 $t$ 均用 N，$t$ 是分布幅值。正值增大外缘压紧力。第 $i$ 处的物理初始法向力是 $w_iP_i$，不能直接把 $P_i$ 当作该点的力或以 Pa 表示的压强。所有接头重复同一分布，保留 EO4 对称性。

给定已单独平衡的初始压紧状态，压缩为正。位移 $q$ 从静平衡位置量起。接头作用在残差中的增量法向力与切向上限分别为

$$
F_{n,i}=w_i\left([P_i+k_n q_{n,i}]_+-P_i\right),\qquad
\|F_{\tau,i}\|\le w_i\mu[P_i+k_n q_{n,i}]_+.
$$

改变分布时，试算压紧力和减去的参考力必须一起变。两个切向共享同一摩擦圆。只给上限加偏置会错误地改变直流平衡。这里假定静平衡已给定，未由制造公差求出该预载，也未计入应力刚化、初始切向残余应力和接触面磨损。

## 用一次伴随求所有接头的梯度

把所有实 Fourier 系数排成向量，$R=q+GF-q_{\mathrm{free}}=0$。目标 $A$ 是两个叶冠面的面积平均轴向基波幅值。求一次 $R_q^\mathsf T\psi=A_q^\mathsf T$，设 $z=G^\mathsf T\psi$。固定 $q$ 求力的参数偏导后，每点贡献、整体预载与重新分配的导数为

$$
g_i=-z_i^\mathsf T F_{i,P_i},\qquad A_P=\sum_i g_i,\qquad
A_t=\sum_i g_i d_i .
$$

这里 $F$ 已含面积，不能再乘一次 $w_i$。同一均匀预载的最优点可以满足 $\sum_i g_i=0$ 而 $\sum_i g_i d_i\ne0$。不同区域的响应可能相互抵消。对同一分支，峰顶 $A_f=0$，一阶包络导数就是上式。单位为 µm/N。以下调用中的 `by_point=True` 保留每一项的贡献。

~~~python
from dataclasses import replace
from importlib import import_module

study = import_module("papers.2011_multiparametric_peaks.pressure")
frames, sampled, _, hz = study.peaks.prepare(1, 7, 512)
_, area, face = study.sectors(1)
direction = study.radial(face, area)
initial = study.profile(sampled, direction, 2.26, 0)
seed = study.peaks.evaluate(initial, hz)
model = study.history.continuous(replace(initial, preload_offset=None))
uniform = study.history.stationary(model, seed, envelope=True)
top, t, hessian, curvature = study.design(model, uniform, direction)
print(top.hz, top.amplitude, t, top.local["preload"] @ direction)
~~~

## 验证导数时，独立改变直流坐标

为了排除对偏置实现自洽但错误的可能，第二次计算始终使用同一个**均匀预载**力律。把 $C_i=t d_i/k_n$ 与 $B_i=w_i t d_i$ 放在法向直流系数，其他分量为零。作变换

$$
q'=q+C,\qquad F'=F+B,\qquad
q'_{\mathrm{free}}=q_{\mathrm{free}}+C+GB.
$$

此时 $q'+GF'-q'_{\mathrm{free}}=R$，法向压缩与切向极限均相同。对 $t=\pm0.01$ N 分别执行变换，**重新求平衡、重新定位频率峰**后做中心差分。$s$ 为每个网格边的细分数。

| $s$ | 节点对 | 均压最优 $P$ N | 均压峰高 µm | 伴随 $A_t$ | 坐标平移后差分 |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 2.242328 | 6.731872 | −0.303219 | −0.303221 |
| 2 | 49 | 2.266457 | 6.805978 | −0.262840 | −0.262841 |
| 3 | 100 | 2.271681 | 6.822352 | −0.255237 | −0.255238 |
| 5 | 256 | 2.274802 | 6.832211 | −0.251302 | −0.251303 |

在原网格把 $P$ 固定于均匀最优值，进一步改变 $t$。少量外移有益，过量外移则使峰高超过原值。

| $t$ N | −0.1 | 0 | 0.1 | 0.2 | 0.3 | 0.5 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 每次重定位的峰高 µm | 6.767028 | 6.731872 | 6.706339 | 6.690306 | 6.683679 | 6.698380 | 6.894780 |

## 先求驻点，再判断是峰还是谷

在同一局部解支上联立 $A_f=A_P=A_t=0$。未知量步长按 $(1\ \mathrm{Hz},0.01\ \mathrm N,0.03\ \mathrm N)$ 缩放。每次改变参数都重新平衡，求解器的成功标志不能代替三个梯度的数值检查。对驻点附近六个偏移点，使用解析一阶梯度作中心差分估计 Hessian，步长分别为 0.05 Hz、0.001 N 和 0.002 N。先检查交叉偏导的一致性，然后考察 $A_{ff}<0$ 及频率左右两侧的幅值和导数。

令 $p=(P,t)$。由于峰的位置 $f^*(p)$ 在动，对 $A_f=0$ 微分得 $f^*_p=-A_{fp}/A_{ff}$，峰高包络 $B(p)=A(f^*(p),p)$ 的曲率为

$$
B_{pp}=A_{pp}-A_{pf} A_{fp}/A_{ff}.
$$

**固定频率会给出相反的判断。** 原网格 H7 下，$A_{ff}=-0.001837$ µm/Hz²，$A_{PP}=-1.640875$ µm/N²，固定频率时提高或降低预载看起来均有益。允许峰频移动后，$B_{PP}=+2.363980$ µm/N²。两个包络特征值为 0.952256 和 2.364010 µm/N²，支持局部极小。它们来自有限差分，不构成对任意步长和非光滑切换的保证。

| 只改一个量 | 重新定位的频率 Hz | 峰高 µm | 相对中心的变化 nm |
|---|---:|---:|---:|
| $P-0.01$ N | 2779.11294 | 6.683104909 | +0.1192 |
| $P+0.01$ N | 2780.04687 | 6.683102863 | +0.1172 |
| $t-0.01$ N | 2779.55432 | 6.683033303 | +0.0476 |
| $t+0.01$ N | 2779.60785 | 6.683033282 | +0.0476 |

## 重新求最优点，分开看时间与空间误差

| $s$ | $H$ | $P$ N | $t$ N | 峰频 Hz | 峰高 µm | 相对同阶均压最小峰的降幅 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 2.253266 | 0.319308 | 2780.96265 | 6.685281 | 0.713% |
| 1 | 7 | 2.221786 | 0.320733 | 2779.58183 | 6.682986 | 0.726% |
| 1 | 15 | 2.223796 | 0.320563 | 2779.67112 | 6.683279 | 0.724% |
| 2 | 7 | 2.248815 | 0.323013 | 2681.71167 | 6.763371 | 0.626% |
| 3 | 7 | 2.254577 | 0.323281 | 2659.49436 | 6.780954 | 0.607% |
| 5 | 7 | 2.257975 | 0.323362 | 2645.88090 | 6.791447 | 0.597% |

五倍加密时每扇区 128,160 自由度，采用循环约束。H7 的 11,520 个实界面未知量用连续轨迹与切线求解。不同网格上 $t$ 接近，但绝对频率仍随网格改变。原网格 H3 到 H7 的最优平均载荷变化明显大于 H7 到 H15 的变化。最优设计处的曲率很小，不能把表中打印的位数当成实物制造精度。单峰、固定摩擦系数与线性径向分布限制了设计空间。

## 复算

按[有限元算例](../papers/README.md)准备公开网格。第一条算例用 SciPy 也能执行。更细网格可使用 oneMKL PARDISO。计算包括连续接触、局部峰的梯度差分、稀疏场与伴随回代。打开 `--neighbors` 时另解四个相邻峰。计算表保存在 `papers/2011_multiparametric_peaks/results/fem/`。

~~~bash
python -m unittest tests.test_shroud_pressure tests.test_shroud_peaks
python -m papers.2011_multiparametric_peaks.pressure --harmonics 7 --neighbors
python -m papers.2011_multiparametric_peaks.pressure --split 5 --harmonics 7 --solver pardiso
~~~

回归覆盖两点面积不同、独立局部力律、开闭和滑移、恒定柔度扫频、参数差分、参考力、鞍点和无效输入。若只传递一个峰的频率和基波幅值，却重置了相邻扫频点的预载或相位，恒定柔度也能画出假峰。因此后续频响复核必须继承该峰的载荷分布与相位约定。
