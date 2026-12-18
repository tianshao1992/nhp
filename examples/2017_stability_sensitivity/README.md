# 2017 · 稳定性指数的参数灵敏度

Petrov，[GT2017-64023](https://doi.org/10.1115/GT2017-64023) · [期刊版](https://doi.org/10.1115/1.4037708) · [作者稿](https://ndownloader.figshare.com/files/41157728) PDF 第 6–10 页，式 (41)、(42)，图 1–13。仓库根目录运行 `python -m examples.2017_stability_sensitivity.run`。

## 沿同一周期支求导

式 (41) 取 $m=1$、$K=40$、激励 $100\sin(\omega t)$，非线性模型保留 $h=0,\ldots,10$。印刷阻尼 $0.1/\sqrt{40}$ 与图 1 的稳定实部不一致。按 [两组阻尼核查](../2016_periodic_stability/README.md) 的图示推断，采用 $c=0.1\sqrt{40}$。

对参数 $p$，先在固定激励频率求隐式响应导数，再求简单特征值导数。令 $J=R_q$，$Ar=\lambda Br$，$l$ 为左特征向量，则

$$
Jq_p=-R_p,\qquad
D_pJ=R_{qp}+R_{qq}[q_p],\qquad
\lambda_p=\frac{l^H(D_pA-\lambda D_pB)r}{l^HBr}.
$$

忽略 $q_p$ 会丢掉非线性轨道变化。折点附近 $J$ 趋向奇异，重根附近 $l^HBr$ 可趋近零。图沿用论文附近的纵轴范围，CSV 保留超出范围的值。两复根按主值虚部排序，两实根按实部排序，切换处的列号不代表连续模态编号。

## 图 1–2 · 线性基准

用闭式 $\lambda=-\eta\omega_0/2\pm i\omega_0\sqrt{1-\eta^2/4}$ 折回主频带，替代线性算例的 30 阶等价移频。$\omega_0=\sqrt{40}$、$\eta=0.1$。图 2 的实部导数为 $-0.05$ 和 $-3.162278$。CSV 的虚部导数固定在正号解析分支上，另一支取反，折回频带时的跳点不取导数。

![线性模型](results/fig01_02_linear.png)

## 图 3–7 · 立方弹簧

$f_n=k_3x^3$，$k_3=10$。固定 H10 响应，在 H2、H5 和 H10 扰动空间比较刚度导数。另按 $K=\omega_0^2$、$C=\eta\omega_0$ 同时更新 $J$ 和 $B_1$ 的导数。图 6 看实部，图 7 看虚部。作为额外核查，17 rad/s 中支的实部导数为 $\pm0.07743218$。对 $k_3\pm0.001$ 重新求同一支，三支与中心差分的最大复数绝对差为 $4.97\times10^{-10}$ 以内。

![立方弹簧](results/fig03_07_cubic.png)

## 图 8–10 · 间隙

按 $f_n=k_g[x-g]_+$，$k_g=400$、$g=10$，用 nhp 事件积分与 StabilitySolver 求两种参数导数。图示取 4–15 rad/s。原文闭合力写为 $k_gx$，该式在切换时发生力跳变，影响见 [2018 边界核查](../2018_instability_boundary/README.md)。稳定复根的实部固定为 $-c/2$，图 9、10 在这一段接近零。

![间隙](results/fig08_10_gap.png)

## 图 11–13 · 摩擦

取 $N=800$、$k_t=100$、$\mu=0.3$。用周期粘滑切线的解析方向导数研究图 12、13，另存显式内变量返回映射的指数，两种谱的含义见 [2016 摩擦](../2016_periodic_stability/README.md)。本图的导数只针对周期切线近似。

按式 (42) 将 $\mu$ 增至 0.30001，重新求轨道和根。在 10.95 rad/s，解析实部导数为 −11.415865 和 9.256299，前向差分为 −11.415223 和 9.255733。11.65 rad/s 两根接近合并，解析第一根导数 −465.684，差分 −433.374，偏差 32.31，说明原文步长在该点不充分。图 14 起为有限元模型，未提供原始矩阵。

![摩擦](results/fig11_13_friction.png)

[线性](results/fig01_02_linear.csv) · [立方](results/fig03_07_cubic.csv) · [中心差分核查](results/omega17.csv) · [间隙](results/fig08_10_gap.csv) · [摩擦](results/fig11_13_friction.csv) · [计算脚本](run.py)

## 八叶盘叶冠扩展 · 接近折叠时，稳定指标怎样变化

图 8–13 讨论间隙边界附近及恒法压摩擦中的灵敏度。这里在变法压下计算主乘子模对预压的导数，并计入事件时刻移动。

在 3240 Hz 中间支取 60 个正则点，靠近折叠时灵敏度变大。与四阶中心差分重求周期解的最大绝对差小于 3.7×10⁻⁸ /N。两模态法向方程独立于切向运动，此处主导失稳源于法向开闭。

[专题与模型](../shroud/README.md) · [计算脚本](../2016_periodic_stability/shroud.py) · 在仓库根目录运行 `python -m examples.2016_periodic_stability.shroud`，结果保存在本篇 `results/shroud/`。
