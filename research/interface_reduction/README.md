# 两处硬接头共用节点，匹配参考柔度后能否找准共振峰？

**同一参考点可以给出相同的位移和反力，却给出不同的频率导数。** 在下面的 16 质量模型中，匹配 6 Hz 的柔度后，峰频仍偏高 2.546 mHz。再匹配柔度斜率，偏差降到 0.099 mHz。两种方法都只在一个参考频率上求全阶柔度。

[局部凝聚与求导](interface.py) · [运行与绘图](run.py) · [回归测试](../../tests/test_research_interface.py) · [有限元扩展计划](../../docs/fem_plan.md)

![五模态模型的峰和导数误差随柔度修正的变化](../../docs/figures/research_interface.png)

## 如何复核

在仓库根目录安装 `python -m pip install -e ".[demo]"` 后运行。

```bash
python -m research.interface_reduction.run
python -m unittest discover -s tests -p test_research_interface.py
```

本目录的 `results/` 下会生成 `peaks.csv`、`response.csv` 和 `figure.png`。左图的圆点是直接校正的峰，右图按频率比较复位移导数误差。CSV 的相对误差为比值，图中换算为百分数。

## 1　只保留两个反力未知量

沿用 [2010 年方法验证的教学质量链](../../examples/2010_reduced_frf/README.md)，在第 16 块施加 1 N 谐波力。增加第二处接头，使第 12 块同时承受两根弹簧的反力。用 $e_j$ 表示第 $j$ 个单位列，频率 $f$ 以 Hz 计。

$$
p=e_{16},\quad B=\begin{bmatrix}(e_4-e_{12})^\top\\(e_{12}-e_8)^\top\end{bmatrix},
\quad L=\operatorname{diag}(10^{-8},10^{-7})\ \mathrm{m/N}.
$$

$L$ 存放两根弹簧刚度的倒数。相对位移 $Bx$ 对应内力 $B^\top T$。全阶基准用 16 个位移和 2 个反力联立求解，避免直接装配大罚刚度。

$$
Z=(1+0.006i)K+i2\pi f C-(2\pi f)^2 M,\qquad
\begin{bmatrix}Z&B^\top\\B&-L\end{bmatrix}
\begin{bmatrix}x\\T\end{bmatrix}=\begin{bmatrix}p\\0\end{bmatrix}.
$$

按 [Petrov 2004](https://doi.org/10.1115/GT2004-53891) 的界面凝聚思路，取 $P=[p,B^\top]$，只解 $ZX=P$ 的三个右端。将 $H=P^\top X$ 按末端和接头分块，得到

$$
(H_{BB}+L)T=H_{Bp},\qquad u=p^\top x=H_{pp}-H_{pB}T .
$$

## 2　匹配柔度，或再匹配斜率

取前五个自由界面模态组成 $V$，用 $V^\top ZV,V^\top P$ 构造 $H_r$。在 $f_0=6$ Hz 定义截断余项 $E=H-H_r$。[Petrov 2010](https://doi.org/10.1115/GT2010-23295) 式 (7)–(10) 的常数修正为 $\widehat H=H_r(f)+E(f_0)$。这里另试一项局部 Taylor 扩展

$$
\widetilde H=H_r(f)+E(f_0)+(f-f_0)E'(f_0),\qquad
H'=-X^\top Z'X,\qquad Z'=i2\pi C-8\pi^2 fM .
$$

撇号表示对 Hz 求导。上式利用 $Z^\top=Z$，采用普通转置，可直接复用 $X$。把 $H$ 换成各自的近似，继续求

$$
(H_{BB}+L)T'=H'_{Bp}-H'_{BB}T,\qquad
u'=H'_{pp}-H'_{pB}T-H_{pB}T'.
$$

借用 [Petrov 2006](https://doi.org/10.1115/GT2006-90147) 的驻值条件，在 6.0–6.8 Hz 内用 Brent 法求 $\operatorname{Re}(\bar u\,u')=0$，再检查两侧位移幅值均下降。这里使用复共轭，因为目标量是 $|u|^2/2$。

## 3　实算与边界

| 方法 | 峰频 Hz | 峰值 mm | 峰频偏差 mHz | 6 Hz 的复位移导数相对误差 |
|---|---:|---:|---:|---:|
| 全阶联立 | 6.34405539 | 35.87056 | 0 | 基准 |
| 五模态截断 | 6.63791061 | 39.08695 | +293.855 | 66.576% |
| 匹配柔度 | 6.34660104 | 35.95237 | +2.546 | 0.560% |
| 匹配柔度和斜率 | 6.34415438 | 35.87428 | +0.099 | $<10^{-10}$% |

独立检查包括全阶联立与凝聚结果、两根弹簧反力及末端位移的解析导数与中心差分，以及把参考点改为 6.1 Hz 后的匹配。321 个绘图频点中，常数修正与斜率修正的最大复位移导数相对误差分别为 26.80% 和 1.04%。参考点精度不能代表整个频带。

本实验使用全粘线性弹簧和自设质量链。双接头和斜率修正属于本项目探索，未使用工程叶盘数据，也未验证滑移、分离或多谐波下的峰值精度。扩展到第 $h$ 阶谐波时，需覆盖 $hf$ 所在频带，且 $dH(hf)/df=hH'(hf)$。
