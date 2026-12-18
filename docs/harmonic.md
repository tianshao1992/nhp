# Newton 收敛后，谐波阶次够了吗？

[示例代码](../demo/harmonic_methods.py)固定激振频率，分别检查采样、导数和 Fourier 截断。在仓库根目录运行，只打印结果。无需有限元网格或绘图库。

```bash
python -B -m demo.harmonic_methods
```

$$
\ddot x+0.2\dot x+10x+f(x)=2\sin(\omega t),\qquad
\omega=2,\qquad f(x)=2x^3.
$$

## 1　同阶换采样点数 / Aliasing

令 $\theta=\omega t$，取 $x_H=a_0+\sum_{h=1}^H(a_h\cos h\theta+b_h\sin h\theta)$。
`TimeCollocation` 用 $N_t=2H+1$ 个等距相位的位移 $X$ 作未知量。若 $D$ 是相位微分矩阵，配点方程为

$$
\omega^2D^2X+0.2\omega DX+10X+2X^{\circ 3}=2\sin\theta .
$$

`to_fourier` 将配点解转成 $q=[a_0,0,a_1,b_1,\ldots,a_H,b_H]$。下表为它与同阶 `HarmonicBalance` 解之差的二范数，包含直流与相位。两列只改变 HB 的采样点数。

| $H$ | $N_t$ | 配点与 $N_t$ 点 HB | 配点与 64 点 HB |
|---:|---:|---:|---:|
| 1 | 3 | 5.56e-17 | 3.20e-4 |
| 2 | 5 | 1.12e-16 | 2.96e-3 |
| 3 | 7 | 1.35e-16 | 1.82e-5 |
| 5 | 11 | 3.28e-16 | 7.41e-9 |

**为什么升到二阶，差异反而变大？** 采样后 $e^{i(m+N_t)\theta_j}=e^{im\theta_j}$。三次谐波在 3 点上折回直流，在 5 点上折回 $-2$ 阶，污染了不同的响应分量。两种离散方程使用同样少的点时，可以精确吻合并共享混叠误差。

对这个立方力，$x_H^3$ 最高为 $3H$ 阶。若只需投影回 $0,\ldots,H$，取 $N_t>4H$ 足以让混叠避开保留频带。因此 64 点可作这里的**同阶投影参考**，仍需检验 $H$。

## 2　同一状态换导数 / Jacobian check

令 $B$ 从系数重构位移，$P$ 从样本提取保留阶次，$A$ 是线性动刚度。`derivatives="analytic"` 显式组装切线，`"ad"` 用 PyTorch 对投影后的力求导。

$$
R=Aq+P[2(Bq)^{\circ 3}]-F,\qquad
J=A+P\,\mathrm{diag}\big(6(Bq)^{\circ 2}\big)B .
$$

脚本分别求解，再在相同的 $q$ 上比较 $J$。上述四个阶次、64 点、CPU 双精度下，系数差的二范数均小于 $10^{-16}$，切线逐元素最大绝对差小于 $2\times10^{-15}$。末位随平台变化。导数一致只说明两种实现对该离散问题给出一致结果。

## 3　固定采样再增阶 / Order refinement

`AdaptiveHB` 逐阶给旧解补零后做 Newton 校正。`residual` 衡量本阶平衡，`change` 比较本阶 $H$ 与参考阶 $h$ 的完整系数。

$$
H-h\ge2,\qquad
\underbrace{\|q_H-\mathrm{pad}(q_h)\|_2}_{\mathrm{change}}
\le \mathrm{atol}+\mathrm{rtol}\max(\|q_H\|_2,\|q_h\|_2).
$$

本例 `rtol=1e-4`、`atol=0`。立方振子的半波反对称解不含偶次谐波，$1\to2$ 变化为零仍不能停。$1\to3$ 变化 $6.62\times10^{-4}$，超过阈值 $3.24\times10^{-5}$。$3\to5$ 降至 $1.17\times10^{-6}$，通过检查。

## 4　换成单侧间隙 / Event integration

保持线性系统与外力不变，将立方力替换为 `Gap((0,), g=0.1, k=1, integration="event")`。即使位移只保留有限阶，交替接触与分离产生的力 $k\max(x_H-g,0)$ 通常仍有无限多阶谐波。此时 $N_t>4H$ 的立方力结论不再适用。事件积分先求 $x_H(\theta)=g$ 的交点，再按闭合区间 $I$ 计算复 Fourier 系数

$$
\widehat f_h=\frac{k}{2\pi}\sum_I\int_I(x_H(\theta)-g)e^{-ih\theta}\,d\theta,\qquad I:\ x_H>g .
$$

本例 $H=5$ 的缩放残差仅 $2.22\times10^{-16}$，但跨阶变化 $9.75\times10^{-5}$ 仍超过阈值 $3.17\times10^{-5}$。升至 $H=7$ 后变化降为 $2.67\times10^{-5}$，才通过。

`TimeCollocation` 目前适合定频、无记忆的采样力。事件积分、带历史的摩擦和延拓使用 `HarmonicBalance`。擦边接触时 $\partial_\theta x_H$ 可能为零，事件相位导数可能奇异。通过跨阶检查仅说明这一频点的两组截断解相近，无法保证更高阶、其他频点或其他解支的精度。
