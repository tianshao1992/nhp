# 2005 · 摩擦阻尼器的一、二阶响应灵敏度

E. P. Petrov, [Sensitivity Analysis of Nonlinear Forced Response for Bladed Discs With Friction Contact Interfaces](https://doi.org/10.1115/GT2005-68935)。

**图 1、2 采用原文单自由度振子。** 图 3–6 的 162,708 自由度扇区涉及接触节点、激励、响应测点和不确定参数范围，缺少工业模型输入，未复算。下列对照值来自正文，未用图片像素拟合。

## 式 (53) 与图 1、2

$$
\ddot x+0.4\dot x+40x+f_t=100\sin\theta,\quad
\theta=\omega t,\quad k_t=30,\quad \mu=0.3.
$$

黏着阶段 $df_t=k_t\,dx$，滑移阶段 $f_t=\pm\mu N$，分离阶段 $f_t=0$。图 1 用 $N=300$，图 2 用 $N=[300+3200\sin\theta]_+$。事件积分按分离、黏着和滑移区间分别投影。保留 $h=0,\dots,10$。每个频率点取 $\gamma=\max_\theta x(\theta)$，先在 512 点上定位，再对 $x_\theta=0$ 细化峰相位。

| 对照量 | 原文 rad/s | 本次 rad/s | 说明 |
|---|---:|---:|---|
| 图 1 滑移起止 | 约 6–10.2 | 6.062590–10.153079 | 全黏解满足 $k_t A=\mu N$ 的两根 |
| 图 1 摩擦系数灵敏度变号 | 7.3 | 7.298296 | 隐式导数为零 |
| 图 1 主峰 | — | 6.987205 | $\gamma=8.746899$ |
| 图 2 同相输入 | 约 7.5 | **7.986917** | $\gamma=7.558663$，存在差异 |
| 图 2 额外相位试验 | — | 7.500547 | 将法向载荷单独提前 $90^\circ$ 后 $\gamma=38.664741$ |

**图 2 尚未按原式重合。** 额外相位试验只用于辨别相对相位的影响。仅凭峰频接近，无法认定论文采用了这个相位。三列幅值和灵敏度共用各自的物理输入，保留差异。

![图1和图2的位移及三种参数导数](results/figures_1_2.png)

## 灵敏度计算

对 $R(Q,\omega,p)=0$ 定频隐式求导。$J=R_Q$，$p$ 依次为 $\mu,N_0,k_t$。

$$
JQ_p=-R_p,\qquad JQ_{pp}=-(R_{pp}+2R_{Qp}Q_p+R_{QQ}[Q_p,Q_p]).
$$

在孤立最大值相位 $\theta_*$ 上，$\gamma_p=x_p$，$\gamma_{pp}=x_{pp}-x_{\theta p}^2/x_{\theta\theta}$。第二项来自峰相位的移动。在接触事件拓扑变化或多个波峰并列时，经典二阶导数可能不存在。式 (31) 的归一化选取 $\gamma_0=\gamma(\omega)$。

$$
S_1=p\gamma_p/\gamma_0,\qquad S_2=p^2\gamma_{pp}/(100\gamma_0).
$$

~~~python
from nhp.analysis.sensitivity import SensitivitySolver

s = SensitivitySolver(problem)
qp, qpp = s.solve2(problem.scalar(omega), q, ("mu", "mu"))
first = s.sen1_cal(q, qp, absolute=False)[0]
second = s.sen2_cal(q, qp, qpp, absolute=False)[0]
~~~

从仓库根目录运行 `python -m papers.2005_response_sensitivity.run`。[脚本](run.py) 在六个频率上，用两档相对步长独立改变参数并重求平衡。相对步长 0.001 下，三种工况的 $S_1,S_2$ 与中心差分的最大绝对差分别约为 $1.08\times10^{-4}$ 和 $1.05\times10^{-4}$。

[完整曲线](results/profiles.csv) · [峰值](results/peaks.csv) · [正文数值对照](results/comparison.csv) · [108 组差分核验](results/resolves.csv)

## 八叶盘叶冠扩展 · 哪个参数最影响定频振幅

图 3–6 展示法载与刚度灵敏度随频率的变化。本例在固定频率对预压、摩擦系数及两向刚度求隐式导数。

1.3 N 下取 101 个频点，每 5 点独立扰动并复解。圆点为中心差分，曲线为归一化的解析结果。峰附近预压和摩擦系数的影响明显，不能据此把两者在分离工况下等同。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2005_response_sensitivity.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
