# 不看扫频曲线，能找回摩擦接触的三条周期解吗？

在 $10.3$ rad/s，独立求解得到一条全周期接触轨道和两条发生分离的轨道。**三条轨道都在同一条折返主支上。** 仅凭定频有三个解，无法断定存在[孤立环](../../docs/cubic_isola.md)。

本实验把[Petrov 与 Ewins 2003 图 8](../../examples/2003_friction_interface/README.md)的预载补偿模型与 [2017 年稳定性灵敏度方法](../../examples/2017_stability_sensitivity/README.md)结合。下述接触角搜索和数据来自本项目的扩展实验。

![按接触角找到两个分离解，再核对同一折返主支上的三个交点](../../docs/figures/research_branches.png)

## 运行与结果

在仓库根目录安装演示依赖后运行。脚本从方程生成初值，输出写入本目录的 `results/section.png` 和 `results/section.csv`，无需下载结果文件。

```powershell
python -m research.contact_branches.run
python -m unittest discover -s tests -p test_research_contact.py
```

图 A 给出两个分离解的接触角，图 B 在十阶谐波平衡主支上标出三个交点。下表按扫频穿越截面的先后编号。$A_y$ 为法向基频幅值，$\sigma$ 为最大 Floquet 增长率，三条轨道均由法向块主导。

| 交点 | $A_y$ | 分离占比 | $\sigma$（s⁻¹） | $\partial A_y/\partial k_y$ | $\partial\sigma_y/\partial k_y$ |
|---|---:|---:|---:|---:|---:|
| 1 · 稳定 | 6.893069 | 0 | −0.200000 | −0.455580 | 0 |
| 2 · 失稳 | 15.611894 | 36.1376% | +0.094061 | +1.756666 | −0.023138 |
| 3 · 稳定 | 24.175781 | 43.0084% | −0.136454 | −0.156513 | +0.075283 |

同样增大法向刚度，中间支的扰动增长放慢，高幅支的扰动衰减也放慢。该结论仅适用于此处的同支小扰动。

## 将三项周期条件化为一个标量方程

[法向搜索](normal.py)利用单向耦合。取 $N_0=300$，$k_y=40$，$z=y+N_0/k_y$，法向力 $N=k_y[z]_+$。静预载已补偿，所以

$$
\ddot z+0.4\dot z+80z+k_y[z]_+=100\sin(\omega t+\phi)+(80+k_y)N_0/k_y.
$$

1. **全接触。** 若 $100/|80+k_y-\omega^2+0.4i\omega|\le N_0/k_y$，线性法向解成立。切向仍可能滑移。
2. **一次分离。** 设再接触时 $z=0,\dot z=v>0$，先接触 $\alpha/\omega$，再分离 $(2\pi-\alpha)/\omega$。沿用[分段解析流](../../demo/contact_boundary.py)，令周期 $T=2\pi/\omega$。固定接触角后，三项闭合条件对速度和激励正余弦呈仿射关系。

$$
\begin{bmatrix}z(\alpha/\omega)/10\\z(T)/10\\(\dot z(T)-v)/100\end{bmatrix}
=b(\alpha)+B(\alpha)\begin{bmatrix}v/100\\s\\c\end{bmatrix}=0,
\qquad s=\sin\phi,\quad c=\cos\phi.
$$

只需解一个三阶线性系统，再对 $s^2+c^2-1=0$ 用 Brent 法求变号根。检查进出方向和两段的接触侧后，得到接触角 $4.012510$ 和 $3.580819$ rad。将法向波形投影成 Fourier 初值，切向用自由响应初始化。[两自由度校正](run.py)用事件积分和 Newton 恢复摩擦与滑块记忆。

3. **独立核对。** 完成定频求解后才从 $9.95$ 扫到 $11.45$ rad/s。逐一校正交点，比较包含直流、幅值和相位的全部系数。三组最大绝对差小于 $3\times10^{-12}$。十阶法向增长率对分段解析流的最大偏差约 $1.35\times10^{-4}$ s⁻¹。

## 导数与边界

固定 $\omega$，用 $R_q q_{k_y}=-R_{k_y}$ 分别计算手推和自动微分的轨道导数。[含记忆的 Floquet 变分](../../nhp/analysis/contact_stability.py)在两种后端共用解析传播，接收各自的轨道导数。三解的 $\partial\sigma_y/\partial k_y$ 在两后端的最大差小于 $10^{-12}$，与同支中心差分的最大差约 $7.5\times10^{-9}$。差分步长取 $10^{-5}k_y$，同时核对接触事件顺序。

本实验只检查正预载、全接触或每周期一次分离。有限接触角网格可漏掉切根或同一格中的两根。每条法向轨道只使用一个切向初值，尚不能排除额外切向解、双分离或其他孤立分支。
