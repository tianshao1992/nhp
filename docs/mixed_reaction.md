# 位移一模一样，为什么有限元回代有时会失败？

[三自由度刚度扫描](shroud_stiffness.md) · [无摩擦时域验证](normal_shooting.md) · [矩阵自由校正](../nhp/harmonic/distributed.py) · [对照脚本](../papers/2003_friction_interface/mixed.py) · [回归测试](../tests/test_shroud_stiffness.py)

在 106 Hz、两接触点、$k_n=10^9$ N/µm、H7 算例中，同一位移下两组接触力只差约 $2.1\times10^{-12}$ N。将它们分别送进结构方程，恢复位移，再按接触律求力，最大反力差却分别为 $2.08\times10^{-6}$ 和 $7.89\times10^{-11}$ N。后一种满足回代要求。关键在于力和位移的舍入误差如何传递。

## 保留牛顿步同时给出的两种增量

在固定刚度下，令 $q$ 为接触位移的实 Fourier 系数，$f$ 为已按面积加权的接触反力，$G$ 为界面柔度，$g$ 为自由响应和安装偏置。两个条件是

$$
q+G f-g=0,\qquad f-F(q)=0.
$$

从 $f=F(q)$ 出发，令 $D=F_q$。线性化得到

$$
\begin{bmatrix}I&G\\-D&I\end{bmatrix}
\begin{bmatrix}\Delta q\\\Delta f\end{bmatrix}
=-\begin{bmatrix}q+GF(q)-g\\0\end{bmatrix}.
$$

消元后仍是原来的位移方程 $(I+GD)\Delta q=-(q+GF(q)-g)$。校正后两种传力方式共享 $q_+=q+\Delta q$。

| 传力方式 | 送进结构方程的反力 | 可能的误差 |
|---|---|---|
| 重算接触力 | $F(q_+)$ | 对位移舍入误差敏感，再经柔度和接触律放大 |
| 保留混合校正 | $f_+=F(q)+D\Delta q$ | 正则段上有二阶线性化余项，离解较远时不能直接使用 |

设 $\epsilon=f_+-F(q_+)$，若混合校正已满足结构相容，重算力的回代位移约为 $q_++G\epsilon$。再用接触律重放的力差一阶项约为 $DG\epsilon$。高刚度使这个量远大于最初的力差。保留混合校正的代价是多一次雅可比向量积、存储一个反力向量并独立重放。没有增加结构方程规模。

~~~python
# eq 为 JenkinsBalance，q 为接近平衡的实 Fourier 系数
orbit, force_error = eq.mixed_step(q, displacement_tol=1e-9, force_tol=1e-8)
# orbit.reaction 传给结构回代，force_error 核查 F(q_new) 与它的最大差
~~~

### 三道独立检查

1. 校正步和 $q_++Gf_+-g$ 都须小于位移容差，混合力与独立重算的力差须小于力容差。大步、不规则接触切线或奇异固定参数方程会失败。折点附近先用增广截面。
2. 两种反力都通过同一个有限元回代程序。独立检查各阶净载荷、位移跳量、力律重放、功平衡和接触历史闭合。下表报告最大反力差，当前判据为 $10^{-7}$ N。
3. 闭合弧两端的切力必须为零。若两个端点排斥同一个粘着偏置，程序将无滑移记录标为 `false_stick`。仍需单独检查谐波截断和时间积分。

## 实测与复算

在[刚度试验](shroud_stiffness.md)中固定 H7，先用每弧 128 步返回映射得到预测支，再用相对容差 $10^{-13}$ 的连续积分重求截面。下列数值为同一次运行中的两种传力方式。浮点末位、求解器版本和弧长步长会影响误差，尤其是在阈值附近。

| $k_n$ N/µm | 重算接触力，N | 保留混合校正，N | 接头耗能 µJ |
|---:|---:|---:|---:|
| $10^6$ | 1.40e−9 | 约 3e−12 | 3.7661e−5 |
| $10^7$ | 6.88e−9 | 1.40e−12 | 8.1137e−6 |
| $10^8$ | 8.85e−8 | 2.70e−12 | 1.7480e−6 |
| $10^9$ | 2.08e−6 | 7.89e−11 | 3.7660e−7 |
| $10^{10}$ | 1.98e−4 | 3.94e−10 | 8.1137e−8 |

~~~bash
python -m unittest tests.test_distributed_balance tests.test_shroud_stiffness -v
python -m papers.2003_friction_interface.mixed --harmonics 7 --targets 1e4 1e5 1e6 1e7 1e8 1e9 1e10
python -m papers.2003_friction_interface.mixed --harmonics 3 --targets 1e8 1e9 1e10 --extend-from 1e8
~~~

在原预测路径上，H3 和 H15 达到 $10^{10}$ 前会因截面残差超限而中止，表中保留 `unresolved`。第三条命令从 $10^8$ 之后改用连续解逐步增加对数刚度，每一步都通过混合反力与全场复核。本机 H3、H7 和 H15 均走到 $10^{10}$。这个选项只适合已经越过折点的正则支。最大对数步长默认 0.25，可用 `--step 0.125` 复查。计算结果写到本篇 `results/fem/mixed_*.csv`。

**这里的极限是离散方程对浮点误差的耐受能力。** $10^{10}$ 下 H3、H7、H15 的每周期耗能分别约为 $3.25\times10^{-7}$、$8.11\times10^{-8}$、$4.82\times10^{-8}$ µJ。这个差异足以排除对真实碰撞耗能已经收敛的判断。
