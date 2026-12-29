# H96 和 H97 可以往返，为什么耗能还差 13%？

[相邻阶求解](../research/mistuning/impeller_transfer.py) · [闭式参照和拒收测试](../tests/test_impeller_transfer.py) · [H97 独立截面](impeller_h97.md) · [静力与谐波场](impeller_stiffness.md)

## 一个容易误判的终点

TD-13 的假想摩擦支座在 2963 Hz、零预压、法向刚度 $5\times10^6$ N/µm 时，H96 可以从低刚度依次到达全部 25 个目标。相同初始化策略在 H97 只到达 23 个。沿另一条局部刚度路径却能找到 H97 最后一个目标。现在固定刚度、频率、首扇区 1 g 附加质量和原载荷，试着在两个截断系统之间往返。这里验证的是两种有限维离散解的关系，模型没有解除叶冠原有的绑定约束。

| 截断 | 每周期事件数 | 轴向基频幅值 (µm) | 法向峰值 (N) | 接触耗能 (µJ) | 带外增量力 RMS 占比 |
|---|---:|---:|---:|---:|---:|
| H96 | 30 | 0.72360973 | 38.560564 | 0.07765892 | 30.2009% |
| H97 | 42 | 0.72085040 | 38.203903 | 0.08751714 | 30.1446% |

以 H96 为分母，轴向基频幅值降低约 0.38%，峰值降低约 0.92%，接触耗能增加约 12.69%。尖锐的压力脉冲改变开闭、粘滑时刻，耗能对这些时刻很敏感。近三成的力均方根仍在截断带外。小幅值变化不能替代耗能收敛检查。表中的 H96 是独立重解的 H96，带外力从第 97 次谐波算起。

![最高一阶柔度从零到全量，耗能和事件数双向跟踪](figures/impeller_transfer.svg)

图中每个标记对应一个被接受的状态，连线用于辨认行进顺序。横轴在 $0\le\lambda\le 0.001$ 内线性，其后取对数。图中从 H96 出发，到达 H97 后返回。下表另列从 H97 独立出发的计算。

## 怎样连续加入一阶？

令 $q$ 为切向与法向位移的复振幅，$r=F(q)$ 为事件积分得到的接触反力。每个正频率写作 $a-ib$，实际时间量为 $a\cos(h\theta)+b\sin(h\theta)$。直流只含实数。双通道下有 $2+4H$ 个独立实系数。代码统一打包为 $4(H+1)$ 个数，直流两项虚部固定为零。位移使用 µm，力使用 N，物理柔度以 m/N 存储，投影到端口时乘 $10^6$。

要求新增阶没有直接外激励。在同一 H 阶向量内只将最后一个力到运动的柔度块乘以 $\lambda\in[0,1]$。设 $G_\lambda$ 已换成 µm/N，$g$ 是自由运动，沿光滑段有

$$
R=q+G_\lambda F(q)-g=0,\qquad
(I+G_\lambda DF)q_\lambda=-\frac{\partial G_\lambda}{\partial\lambda}F(q).
$$

在 $\lambda=0$，最高阶位移为零，**最高阶力仍参与投影和导数**。右端必须取未缩放的最后一块柔度，不能用缩放结果除以零。此时再剔除最高阶，独立求解低阶系统并核对保留的系数和开闭历史。$\lambda=1$ 恢复完整的高阶系统。中间值是用于联接两个截断的数学参数，不能把其位移场用于原结构的整场平衡结论。

### 只改变 Newton 初值

预测值 $\widehat q=q+q_\lambda\Delta\lambda$。两条路径分别从旧解和预测值启动相同的局部校正器，均计算同一相对校正量

$$
\rho=\frac{\lVert q_\mathrm{new}-\widehat q\rVert_2}{\max(\lVert q_\lambda\Delta\lambda\rVert_2,10^{-8}\ \mathrm{µm})}.
$$

$\rho>0.5$ 或原方程校验失败时拒收，保留上个已验状态并将实际尝试步长减半。首个升阶步长 0.005，降阶从 0.25 开始。最小步长 $10^{-8}$，每程最多 300 次尝试。两个初值方案均使用切线来控制步长，故比较只涉及初值。直接删去 H97 以及用 8 个等距步或 24 个四次幂步逐级降低柔度的前期试验均未能在此刚度返回 H96。这些对照同时改变了步长策略，不能据此把成功归因于初值预测。

| 独立起点 | Newton 初值 | 接受状态数 | 拒绝次数 | 返回位移最大差 (µm) | 返回反力最大差 (N) |
|---|---|---:|---:|---:|---:|
| H96 | 上一步 | 72 | 18 | $1.20\times10^{-10}$ | $1.27\times10^{-9}$ |
| H96 | 切线预测 | 70 | 16 | $7.34\times10^{-10}$ | $6.96\times10^{-9}$ |
| H97 | 上一步 | 72 | 18 | $7.61\times10^{-11}$ | $1.23\times10^{-9}$ |
| H97 | 切线预测 | 70 | 16 | $1.01\times10^{-10}$ | $1.20\times10^{-9}$ |

计数含两程的起点。每点位移平衡缺陷不超过 $10^{-9}$ µm，反力重算差不超过 $10^{-8}$ N。往返终点另要求位移和反力的最大差分别不超过 $10^{-7}$ µm 和 $10^{-6}$ N，切换相位差不超过 $10^{-6}$ rad，分段相对时长差不超过 $10^{-3}$。两种初值均返回原根。预测在这组输入减少两次拒收，未表现出一致的精度优势。表中的次数不等同耗时。

## 可独立验算的小模型

令法向位移为 $-1+1.4\cos\theta+b\cos2\theta$ µm，只有 H2 的法向柔度非零，取 0.3 µm/N，压力为正部的两倍。接触边界 $\phi$ 是该位移在 $(0,\pi)$ 的零点。对接触段直接积分得

$$
F_2(b)=\frac{2}{\pi}\left[-\sin(2\phi)+1.4\left(\sin\phi+\frac{\sin3\phi}{3}\right)+b\left(\phi+\frac{\sin4\phi}{4}\right)\right].
$$

用一元求根独立求 $b+0.3\lambda F_2(b)=0$。测试在两个方向逐步核对这个解、切线差分、直流约束和未缩放的 H2 反力，另有预算耗尽和拒收后恢复的反例。

## 复算

先准备和 [H97](impeller_h97.md) 一致的 98 个线性柔度场，使用新的 CSV 文件名。脚本从低刚度重建非线性起点。每条命令的表记录所有尝试，空白量表示未定义。只有退出成功且打印返回系数差才算完成往返。

~~~bash
python -m unittest tests.test_impeller_transfer
python -m research.mistuning.impeller_transfer research/mistuning/results/fields97 --start lower --no-predict --csv lower_previous.csv
python -m research.mistuning.impeller_transfer research/mistuning/results/fields97 --start lower --csv lower_tangent.csv
python -m research.mistuning.impeller_transfer research/mistuning/results/fields97 --start upper --no-predict --csv upper_previous.csv
python -m research.mistuning.impeller_transfer research/mistuning/results/fields97 --start upper --csv upper_tangent.csv
~~~

该延拓不能证明根的唯一性、物理稳定性或截断收敛。不同刚度下可能发生折返，单调参数追踪可在两侧都存在有限阶根时失败。遇到这种情况，应单独保留失败路径和从另一侧得到的解。
