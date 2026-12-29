# 极硬接触，怎样从上一步预测下一步？

[刚度路径](../research/mistuning/impeller_stiffness.py) · [一次牛顿预测](../nhp/harmonic/receptance.py) · [13 扇区叶轮与支座](impeller_joint.md) · [力坐标校正](reaction_refinement.md) · [回归测试](../tests/test_impeller_stiffness.py)

在 1,474,005 自由度的 TD‑13 叶轮上，只增加假想斜支座的法向刚度。对同一预载和 2963 Hz 激励，刚度从 5 提高到 $5\times10^6$ N/μm。H95、4 N 下，直接沿用上一步位移并在失败时二分，只完成前 23 个目标点。**先缩放法向位移，再预测一次，25 个目标点全部通过。** 但最高刚度下，即使 H95 也有约 27.5% 的反力均方根位于截断带外。两种收敛要分别报告。

## 1　上一步的位移为什么有时很差？

法向试算力 $N^*=p+k d_n$。在刚度 $k_a$ 已解得 $d_a$，切换到 $k_b$ 后直接沿用位移，会将试算力改动 $(k_b-k_a)d_{a,n}$。短时冲击、开离和摩擦极限都由这个力决定。取

$$
 d_t^*=d_{a,t},\qquad d_n^*=\frac{k_a}{k_b}d_{a,n}.
$$

所有法向谐波和直流都乘相同系数。若仅 $k$ 变化，整个周期的 $N^*$ 不变，开离区间和摩擦上限仍与原来相同。此时位移一般不平衡。令 $G$ 为端口柔度、$g$ 为自由响应，$F_b$ 是新刚度下的增量反力。在实 Fourier 坐标求一次

$$
 R(d)=d+GF_b(d)-g,\quad
 (I+GF'_b(d^*))s=-R(d^*),\quad d_{\mathrm{init}}=d^*+s .
$$

`nhp.harmonic.newton_seed` 只返回这一次预测。随后用同一事件力和解析切线完成全阶次局部 LM 校正。切线奇异、试算失败或事件核验失败时，先用上一接受点在相同刚度重试，仍失败才在对数刚度坐标二分。二分下限是 $1/64$ 个十倍区间，目标步长为 $1/4$。拒绝点不更新下一步的初值。切向刚度、预压或摩擦系数也变化时，上面的等式不再保证接触历史相同。

| `--mode` | 初值和失败处理 | 适用目的 |
|---|---|---|
| `direct` | 每点从无支座运动独立开始，保留失败并继续 | 检查路径依赖 |
| `fixed` | 沿用上一解，失败停止 | 暴露过大的固定步长 |
| `adaptive` | 上一解加对数二分 | 默认对照 |
| `predict` | 保持法向试算力、一步牛顿、回退和二分 | 大刚度、开离或滑移 |
| `stick` | 解析全粘允许条件满足时用直流与基波解，否则用自适应路径 | 可全粘且采用中点记忆约定 |

例如 H15、10 N 下，普通二分为完成 25 个点共尝试 71 次，拒绝 23 次。全粘初值尝试 25 次，均通过。四轮总耗时的中位数约 42.44 和 0.137 s，指定点位移相对差小于 $7\times10^{-15}$。不能把全粘条件外推到开离工况。只有牛顿预测、不在同一刚度重试时，H31、63、79 的 4 N 路径分别只完成 17、23、22 个目标点。保留回退后都完成 25 个。

## 2　等工作量计时

4 N，预先准备每阶线性场。共享 Ryzen 9 5900X 单线程，双精度，每个阶次每种方法先跑一遍，再交替顺序四对。计入预测、所有拒绝尝试和接受点的局部求解。排除场准备、额外的力坐标校正、时域回放以及验证。每组都在 25 个指定点比较，未要求中间细分点一致。

| 阶次 | 自适应，最短 / 中位 / 最长 s | 预测并回退，最短 / 中位 / 最长 s | 中位时间比 |
|---|---:|---:|---:|
| H23 | 7.46 / 7.54 / 7.64 | 2.15 / 2.27 / 2.41 | 3.33 |
| H31 | 23.79 / 24.23 / 24.91 | 7.54 / 7.75 / 8.16 | 3.13 |
| H47 | 71.88 / 72.15 / 76.02 | 6.85 / 6.90 / 7.41 | 10.46 |

三组中局部复位移、反力系数的最大绝对差分别不超过 $7.06\times10^{-11}$ μm 和 $1.20\times10^{-9}$ N。事件顺序相同，最大切换相位差小于 $10^{-9}$ rad。H95 在两种方法下完成点数不同，不报加速倍数。共享机器负载、步长和接触切换都会影响计时。

## 3　过了位移判据，还要把力送回整环

验收分三步。首先要求端口位移方程无穷范数不超过 $10^{-9}$ μm。然后可选在力坐标求 $r-F(g-Gr)=0$，要求局部力差小于等于 $10^{-8}$ N，限制位移、反力和事件变化。最后恢复每个谐波的有限元位移，在恢复的接头运动上独立投影。相对组合载荷和相对压力载荷的平衡残差都不超过 $10^{-6}$，功差相对值不超过 $10^{-5}$，最大力系数差不超过 $10^{-5}$ N，并检查事件次序和时长。

| 极限刚度，4 N | 全场回代力差，原解 N | 力坐标校正后 N |
|---|---:|---:|
| H23 | 1.09e−5 | 6.92e−10 |
| H47 | 4.64e−5 | 8.91e−10 |
| H63 | 3.13e−5 | 8.15e−10 |

对 H23，在同一位移上单独比较自动微分与手推路径，反力差仅 $7.11\times10^{-11}$ N。结构回代后，位移改变约 $1.55\times10^{-11}$ μm，却足以使力差超限。将位移容差硬压到 $10^{-12}$ μm 的试验停在数值精度附近。此处的主因是回代误差放大，改进积分本身无法去掉。

## 4　再看谐波截断和多解

独立按阶求解，4 N，最高刚度。直流及前 H 阶投影记为 $P_H$。沿本次求出的位移重新计算完整事件力，比较

$$
 \rho_H=\frac{\|(I-P_H)F(d_H)\|_{\mathrm{RMS}}}{\|F(d_H)\|_{\mathrm{RMS}}} .
$$

分母使用增量反力，包含直流。分子来自事件分段的均方积分，另用均匀时域滑块复核。它反映当前运动的力谱，不能直接作为未知真解的误差估计。下表按刚度递增，从 5 开始。H15–79 用 `adaptive`，H95 用 `predict`，在目标点上单独校正力。

| H | 轴向基波 μm | 法向峰力 N | 开离占比 | 带外力 RMS 占比 | 周期耗能 μJ |
|---:|---:|---:|---:|---:|---:|
| 15 | 0.41431 | 153.37 | 84.75% | 92.01% | 0.00530 |
| 23 | 0.41264 | 104.70 | 72.31% | 85.09% | 0.01094 |
| 31 | 0.41395 | 80.53 | 62.28% | 77.73% | 0.01623 |
| 47 | 0.41988 | 55.79 | 51.70% | 61.19% | 0.02308 |
| 63 | 0.42663 | 43.20 | 47.91% | 45.19% | 0.05832 |
| 79 | 0.42582 | 35.39 | 45.67% | 34.55% | 0.05028 |
| 95 | 0.42451 | 29.98 | 44.03% | 27.51% | 0.04041 |

H79 到 H95 轴向幅值只变约 0.31%，法向峰力却降低约 15%。H95 整环相对压力残差 $8.21\times10^{-10}$，功差相对值 $8.11\times10^{-12}$，最大反力差 $1.10\times10^{-9}$ N。**这里只确认截断方程平衡。峰力和耗能未达到跨阶收敛。**

零预压下两条路径都到达 H95 末点，得到不同的截断解。两条解每周期开合各六次，计入粘着和滑移后，周期事件数分别为 24 和 26。以激励为相位基准，峰力均约 38.96 N，同相位的瞬时力最大差却约 4.98 N。把刚度分别扰动 ±0.1% 和 ±1% 再返回，各自位移复系数变化均小于 $4\times10^{-10}$ μm。均匀时域回放由 8192 加密至 2,097,152 点，保留力系数的 RMS 差从约 0.0021 N 降到 $1.6\times10^{-6}$ N 以内。两条轨道均有约 30% 的带外力。去掉最后一阶直接重解 H94，两次均失败。

1.5 N 时也有两组 H95 结果。轴向幅值 0.61225 和 0.61198 μm 很接近，摩擦耗能却分别为 0.04262 和 0.05384 μJ。两组通过全场回代，仍不能断言它们能在时域稳定存在。判断不同阶次的分支归属，应结合完整位移、反力和每个事件，不能只比较频响峰值。

## 5　如何复算

先按[输入说明](../research/mistuning/impeller.md)准备修正网格和压力。一次建立 H95 的直流及 95 个正频率场，共约 4.7 GB，可复用到较低阶。若仅作教学试算，可改用新目录并先算 H23。`--samples` 只改变独立时域回放。命令行对任一未完成的目标返回非零状态。

```bash
python -m unittest tests.test_port_prediction tests.test_impeller_stiffness tests.test_impeller_joint tests.test_refine_reaction
python -m research.mistuning.impeller_joint research/mistuning/results/fields95 --prepare --order 95 --solver pardiso --preload 4
python -m research.mistuning.impeller_stiffness research/mistuning/results/fields95 --order 23 --preload 4 10 --mode stick --polish --verify-final --solver pardiso
python -m research.mistuning.impeller_stiffness research/mistuning/results/fields95 --order 95 --mode predict --polish --verify-final --solver pardiso --preload 4 0 1.5
```

`--polish` 会校正每个接受点，用校正后的位移继续。若要严格复现表中“先延拓再校正”的对照，应使用以下流程。两种过程的初值末位不同，在多解区可能改变结果。

```python
from pathlib import Path
import numpy as np
from nhp.forces import Friction
from research.mistuning import impeller_joint as joint, impeller_stiffness as run

folder = Path("research/mistuning/results/fields95")
mass = np.zeros(13)
mass[0] = 0.001
fields = (joint.field(folder, 2963., h) for h in range(96))
ports = joint.Ports.from_fields(fields, 2963., mass)
targets = 5 * np.logspace(0, 6, 25)
for p in (0., 1.5, 4.):
    for mode in ("adaptive", "predict"):
        steps = list(run.path(ports, 95, p, targets, mode=mode))
        accepted = {s.ky: s.solution for s in steps if s.solution is not None}
        missing = [k for k in targets if k not in accepted]
        print(p, mode, "missing", missing)
        if targets[-1] not in accepted:
            continue
        law = Friction((0, 1), 1., targets[-1], p, .3, integration="event")
        q, r, y = ports.polish(law, accepted[targets[-1]])
        cycle = run.contact_cycle(law, q)
        print(abs(y[1, 0])*1e6, cycle.normal_peak, cycle.loss, run.force_tail(cycle, r))
```

上面的代码只重放端口。要独立恢复整环，调用 `part, rows = joint.structure("pardiso")`，再将 `(joint.field(folder, 2963., h, full=True) for h in range(len(q)))` 作为最后一个参数传入 `joint.verify(part, rows, ports, law, (q, r, y), fields)`。生成器只能使用一次。
