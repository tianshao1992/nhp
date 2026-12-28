# 为什么折点两侧都可能失稳？失谐叶冠的两个窄频段

[模型和网格](contact.md) · [事件打靶](contact_return.md) · [频域截面](contact_slice.py) · [时域复核](contact_window.py) · [小算例测试](../../tests/test_contact_window_rotor.py)

同一张公开 NDCSI4-2018 八叶盘网格，在 3236.34 Hz 附近找到一段可局部衰减的周期响应。在 3259.8345 Hz 附近，同样出现两个相距很近的频率折点，三条相邻响应却都放大扰动。要区分这两种情况，必须同时检查接触状态、折点附近的乘子和其余放大方向。

本例沿用 12,480 自由度静止整环的失谐设定、EO4 激励、均匀预压 0.5 N 和面积平均叶冠接头。数字只描述这个研究模型。尚未验证运行转速、热态变形、局部接触压强分布和全阶扰动谱。**微赫兹差值用来检验数值分辨率，不能据此规定发动机的临界转速或安全裕量。**

## 1. 先区分三个量

- 固定频率截面上的交点满足 $f(s)=f_0$。沿同一路径可多次穿过这个截面。
- 简单频率折点满足 $df/ds=0$、$d^2f/ds^2\ne0$。$s$ 是弧长参数。
- 光滑频响曲线的局部共振峰满足 $dA/ds=0$、$d^2A/ds^2<0$、$df/ds\ne0$。若 $A$ 取八片叶片振幅的最大值，主控叶片更换处还要比较左右导数。

在本例中，H15 先跟踪一条贯通支和四条闭合路径。闭环 A 从 3290 Hz 定向起步，B、C、D 从 3228 Hz 多初值序列的第 97、169、182 号试验起步。以下统计使用程序的试验编号、弧长步 0.175。A、D 在搜索折点前按接触状态拆段，B、C 和贯通支使用原始步点。

| 频率 / Hz | H15 贯通 | A | B | C | D | H15 合计 | H31 仅 B+C+D |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3218 | 5 | 0 | 0 | 0 | 0 | 5 | 0 |
| 3222 | 9 | 2 | 2 | 4 | 2 | 19 | 8 |
| 3225 | 9 | 6 | 2 | 6 | 2 | 25 | 10 |
| 3228 | 7 | 14 | 2 | 2 | 2 | 27 | 6 |
| 3236.33 | 7 | 8 | 2 | 2 | 2 | 21 | 6 |
| 3236.34 | 7 | 10 | 2 | 2 | 2 | 23 | 6 |
| 3240 | 7 | 8 | 2 | 2 | 2 | 21 | 6 |
| 3250 | 7 | 8 | 0 | 2 | 2 | 19 | 4 |
| 3258.925 | 3 | 6 | 0 | 2 | 0 | 11 | 2 |
| 3260 | 3 | 6 | 0 | 2 | 0 | 11 | 2 |
| 3290 | 3 | 2 | 0 | 0 | 0 | 5 | 0 |

H31 的最后一列只计 B、C、D，便于从总数中分清三条多初值支的贡献。独立加密贯通支和 A 到 H31 后，两条路径在上表各截面的交点数均与 H15 一致。计数相同不能证明跨阶逐根对应或解集完备。下面对 3228 Hz 的交点按八个接头的全部谐波系数去重。窄窗三条相邻响应只取自闭环 A 的一个短段。

## 2. 先定位接触变化，再找折点

若一个弧长步内含两次频率反向，步首和步尾的 $df/ds$ 可能同号。直接看符号变化会漏掉一对折点。用未截断的试算法向力定位擦边，

$$
N^*(\theta)=p+k_n q_n(\theta),\qquad
m(s)=\min_\theta N^*(\theta;s).
$$

沿路径先找到 $m(s)=0$ 的点并拆段，再定位各段上的频率折点。若先将法向力截成 $N=\max(0,N^*)$，整个分离区的最小值都为零，无法用符号分辨开口深浅。

| 同一条 H15 闭环 A | 原始步点 | 在擦边处拆段 |
|---|---:|---:|
| 参与扫描的点数 | 2251 | 2279 |
| 定位的频率折点 | 18 | 20 |

拆段也有局限。一个步内若连最小法向力都改变两次符号，仍可能漏检。需要缩小步长、改变起步位置并检查邻近离散阶数。

时域中，以 H47 的折点为初值。令 $F(y,f)=0$ 表示周期闭合与所有事件条件，$J=F_y$。直接联立 $F=0$ 和 $\sigma_{\min}(J)=0$ 求频率与轨道，校验第二小奇异值、横截条件、非零曲率和返回矩阵中的 $+1$ 乘子。更换离散模型后，旧折点频率可能已经落到新模型没有相邻双根的一侧。先强求旧频率的周期解，可能遇到事件越界。在 3236 Hz 附近的 128+24 模态试算中，两端都出现过越界。改用 `fold(..., fixed_start=False)`，从 H47 形状直接校正两端，均经两次 Newton 更新收敛。一般的定频初值仍可用 `Modes.seed` 在目标模态模型上重解 HB。

下表中的“+24”代表额外的接头和激励静载向量。H47 是整环频域截断，其他行是时域降阶打靶。为辨别小间距保留多位小数。

| 方法 | 低频折点 / Hz | 擦边 / Hz | 高频折点 / Hz |
|---|---:|---:|---:|
| H47，接头 7 | 3236.334248666 | 3236.335884042 | 3236.347650490 |
| 96+24 | 3236.334331282 | 3236.335998431 | 3236.347706349 |
| 128+24 | 3236.334251268 | 3236.335887561 | 3236.347652626 |
| 160+24 | 3236.334257401 | 3236.335891542 | 3236.347658429 |
| 192+24 | 3236.334256067 | 3236.335892016 | 3236.347657728 |
| H47，接头 8 | 3259.833811662 | 3259.834656736 | 3259.834656949 |
| 96+24 | 3259.833761731 | 3259.834593942 | 3259.834594148 |
| 128+24 | 3259.833814295 | 3259.834659480 | 3259.834659689 |
| 160+24 | 3259.833808325 | 3259.834653504 | 3259.834653713 |
| 192+24 | 3259.833811954 | 3259.834657035 | 3259.834657244 |

接头 7 的两折点相距约 13.402 mHz。接头 8 的高频折点与擦边只差约 0.209 µHz，远小于增加模态数造成的绝对频率偏移。按同一离散模型内的相对位置和事件顺序比较，避免跨行直接相减。

## 3. 残差很小，为什么仍会漏掉分离？

擦边处 $N^*=0$ 且 $\partial_\theta N^*=0$。先从闭合侧求轨道。在滑移段内插入一个只满足 $\partial_\theta N^*=0$ 的辅助时刻，保持滑移方向，再用该时刻的 $N^*=0$ 确定擦边频率 $f_g$。`Cycle.propagate(sample=(k, row))` 在同一次传播中取出观测量及其雅可比，只多存一行导数。

去掉 $N^*=0$ 这一行，保留极小值条件。记余下方程为 $G(y,f)=0$，其中 $y$ 包括极小值相位。计算闭合侧切线及法向力最低点的斜率，

$$
y_f=-G_y^{-1}G_f,\qquad
b=N^*_f+N^*_y y_f,\qquad a=\partial_{\theta\theta}N^*>0.
$$

局部有 $N^*\approx b\Delta f+a(\theta-\theta_{\min})^2/2$。若 $b\Delta f<0$，预测分离和重接相位

$$
\theta_{\mathrm{out,in}}=\theta_{\min}\mp\sqrt{-2b\Delta f/a}.
$$

把这两个事件加入初值，重新求解周期条件及全部切换相位。预测值只用于初始化。算法限定在单一滑移段内的非退化极小值，要求重接后继续同向滑移。竞争切换、粘着中的擦边、同时多接头擦边和掠过后立即折返的远端解需要另行处理。

96+24 时，接头 7 的 $b=+0.33729$ N/Hz，接头 8 的 $b=-1.11679$ N/Hz，分离对应的频移方向相反。以下只改变是否在初值中插入两个事件，打靶残差阈值为 $2\times10^{-12}$，段内采样预算均取 `steps=2048`。开口占比只取指定接头。

| 接头 | $\Delta f$ / Hz | 沿用闭合事件表 | 插入新事件后开口占比 |
|---:|---:|---|---:|
| 7 | $-10^{-5}$ | 采样检出负裕量，拒绝 | 0.11657% |
| 7 | $-10^{-7}$ | 采样漏检，误报零 | 0.01145% |
| 7 | $-10^{-8}$ | 采样漏检，误报零 | 0.00362% |
| 8 | $+10^{-7}$ | 采样漏检，误报零 | 0.02556% |
| 8 | $+10^{-8}$ | 采样漏检，误报零 | 0.00663% |
| 8 | $+10^{-9}$ | 采样漏检，误报零 | 0.00210% |

例如接头 7 在 $-10^{-7}$ Hz 时，错误事件表的方程残差约 $10^{-12}$。此时求解器已把指定的方程解得很准，缺失的是两条物理切换条件。`Grazing.fixed` 在求解后额外核对分离方向，拒绝与局部预测相悖的解。`Grazing.follow` 在同侧传递轨道，跨越擦边时从预测器重新启动。跨越折点仍需弧长延拓。

### 不知道哪个接头将分离时

可以在最终校验中使用 `cycle.shoot(initial, extrema=True)`。每个接触状态不变的段内有 $z'=Az$。把闭合接头的法向裕量取为 $m=N^*$，张开接头取 $m=-N^*$。若采样点上的 $m'$ 由负变正，则在两点间用 Brent 法解 $m'=0$。用该段的矩阵指数 $z(t)=\exp(A t)z(0)$ 重新计算极小裕量。只要极小值非正，拒绝这张事件表。极短开口可能藏在两次采样之间，此时即使 $m$ 的样本全部为正，$m'$ 仍可暴露极小值。若两个驻点都落在同一个采样间隔里，仍可能漏检。该检查只补充法向判据。

两坐标回归算例从解析正弦位移起步。在距擦边 $10^{-7}$ Hz 处，32 步的分段采样接受了一条错误的全闭合轨道，周期方程误差低于 $2\times10^{-12}$。打开极值检查后拒绝该轨道，插入分离和重接事件后通过。另取 $10^{-3}$ Hz 偏移，一次独立 Newmark 回放在 64 步时事件顺序正确，开口时长却占周期的 1.5924%，4096 步时为 0.0953%，打靶值为 0.09186%。起始截面的选取会改变粗步误差，不能依赖某个固定步数必然漏检。

## 4. 判断稳定性要查全部乘子

固定驱动相位，取返回矩阵的谱半径 $\rho=\max|\lambda_i|$。以 $|\lambda_i|>1+10^{-7}$ 统计放大方向。在恰好擦边处只报告闭合侧极限。切换次序改变时，不将该导数直接外推到另一侧。

| 3236.34 Hz 相邻三根，192+24 | $\rho$ | 独立 Newmark 扰动增益 |
|---|---:|---:|
| 1 | 1.00310158 | 1.00310284 |
| 2 | 0.99487227 | 0.99487548 |
| 3 | 1.00333702 | 1.00333999 |

Newmark 用每周期 32768 步和 $10^{-6}$ 的特征向量扰动，不预设切换时刻。三条轨道的每接头事件顺序均吻合。相邻稳定点和两端的折点提供局部证据，不能保证两端之间的每一点都稳定。

另一个窗口的 3259.8345 Hz 截面在 128+24 下依次有 2、1、2 个放大方向。用 96+24 从同一模型的高频折点向双根侧内移 $10^{-8}$ Hz，两个邻根最接近 $+1$ 的乘子为 0.99991698 和 1.00007585。另一个乘子始终约为 1.067157。**经过折点时放大方向的数目变化了，两侧仍然失稳。**

### 3228 Hz 的永久粘着

27 个 H15 截面交点中，22 个通过默认时域打靶，另外 5 个含整周期粘着的接头，默认会拒绝。在永久粘着假设下，偏置 $w=T-k_tq_t$ 不变。给定当前运动轨迹，可行区间为

$$
\max_\theta(-\mu N-k_t q_t)\le w\le \min_\theta(\mu N-k_t q_t).
$$

若区间具有正宽度，HB 的中点约定只选出一种记忆状态。`modes.initial(f, p, q, fixed_stick=True)` 保留该偏置，包含切向静位移项。Newton 校正时约束 $\Delta w=0$。`shot.matrix` 保留完整返回映射中的 $+1$ 中性方向，`shot.transverse` 只分析保持选定记忆的扰动。即便后者衰减，也不能宣称所有扰动都衰减。改变偏置后须重新打靶并检查粘着裕量。

按全部接头 H15 系数向量的欧氏距离去重，阈值 $10^{-6}$ μm，得到 27 组不同初值。逐项恢复全阶位移，最大相对力残差为 $2.37\times10^{-11}$，最大相对功误差为 $1.08\times10^{-10}$。每组均单独做事件打靶。在 48、96、192 个模态各加 24 个静力向量的三档检查中，按放大方向数统计得到同一分布。复共轭对按两个乘子计。

| 放大方向数 | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| 截面根数 | 1 | 9 | 10 | 4 | 3 |
| 其中含永久粘着 | 0 | 2 | 1 | 2 | 0 |

唯一衰减的轨道位于贯通支，谱半径约 0.982789。五条含永久粘着的轨道各有一个中性方向。192+24 时，固定偏置后的谱半径仍在 1.01525 到 1.03012 之间，故这些轨道在所选记忆下仍失稳。上述 81 次独立回放取每周期 16384 步，逐接头切换顺序均吻合，最大相对功误差 $3.57\times10^{-7}$。

### 怎么知道校正回到了原来那条解？

每条轨道选择无切换的最长区间中点 $\phi$ 作为起始相位。直接比较各自的初始位移会混入相位差。设 $q_k$ 为独立 Newmark 回放的切向与法向位移，采样为 $\theta_k=\phi+2\pi k/L$，不重复最后一点。对 $h>0$ 计算

$$
a_h-i b_h=\frac{2}{L}e^{-ih\phi}\sum_{k=0}^{L-1} q_k e^{-2\pi i h k/L}.
$$

常数项取均值。把全部 8 个接头对齐到同一激振相位，计算回放系数到自身 H15 初值及最近其他初值的距离。若后者更小或相等，就不接受这次逐根核验。该条件只检验这组候选中的对应关系，不能排除没有被发现的解。

打开法向极值检查并把回放加密到 32768 步，96+24 与 192+24 的 54 次回放均回到原候选邻域。到自身的最大距离为 0.00309 μm，到其他初值的最小距离为 1.00379 μm，逐个距离比均小于 0.00089。开口时长占比的最大绝对差为 $6.54\times10^{-8}$，相对功误差不超过 $8.75\times10^{-8}$。这些误差衡量相同模型的两种积分和识别方法，无法衡量接触面积平均带来的物理误差。

## 5. 复算

先按[模型说明](contact.md)准备网格。以下命令从仓库根目录执行。第一个测试无需网格。后两条分别重建两个 H47 局部弧段并核验定频根、折点和擦边。增加 `--newmark 32768` 可交叉检查，极短开口可能还要加密时间步并检查 `same_sequence`。检查每条输出中的 `failed` 和事件顺序，不能只看进程退出码。

```bash
python -m unittest tests.test_contact_window_rotor -v
python -m research.mistuning.contact_window --window narrow --order 47 --modes 96 128 160 192
python -m research.mistuning.contact_window --window corner --order 47 --modes 96 128 160
python -m research.mistuning.contact_window --window corner --order 47 --modes 96 192 --newmark 32768 --eps 6.25e-8
```

复核交点计数时，将下例的 `--family loop --split-grazing` 依次替换为 `--family through`、`--trial 97`、`--trial 169`、`--trial 182 --split-grazing`。对同一路径移除 `--split-grazing` 可检查擦边拆段的作用。用 `--order 31` 做跨阶复核。

```bash
python -m research.mistuning.contact_path --order 15 --step 0.175 --family loop --split-grazing --hz 3218 3222 3225 3228 3236.33 3236.34 3240 3250 3258.925 3260 3290 --verify
```

用以下 Bash 命令复核 3228 Hz 的 27 组初值。[截面核验程序](contact_inventory.py)只读本地结果，遇到跳支或无法匹配的事件会逐行列出并返回非零状态。重复实验请指定新目录。

```bash
out=research/mistuning/results/sections15
for name in through loop 97 169 182; do
  case "$name" in
    through|loop) start=(--family "$name") ;;
    *) start=(--trial "$name") ;;
  esac
  python -m research.mistuning.contact_path "${start[@]}" --order 15 --split-grazing --hz 3228 --output "$out/$name.npz"
done
python -m research.mistuning.contact_inventory "$out"/{through,loop,97,169,182}.npz --modes 48 96 192 --newmark 16384
python -m research.mistuning.contact_inventory "$out"/{through,loop,97,169,182}.npz --modes 96 192 --newmark 32768 --extrema
```

下例复算接头 7 漏检短暂开口的对照。原始基线直接调用 `Cycle.shoot`，以便观察不含额外分离判断的行为。

```python
from research.mistuning.contact import SCATTER, Structure
from research.mistuning.contact_return import Basis, Cycle
from research.mistuning.contact_slice import slice_events
from research.mistuning.contact_window import grazing

model = Structure(SCATTER)
modes = Basis(model, 208).project(96)
_, branch, events = next(slice_events(model, [47], window="narrow"))
point = next(section for name, section in events if name == "grazing")
f = branch.frequency(point.state)
q = point.state[:-1].reshape(branch.shape)
hit = grazing(modes, f, branch.preload, q, joint=6)  # Python 下标从 0 开始
delta = -1e-7
c = hit.cycle
baseline = Cycle(modes, hit.hz + delta, c.p, c.phase, c.modes)
old = baseline.shoot(hit.predict(delta, insert=False), steps=2048, tol=2e-12)
_, new = hit.fixed(delta)
for shot in (old, new):
    print(shot.error, len(shot.orbit.times), 100 * shot.open_fraction[6])
```

**English summary.** Split each continuation segment at a change of contact before locating nearby frequency folds. At a simple sliding graze, two event times appear with square-root separation. A small residual on the old schedule can hide a missed opening. A real multiplier passing through +1 changes the number of expanding directions at a simple fold. Other multipliers may still lie outside the unit circle. All stability conclusions here concern a forced, stationary, reduced model with averaged shroud contacts.
