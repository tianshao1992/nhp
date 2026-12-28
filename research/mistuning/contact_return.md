# 同频多解怎样判稳？从分离重接到折点乘子

[网格和接触模型](contact.md) · [双向扫频](contact_survey.md) · [弧长延拓](contact_path.py) · [打靶与时域复核](contact_return.py) · [测试](../../tests/test_contact_return_rotor.py)

八叶失谐盘在 3240 Hz、均匀预压 0.5 N 下，从两侧扫频会找到两组不同响应。换一个法向位移初值还能找到第三组。哪几组解能在扰动后保持？靠近 3258.924 Hz 的折点有一个乘子经过 +1，能否据此认定另一侧稳定？

本例沿用公开 NDCSI4-2018 H8 网格，12,480 个整环自由度。叶身材料散差、EO4 外载、预压和接头参数均沿用[固定频率模型](contact.md)的研究设定。以下稳定性指**连续时间的降阶周期轨道在固定外激励相位下的局部稳定性**。全部计算使用静止模型，每个叶冠接头只有一个面积平均的摩擦滑块。未验证完整有限元谱、实际运行转速下的叶盘或所有周期解。

可对照 [Petrov 2016 的周期解稳定性算例](../../papers/2016_periodic_stability/README.md)。那里从谐波平衡切线求扰动指数 $\gamma$。这里从时域返回映射求 Floquet 乘子 $\lambda$。在同一周期 $T=1/f$ 和同一变分系统下，二者满足 $\lambda=\exp(\gamma T)$。本例另行构造了分离重接时的记忆更新和时域核验，没有沿用论文的原始算例。

## 一、先找不同的根

在整环上求三阶谐波平衡。A 从线性受迫响应起算。D 先求 3380 Hz 的 A 解，再直接传入目标频率。另从目标频率的 A 解出发，只把各接头法向基频余弦系数设成 $4(-1)^{j-1}$ µm，$j=1,\ldots,8$。将 3240 Hz 找到的这一根记作 B，3290 Hz 的记作 C。字母记录初值来源，跨频率是否连通要另外检查。

每次增加两阶，补零后重解至 H15。用相同 H15 在下文的模态模型上重新求解，再用本周期的事件序列启动打靶。下表采用 96 个低阶模态和 24 个静载向量。分离占比取打靶轨道上八个接头的最大值。$\rho$ 是单周期矩阵的谱半径，$n_u$ 计 $|\lambda|>1+10^{-7}$ 的特征值。最后一列是独立 Newmark 积分每周期 8192 步、沿主特征向量微扰的实测增益。

| 频率 / Hz | 初值 | 分离占比 | $\rho$ | $n_u$ | 时域增益 |
|---:|:---:|---:|---:|---:|---:|
| 3240 | A | 0 | 0.982852 | 0 | 0.982853 |
| 3240 | B | 44.9979% | 1.028828 | 1 | 1.028827 |
| 3240 | D | 47.6859% | 0.982857 | 0 | 0.982856 |
| 3290 | A | 10.6452% | 0.983109 | 0 | 0.983110 |
| 3290 | C | 31.8960% | 1.108168 | 3 | 1.108177 |
| 3290 | D | 43.9372% | 0.983114 | 0 | 0.983114 |

3240 Hz 的 B、D 分离时长相近，受扰后的趋势相反。3290 Hz 的 C 有三个实乘子大于 1，分别约为 1.10817、1.06723 和 1.05029。只取最大幅值、最大分离时长或小残差，都不能回答局部稳定性问题。

### 从左右两端传递同一个法向初值，能连成一支吗？

再做一次定频扫描，$f=3240,3242.5,\ldots,3290$ Hz。每步将上一点收敛的全部 H3 系数作为新初值，失败即停。每个成功点另补零至 H15 并重算。独立重启时则先在每个频率求 A，再只改法向余弦初值。以下只按同频的全部 H3 系数最大差小于 $10^{-6}$ µm 识别重复结果。

- 从 B 升频至 3257.5 Hz 仍有一个放大方向，3260 Hz 迭代失败，接头残差 0.00298 µm。
- 从 C 降到 3240 Hz 时仍有三个放大方向。该点的整环 H15 接头系数二范数为 19.99485 µm，B 为 35.32370 µm。同一频率已出现 A、B、C、D 四组不同响应。
- 每点独立改法向初值，3240 至 3257.5 Hz 命中 B，3260 Hz 失败，残差 0.00332 µm。3262.5 至 3275 Hz 的六点命中另一组有两个放大方向的解。3277.5 Hz 起又命中 C。

另在同一频率网格逐点冷启动 A，并从 3380 Hz 直接降到 3240 Hz 后再升频传递 D。五种初值合计 93 次 H3 尝试，含 14 次重复和 2 次失败。余下 77 组逐一复算 H15、48+24 和 96+24 打靶、8192 步独立积分。整环保留谐波相对残差最大 $2.21\times10^{-11}$，两种模态截断的谱半径最大差 $3.12\times10^{-6}$，放大方向数均一致。独立积分逐接头的切换顺序全部吻合，最大回程差 $4.88\times10^{-7}$。

这个实验显示了初值和方向的影响。变换初值后得到的新点不能直接接到原曲线上。定频扫参本身也无法保证跨步时留在同一支，更不能据此统计该截面的全部解。

## 二、怎样压缩整环，又保留接头柔度

对开口整环求 $K V=M V\Lambda$。把 16 个接头方向和 8 个驱动方向组成 $B$，追加静载位移 $K^{-1}B^T$，在质量内积下去除已有分量，重新作 Ritz 对角化。得到 $V^TMV=I$，$V^TKV=\operatorname{diag}(\omega_i^2)$。静载向量只额外生成一次，所有频率和初值共用。

用相同 H15 和相同全阶初值比较 $e_q=\max|q_{\mathrm{modal}}-q_{\mathrm{FE}}|$，遍历全部接头、阶次、实正余弦及两方向。六个代表解中的最大误差如下。

| 低阶模态数 | 只取低阶模态 / µm | 再加 24 静载向量 / µm |
|---:|---:|---:|
| 24 | 0.4510 | 0.01272 |
| 48 | 0.2585 | 0.002024 |
| 96 | 0.2309 | 0.00000344 |

只取 96 个低阶模态时，3240 Hz 的 D 解谱半径已在 0.982857 附近，接头系数却还差约 0.231 µm。高频模态对低频受迫位移的贡献可能很小，对局部接头柔度的累积贡献却不可忽略。这里增加 24 个静载向量同时增加了维数。相同总维数 48 下，24+24 的最大误差也低于单取 48 个模态。接头柔度准确仍不能保证所有高频扰动方向已收敛。

## 三、保留粘着记忆的时域打靶

设 $\theta=\Omega t$，$\Omega=2\pi f$，$D=\operatorname{diag}(\omega_i/\Omega)$。取缩放机械坐标 $X=Dx$、$v=dx/d\theta$，$x$ 为模态坐标。接头位移 $q=B_c V x$ 用 µm 计。激励向量 $a$ 的八个分量为 EO4 的交替正负载荷。令 $B_c,B_d$ 分别取接头和驱动行，则

$$
X'=Dv,\qquad v'=-DX-\frac{\alpha I+\beta\Lambda}{\Omega}v
+\frac{10^6}{\Omega^2}V^T(B_d^T a \cos\theta - B_c^T F).
$$

每个接头的反力 $F=(T,N-p)$。记 $N^*=p+k_n q_n$，$N=\max(0,N^*)$。$k_n=0.22$ N/µm，$k_t=0.10$ N/µm，$\mu=0.30$。粘着时 $w=T-k_t q_t$ 是常量。开口时 $T=0$，正负滑移时 $T=\sigma\mu N$，$\sigma=\pm1$，这两类状态中不保留独立的 $w$。

| 切换 | 事件方程 | 切换后处理 |
|---|---|---|
| 分离后重接 | $N^*=0,\ (N^*)'>0$ | 若 $\lvert k_t q_t'\rvert<\mu (N^*)'$，令 $w=-k_t q_t$ 从零剪力粘着，否则进入相应滑移 |
| 粘着转滑移 | $\sigma(k_tq_t+w)=\mu N$ | 切向试算力越过极限后消去记忆 |
| 滑移转粘着 | $\mu (N^*)'-\sigma k_tq_t'=0$ | 令 $w=\sigma\mu N-k_t q_t$，保持剪力连续 |
| 滑移转分离 | $N^*=0,\ (N^*)'<0$ | 两接触力归零，法向相对静载反力为 $-p$ |

截面选在所有接头都无切换的最长区间中央。补入 $\cos\theta,\sin\theta,1$ 后，各段满足 $z'=A_jz$，用 $\exp(A_j\Delta\theta_j)$ 推进。截面未知量 $z_0$ 只含机械量和八个记忆量，激励相位固定。设一周期终值为 $P$，全部切换相位为 $\tau$，事件方程为 $g$，联合校正

$$
F(s,f)=\begin{bmatrix}P(z_0,\tau,f)-z_0\\g(z_0,\tau,f)\end{bmatrix}=0,\qquad
s=(z_0,\tau).
$$

每段内部至少采样八点检查接触判据，再检查事件方向与竞争条件。不同接头允许在打靶迭代中调整先后顺序。拒绝同接头事件反序、擦边、重合或竞争切换。默认拒绝整周期永久粘着和永久张开。在其他接头仍有切换时，可用[固定粘着偏置](contact_window.md)检查指定记忆下的条件稳定性。

有限采样不能严格排除两个采样点之间漏掉的短事件。可选 `shoot(..., extrema=True)` 在法向力导数变号处定位段内极值。若两个极值都藏在同一采样间隔内，仍需加密。

## 四、固定切换时刻会怎样

从 $g=0$ 消去切换相位的导数后，单周期矩阵为

$$
\Phi=P_{z_0}-P_\tau g_\tau^{-1}g_{z_0}.
$$

只用 $P_{z_0}$ 相当于强迫扰动轨道按原时间表切换。在重新粘着时，接触起点的切向位移会变，记忆偏置也应随之变化。对随机单位方向 $d$，用 $\varepsilon=10^{-6}$，固定初值 $z_0\pm\varepsilon d$ 分别重解全部事件相位，中心差分得到 $D_dP$。以 $\max|D_dP-\Phi d|$ 为误差。采用 NumPy 默认随机生成器，种子 42。模态向量符号和近重根取向依赖数值库，方向误差可能随平台改变。

| 工况 | 冻结时间表 | 允许事件移动 |
|---|---:|---:|
| 3240 Hz，A | $5.95\times10^{-10}$ | $5.95\times10^{-10}$ |
| 3240 Hz，B | $1.41\times10^{-2}$ | $2.80\times10^{-9}$ |
| 3290 Hz，C | $6.20\times10^{-2}$ | $2.06\times10^{-9}$ |
| 3290 Hz，D | $1.43\times10^{-2}$ | $3.11\times10^{-9}$ |

对照保留了全闭合的 A 解。部分工况中两种切线一致，不能把它推广到分离后重接粘着的轨道。还要检查扰动向量本身，即使最大乘子几乎相同，返回方向也可能有误。

### 独立 Newmark 核验

沿用同一组模态、初始截面和初始接触状态。平均加速度法逐步迭代接触力，不读取打靶的后续事件相位，也不重放 HB 接触力。若 $N_i^*<0<N_{i+1}^*$，步内按线性插值估计真正接触的时间比例

$$
r=\frac{N_{i+1}^*}{N_{i+1}^*-N_i^*},\qquad
T_{i+1}=\operatorname{clip}\big(T_i+r k_t\Delta q_t,-\mu N_{i+1},\mu N_{i+1}\big).
$$

普通步取 $r=1$。比较 3290 Hz 的 D 解。回程差为 $\max|z(2\pi)-z_0|$，只比较同一套缩放下的数值，机械坐标与记忆量单位不同。切换应按接头逐一比对，表中总数只是摘要。

| 每周期步数 | 整步累计的回程差 | 切换数 | 只计接触后位移的回程差 | 切换数 |
|---:|---:|---:|---:|---:|
| 512 | 0.00123 | 24 | $5.04\times10^{-5}$ | 24 |
| 2048 | 0.000292 | 27 | $3.15\times10^{-6}$ | 24 |
| 8192 | 0.0000608 | 25 | $1.96\times10^{-7}$ | 24 |

对主特征向量 $v$ 另外运行 $\pm\varepsilon v$ 的中心差分。若为复向量，分别扰动实部和虚部再合成。第一张表列出 $\|D_vP_{\mathrm{NM}}\|_2$，六个点中 $\|D_vP_{\mathrm{NM}}-\lambda v\|_2$ 均小于 $7.69\times10^{-5}$。只复查所选方向，未单独用 Newmark 重建整个谱。

## 五、一个 +1 乘子能说明什么

延拓给出 3258.92 Hz 达到同一局部折点前后的两个 H3 初值。选择折回侧，补零后求模态 H15，重新打靶。接着把 $f$ 也作为未知量，联立 $F=0$ 和 $J=F_s$ 的一个简单零奇异值。设左右奇异向量为 $u,v$，远离重根时有 $d\sigma=u^T(dJ)v$。利用二阶偏导对称性，以 $s\pm\delta v$ 处的两次 Jacobian 求值近似整行

$$
\nabla_s\sigma^T \simeq u^T\frac{J(s+\delta v,f)-J(s-\delta v,f)}{2\delta}.
$$

这样无需逐分量差分整个切线。另以 $f\pm0.005$ Hz 估计频率偏导，$\delta=10^{-6}$。检查次小奇异值、横截性和展开曲率

$$
\Delta f\simeq k a^2,\qquad
k=-\frac{u^TF_{ss}[v,v]}{2u^TF_f},\qquad \Delta s\simeq av.
$$

| 低阶模态数，均追加 24 静载向量 | 时域折点 / Hz |
|---:|---:|
| 24 | 事件越界或重叠 |
| 48 | 3258.9244838 |
| 96 | 3258.9242148 |
| 128 | 3258.9243486 |
| 160 | 3258.9243563 |
| 192 | 3258.9243542 |

48 模态改用折回前的初值时，固定事件序列的校正也发生越界或重叠。96 模态同时减半两项差分步长后，折点变化小于 $10^{-9}$ Hz。160 到 192 模态的差约 $2.13$ µHz。这些小数只量化局部离散求解的差别。H3 延拓在 3258.92597 Hz 附近折回，细化模态打靶后位置低约 1.61 mHz。对 3258.925 Hz 这样的窄截面，谐波阶次足以改变附近两根能否被截到。

192+24 下，最小和次小奇异值约为 $2.74\times10^{-15}$ 和 0.00453，$|u^TF_f|=0.0001943$，$k=-3.691$。这些系数取决于状态和事件方程的缩放。用 $a=\pm\sqrt{\Delta f/k}$ 预测，固定目标频率重新打靶。只比较相同事件序列下的邻近根。

| 低于折点的频差 | 一个放大方向的根，最近实乘子 | 两个放大方向的根，最近实乘子 |
|---:|---:|---:|
| 100 µHz | 事件时序校正失败 | 1.00017820 |
| 10 µHz | 0.99994347 | 1.00005644 |
| 1 µHz | 0.99998213 | 1.00001786 |
| 0.1 µHz | 0.99999435 | 1.00000565 |

**两侧都不稳定。** 在折点上另有一个实乘子约 1.0604901，沿该方向的一阶扰动每周期增长约 6.05%。+1 乘子对应的方向改变稳定性，已有的放大方向仍在。

接头 3 在分离前有一段约 0.000469 rad 的负滑移。Newmark 每周期 512 和 1024 步只检测到 23 次切换，2048、4096、8192 和 32768 步均恢复 24 次且逐接头顺序一致。该结果取决于切口相位，单独用 2048 步不能保证捕捉所有短事件。32768 步回程差 $7.91\times10^{-9}$，输入功减去阻尼和摩擦耗能后的相对差 $1.28\times10^{-8}$。对中性和放大方向分别施加扰动，得到增益 0.99999950 和 1.06049291，扰动幅值减半后二者变化均小于 $4\times10^{-9}$。

## 六、从公开网格重算

在仓库根目录运行，建议 OpenMP、MKL 和 OpenBLAS 各用一个线程。测试在未缓存网格时会跳过实体模型部分。

~~~bash
python -m pip install -e ".[fem]"
python -c "from papers.geometry import sector; sector(download=True)"
python -m unittest tests.test_contact_return_rotor -v
~~~

以下片段依次执行。先取 208 个最低开口模态供不同截断复用。每个目标频率只分解一次各阶整环动刚度。表中六个点分别从这三种初值求得。

~~~python
import numpy as np
from research.mistuning.contact import EO4, SCATTER, Structure
from research.mistuning.contact_path import adjacent_roots
from research.mistuning.contact_return import Basis, fold, gain, newmark, same_sequence

model = Structure(SCATTER)
base = Basis(model, 208)
p = np.full(8, .5)
high = model.condense(3380, 3).solve(p).state.q
for hz in (3240, 3290):
    full = model.condense(hz, 15)
    cold = full.truncate(3).solve(p).state.q
    normal = cold.copy()
    normal[:, 1, 0, 1] = 4 * EO4
    for key, q in [("A", cold), ("B" if hz == 3240 else "C", normal), ("D", high)]:
        for h in range(3, 16, 2):
            root = full.truncate(h).solve(p, seed=q)
            q = np.pad(root.state.q, ((0, 0), (0, 2), (0, 0), (0, 0)))
        for count in (24, 48, 96):
            for static in (False, True):
                modes = base.project(count, static=static)
                hb, cycle, start = modes.seed(hz, p, root.state.q)
                print(hz, key, count, static, np.max(abs(hb.q - root.state.q)))
        shot = cycle.shoot(start, tol=1e-12)
        lam = np.linalg.eigvals(shot.matrix)
        print(max(shot.open_fraction), max(abs(lam)), sum(abs(lam) > 1+1e-7))
        print(gain(cycle, shot, steps=8192))
~~~

此时最后一组是 3290 Hz 的 D 解。固定同一轨道，比较切换时刻导数和重接触处理。

~~~python
eps = 1e-6
d = np.random.default_rng(42).normal(size=cycle.size)
d /= np.linalg.norm(d)
a, b = [cycle.perturb(shot.orbit, sign*eps*d) for sign in (1, -1)]
for tangent in (shot.frozen, shot.matrix):
    print(np.max(abs((a-b)/(2*eps) - tangent @ d)))
for steps in (512, 2048, 8192):
    for locate in (False, True):
        replay = newmark(cycle, shot.orbit.initial, steps, locate=locate)
        error = max(abs(replay.end - shot.orbit.initial))
        print(steps, locate, error, len(replay.transitions), same_sequence(shot.orbit, replay))
~~~

最后单独求折点。可将 192 改为 48 先跑一遍。最高阶时每段都需计算 443 阶矩阵指数，并更新含事件时间的切线。它适合用少数代表点做独立核验，大规模扫频仍可复用频域柔度。

~~~python
incoming, outgoing = adjacent_roots(model, 3258.92, 3)
seed = np.pad(outgoing, ((0, 0), (0, 12), (0, 0), (0, 0)))
turn = fold(base.project(192), 3258.92, p, seed)
print(turn.hz, turn.singular, turn.next_singular, turn.crossing, turn.curvature)
for neutral in (True, False):
    print(gain(turn.cycle, turn.shot, steps=32768, neutral=neutral))
for distance in (1e-4, 1e-5, 1e-6, 1e-7):
    for side in (-1, 1):
        try:
            _, point = turn.fixed(-distance, side)
            lam = np.linalg.eigvals(point.matrix)
            print(distance, side, lam[np.argmin(abs(lam-1))], point.radius)
        except ArithmeticError as exc:
            print(distance, side, exc)
~~~
