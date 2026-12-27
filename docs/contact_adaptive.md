# 升阶后解丢了，或者看起来收敛了

[实验 17 · 观察两周期的半差](methods/17_contact_adaptive.ipynb) · [模型与折返](contact_limits.md) · [接触事件和端口求解](contact_krylov.md)

同一个摩擦分离模型，遇到了方向相反的两个问题。大刚度处，校正器明确报错，却有办法继续沿原来的局部解族求解。倍周期临界点附近，残差很小，连续升阶也满足停阶条件，却可能把相邻两个周期的差算错。

下面固定[八自由度接触链](../research/sparse_solvers/contact_harmonics.py)。首节点受正交简谐力，接触口取首末节点相对位移。角频率 $\omega=1.44$，预载 $P=0.13$，切向刚度 $k_t=2$，摩擦系数 $\mu=0.3$，法向刚度 $k$ 为自变量。压力为 $\max(0,P+k d_n)$，切力服从有记忆的 Jenkins 模型，开离时清零。所有量无量纲化。全程使用同一事件积分、双精度、解析力切线。这里检验的是截断、求根和验收，不能从这些对照分离出事件积分本身的收益。

## 1　大刚度处，允许跳过失败阶次

取响应基频 $\Omega=\omega$。沿同一条局部弧追踪时，[三次双向复算](contact_limits.md)给出的刚度极大值约为 4454.848、4454.381 和 4454.685，分别对应 H351、H383 和 H415。目标 4454.5 在 H383 的极大值之上。这个离散问题已经改变，压低 Newton 容差无法让该弧重新相交。

[可选的跳阶策略](../nhp/analysis/contact_order.py)只处理平衡校正的数值失败。若上一阶已通过物理检查，后面还有足够阶次完成重新确认，保留错误，从上一个有效解重新补零。恢复点的连续确认计数归零。第一阶就失败、超过跳阶次数或没有足够剩余阶次时继续抛出异常。全场或功平衡拒绝的点不能做下一阶的种子。

~~~python
from nhp.analysis import AdaptiveContact

policy = AdaptiveContact(
    tuple(range(223, 1760, 32)), max_skips=2, confirmations=2,
    probe=47, margin_factor=1, duration_rtol=0.01,
)
# 相同的 solve_path 中改成 max_skips=0 即为基线。
~~~

两次从 H31 的加载起点重新追踪，H223 取得各目标的两条候选支。不跳阶时六路全部停在 H383。打开后每路实际只跳一次，均在 H415 重新开始计数。用原方程时域重放，逐对检查相位与各段时长，排除同一个根的重复命中。

|法向刚度|稳定支停阶|不稳定支停阶|两支返回矩阵谱半径|最差分段时长相对误差|
|---:|---:|---:|---:|---:|
|4454.40|479|735|0.8000 / 2.9342|0.412%|
|4454.50|479|735|0.8000 / 2.6447|0.598%|
|4454.65|1407|1055|0.6917 / 1.8724|0.611%|

最大切换相位差 $1.10\times10^{-5}$ rad，时域局部极大值约为 4454.687683。分支归属来自复核。单凭跳阶成功，无法排除跨支。H383 的零交点结论只针对已经走过的局部弧。跳阶代码本身不会把校正失败记成无解。

## 2　倍周期解为何出现假收敛？

令 $T=2\pi/\omega$，取 $\Omega=\omega/2$，外力在第 2 次谐波上。奇次分量表示交替运动。若全部奇次项为零，求得的只是重复两遍的单周期运动。记 $A_H=\|d_{H,\mathrm{odd}}\|_2$，将上一阶系数补零到当前阶次，记作 $\widetilde d_L$。比较时只能整体平移一个驱动周期，对应所有奇次项反号和全部事件相位加 $\pi$。

$$
S_\sigma d_h=\begin{cases}d_h & h\text{ 为偶数},\\ \sigma d_h & h\text{ 为奇数},\end{cases}
\qquad
\eta_{L,H}=\min_{\sigma=\pm1}
\frac{\|d_H-S_\sigma\widetilde d_L\|_2}{A_H}.
$$

[实验 17](methods/17_contact_adaptive.ipynb)里，新增偶次项只有 $2\times10^{-8}$，相对交替量却达到 2%。所以分子保留所有系数，分母换成交替量。启用后，旧、新两阶均需 $A>10^{-6}$。仅有数值噪声的交替量不能靠除以一个极小数来验收。普通单周期求解沿用默认设置。

~~~python
from nhp.analysis import AdaptiveContact
from research.sparse_solvers.contact_adaptive import ORDERS, wide_orders

local = AdaptiveContact(ORDERS, odd_rtol=0.01, odd_atol=1e-6,
                        probe=47, margin_factor=1, duration_rtol=0.01)
print(wide_orders(1631))  # 用局部候选重新开始比较，连续两次通过才停
~~~

先由 $k=48$ 的失稳单周期解加扰动，经自由积分产生两周期种子，沿已验证的加载路径到 45.6569。首批十个目标都从 H479 开始。局部阶次依次为 479、543、607，然后每次加 128，最高 1631。除前两组外，各次升阶用[两个非零幅值截面](contact_limits.md)预测，$A=1.05\times10^{-4}$ 和 $5\times10^{-6}$。在目标刚度重新求解。即使预测非常准，程序也始终用上一阶的平衡解计算跨阶差。

|依次加入的措施|频域停阶|通过两档时域复核|最差已停阶误差|完成的平衡校正数 / 探针数|
|---|---:|---:|---:|---:|
|连续两次检查，补零升阶|5/10|2/10|3.657%|20 / 0|
|再加 47 阶探针|5/10|5/10|0.715%|26 / 8|
|再用幅值截面预测|10/10|9/10|1.919%|61 / 24|
|再检查奇次尺度|10/10|9/10|1.982%|71 / 11|
|从上一步结果另做按比例升阶|10/10|10/10|0.0403% 以内|额外 31 / 10|

校正数统计写入升阶历史的已平衡点。没有包括初始加载、失败尝试、各刚度共享的截面求解与时域复核。带外探针只做两次冻结切线的修正，只能否决停阶。它不接替平衡解。加严奇次尺度后，部分目标误差明显下降，最困难的点却略有反弹。

![左图比较同一批目标的独立时域误差，右图为临界附近相邻阶与跨较大范围的谱差](figures/contact_adaptive.png)

左图横坐标按刚度递减排列，点间距不代表刚度间距。右图改画纯频域的跨阶差。$k=45.656546$ 时，H1503 和 H1631 的跨阶差只有 0.109% 和 0.064%，再探测 47 阶给出 0.514%，时域误差仍为 **1.982%**。相邻几次截断可能一起偏向同一侧。

再令 $H_j+1$ 约为 $(H_0+1)2^{j/3}$，取最近的偶数。H2055 重新平衡后相对 H1631 的变化达 1.937%。H2589 和 H3263 才重新连续通过，后者的时域误差为 **0.0167%**。跨度过大又可能使 Newton 初值失效。本例从 H1631 一步升至 H2307 时就超出了原迭代预算。三步翻倍是本组试验选择的复核方式，没有普适误差界。

## 3　时域参照从单周期开始

[两段射击](../research/sparse_solvers/contact_alternating.py)只用 H31 的**单周期**解猜测接触次序和初态。在第三个交点附近，由单周期返回矩阵衡量扰动放大率，找到主乘子穿过 $-1$ 的位置 $k_c\simeq45.6565449571$。两段的交替量没有使用待验的两周期谐波解。两种方法仍共享物理模型、参数和选定的单周期解族。

在开离区间内选截面。单周期匹配向量 $Q(u;k)$ 的前 16 行等于终态减初态，余下为各段连接与切换条件。令 $\Pi$ 只保留前 16 个分量。两段取 $u_\pm=m\pm a v$，每一段都包含自己的切换相位。交换两段的首尾，取平均与差。

$$
R_m=\frac{Q(u_+)+Q(u_-)}{2},\quad
B=\frac{Q(u_+)-Q(u_-)}{2a},\quad
R_v=B+2\Pi v,\qquad p^\mathsf{T}v=1 .
$$

取 $Q_u+2\Pi$ 在临界点的一维右零向量 $p$，归一化后固定。$a$ 是包含位移、速度和相位的投影，不能拿它代替频域的 $A_H$。使用 $w=a^2>0$，不允许落回重复单周期轨道。记 $J_\pm=Q_u(u_\pm)$，$\bar J=(J_++J_-)/2$，$D=(J_+-J_-)/(2a)$，固定刚度时使用

$$
\frac{\partial(R_m,R_v,p^\mathsf{T}v-1)}{\partial(m,v,w)}
=
\begin{bmatrix}
\bar J & wD & Dv/2\\
D & \bar J+2\Pi & (\bar J v-B)/(2w)\\
0 & p^\mathsf{T} & 0
\end{bmatrix}.
$$

先固定 $a=10^{-4},4\times10^{-3}$，用步长 $10^{-3}$ 的中心差分替换刚度列，求出两个端点。只在端点之间插值，再固定 $k$ 重解。逐段检查事件次序和开离截面，合并中间的开离区间，恢复原 $2T$ 匹配方程。原方程残差无穷范数必须小于 $10^{-11}$，估计剩余 Newton 修正量不超过 $10^{-8}$。自由积分从头定位事件，检查闭合和切换相位。

[完整试验](../research/sparse_solvers/contact_adaptive.py)先保存所有频域决定，再以两组求根容差和自由积分最大步长系数 $(10^{-10},0.5)$、$(10^{-12},0.25)$ 复算参照。两项同时变化用于检查结论是否一致，无法单独归因。每个目标取两次误差的较大值。截取时域频谱的同阶部分，按上一节规则对齐。

$$
e_H=\max_{i=1,2}\min_{\sigma=\pm1}
\frac{\|d_H-S_\sigma d^{(i)}_{\mathrm{time},0:H}\|_2}{A_H}<1\%.
$$

误差不包含时域参照在 $H$ 以上的谱尾。还需切换相位差不超过 $10^{-3}$ rad，分段时长相对差不超过 2%，全场与功平衡均在 $10^{-8}$ 内。每档分别用射击切线消元、分段变分传播和扰动差分计算返回矩阵。只有轨道通过且六个谱半径都在单位圆同侧时才报告稳定性。

### 初值步距带来的第二道障碍

首批十点用于选择方法。另取五个间隔不均的点，固定 H479 直接降刚度有四次失败。单纯换用快速线性求解器无法修正这个初值问题。允许首阶失败后，幅值法在 H479 单独构造夹区，回到目标刚度再平衡。原方法保留相同加载历史和失败记录。此后再选三个新点检验。三组结果分列如下。

|组别|指定刚度|最终通过数|最大已通过误差|
|---|---|---:|---:|
|方法选择|图中十点|10/10|0.0403% 以内|
|改变加载步距后增加恢复|45.65670、45.656575、45.656552、45.656547、45.6565452|4/5|0.0408% 以内|
|恢复方案确定后再取点|45.65659、45.656553、45.656549|3/3|0.0337% 以内|

**保留未决点**。$k=45.6565452$ 的 H735 小幅端已经高于目标，不能再插值。独立时域计算的两次剩余修正量分别约为 $7.48\times10^{-9}$ 和 $1.55\times10^{-8}$，后者超过门槛。即使第一档自由积分闭合误差小于 $2\times10^{-15}$，也不能据此确认稳定性。后续可分别检查更小幅值截面、相消误差和更高精度时域校正。

## 4　给定奇次幅值时，能省掉高阶稠密矩阵吗？

[原幅值校正器](../nhp/continuation/amplitude.py)给定选定系数的范数 $A$，释放参数 $s=0.005\log k$。约束 $c=(\|d_{\mathrm{odd}}\|_2^2-A^2)/(2A)$ 的梯度记为 $t$。端口方程为 $R=d+G F(d,k)-g$。令 $J=R_d,\ b=R_s$。稠密法直接求解完整增广矩阵。若固定参数的 $J$ 可逆，先求两个右端项。

$$
\begin{bmatrix}J&b\\ t^\mathsf{T}&0\end{bmatrix}
\begin{bmatrix}\Delta d\\\Delta s\end{bmatrix}
=
\begin{bmatrix}-R\\-c\end{bmatrix},\quad
Ju=-R,\quad Jv=b,\quad
\Delta s=\frac{t^\mathsf{T}u+c}{t^\mathsf{T}v},\quad
\Delta d=u-v\Delta s.
$$

[快速实现](../research/sparse_solvers/contact_amplitude.py)在一次 Newton 迭代内复用同一组事件、切线和低阶 LU 预条件器，GMRES 在全频带上求解。由于这条接触律只通过 $k d_n$ 引入法向刚度，$b=G F_d[0,d_n/0.005]$，方向中保留法向直流项和粘着历史。刚度若还出现在结构矩阵、预载或其他力中，必须补充相应导数。

~~~python
from research.sparse_solvers.contact_amplitude import section

# half.omega = omega/2，d 是当前阶次的非零两周期端口初值。
k_full, d_full = section(solver, half, k, d, amplitude)
k_fast, d_fast = section(solver, half, k, d, amplitude, krylov_order=15)
~~~

非零奇次约束和下降线搜索保持一致。若固定参数的切线接近奇异，消元可能放大误差，甚至固定参数方程不可逆而完整增广方程仍可解。默认保留稠密法。快速法遇到 GMRES 失败或 Schur 补不可分辨时报告失败，不自动降低精度。

### 同精度下的局部计时

Windows、Intel Core Ultra 9 290HX Plus，Python 3.11、PyTorch 2.13 CPU、SciPy 1.17，BLAS 和 OpenMP 各 1 线程。各阶从相同的 H479 种子补零，连续校正两个相同幅值，预热一轮，交替执行顺序再测三轮。复用线性响应缓存，计入两次校正及其切线构造。表中是中位数及最小到最大值。同期还有低优先级单线程任务，只有三轮，不能据此推断跨机器或整套求解的加速比。

|阶次|稠密增广，秒|双右端 GMRES，秒|中位数之比|
|---:|---:|---:|---:|
|479|5.047（5.000–5.084）|1.090（1.045–1.120）|4.63|
|863|18.832（17.389–20.051）|1.770（1.744–1.806）|10.64|
|1119|27.601（27.339–27.810）|1.634（1.633–1.876）|16.89|

计时外重新计算界面残差和幅值约束，要求二者均不超过 $5\times10^{-14}$，两法刚度差小于 $10^{-8}$、谱差相对奇次幅值小于 $10^{-5}$。含预热共 12 对都通过，最大界面残差 $6.47\times10^{-16}$ 以内，最大刚度差 $1.95\times10^{-9}$ 以内，最大相对谱差 $3.96\times10^{-7}$ 以内。未计入种子生成、初始加载、目标刚度重解、时域验证。只在以上三个阶次做了重复计时。

### 小的刚度误差也会影响最终精度

上图和首批十点的误差表使用稠密幅值校正，后两组使用快速法。用快速法从零重跑首批十点，各方法的停阶、通过与否和稳定性类别均一致。最终通过十点的最大误差由 0.0402% 变为 0.1068%。在 $k=45.656546$，两种方法都停在 H3263，误差分别约为 0.0167% 和 0.1068%。所以**判断相同不代表频谱完全一致**。临界附近刚度与临界值的距离只有百万分之一量级，需要保留独立时域核对。不同截面法的差异没有单独归因于某一步舍入。

## 5　从仓库根目录复算

使用单线程双精度环境。高刚度两次只改跳阶预算。倍周期前两次只换线性求解器。额外组先关闭首阶恢复，再开启，最后三点单独加载。实验 17 可以独立运行，不需要下面的长任务。

~~~bash
python -m research.sparse_solvers.contact_validation --omega 1.44 --preload 0.13 --bounds 177.83 6000 --retrace-from 10 --step 0.0003 --limit 1800 --restart-order 223 --ceiling 1759 --margin-factor 1 --stop-duration 0.01 --krylov-order 95 --difference --targets 4454.4 4454.5 4454.65 --max-skips 0
python -m research.sparse_solvers.contact_validation --omega 1.44 --preload 0.13 --bounds 177.83 6000 --retrace-from 10 --step 0.0003 --limit 1800 --restart-order 223 --ceiling 1759 --margin-factor 1 --stop-duration 0.01 --krylov-order 95 --difference --targets 4454.4 4454.5 4454.65 --max-skips 2
python -m research.sparse_solvers.contact_adaptive
python -m research.sparse_solvers.contact_adaptive --section-krylov-order 15
python -m research.sparse_solvers.contact_adaptive --section-krylov-order 15 --retry-seed --targets 45.65670 45.656575 45.656552 45.656547 45.6565452
python -m research.sparse_solvers.contact_adaptive --section-krylov-order 15 --retry-seed --targets 45.65659 45.656553 45.656549
python -m research.sparse_solvers.contact_amplitude --orders 479 863 1119 --amplitudes 0.000105 0.000005 --repeats 3
python -m unittest tests.test_adaptive_contact tests.test_contact_alternating tests.test_contact_amplitude tests.test_amplitude
~~~

默认输出到 `research/sparse_solvers/results/runs/`，可用 `NHP_RUN_PARENT` 指定父目录。检查 `run.json` 的版本与配置。高刚度检查 `coverage.csv` 的逐对命中数。倍周期检查 `paths.csv` 的初值和停阶决定、`steps.csv` 的拒绝原因、`time.csv` 的两档时域结果以及 `audit.csv` 的最终误差。计时用 `timing.csv`，仅统计通过且排除了预热的配对。源代码、原理和必要对照摘要随仓库发布，原始轨道和本机逐行记录留在本地。
