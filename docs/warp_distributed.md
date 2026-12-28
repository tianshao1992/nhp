# 双切向叶冠的 Warp 求解与伴随

[端口方程](distributed_balance.md) · [局部解析切线](jenkins_tangent.md) · [圆盘推进](../nhp/forces/warp_jenkins.py) · [设备求解器](../nhp/harmonic/warp_distributed.py) · [叶盘算例](../research/cuda_fem/warp_distributed.py) · [规模对照](../research/cuda_fem/warp_distributed_scale.py)

## 一次滑移会同时改变两个方向的力

在八叶盘的 EO4 激励下，相邻叶片相位相差半周。一个叶冠接头可同时沿两个切向运动。设 $E_j=k_t(u_{1j},u_{2j})$，$N_j=\max(P+k_n u_{nj},0)$。在相位样本 $j$，两个切力共同受摩擦圆盘约束。逐步推进

$$
s_j=E_j+c_{j-1},\qquad T_j=\operatorname{proj}_{\|t\|\le\mu N_j}(s_j),
\qquad c_j=T_j-E_j .
$$

例如试算切力为 $(1,1)$ N 且摩擦限为 1 N，投影后为 $(1,1)/\sqrt{2}$ N。逐分量裁剪会让合力超过摩擦限。开离端点切力归零。整周闭合时还要求末偏移等于初偏移，沿用[两圆盘初值与完整重放](jenkins_closure.md)。面积份额只在反力回传时乘一次。

## 求解与转置

每点三个坐标按法向、第一切向、第二切向排列。每坐标以 $1+2H$ 个实系数存储直流和逐阶余弦、正弦，复相量为 $a-i b$。设 $D$ 包含局部切线、材料刚度、面积权和采样坐标旋转。对依赖当前解的锁相角 $\delta$，令 $l=\nabla\delta$，$c$ 为旋转输入及转回输出的合成导数，端口方程和转置乘法为

$$
R(q)=q+GF(q)-g,\quad
Jv=v+G(Dv+c(l^Tv)),\quad
J^Ty=y+D^TG^Ty+l(c^TG^Ty).
$$

固定相位时去掉秩一项。在实系数表示下，每阶 $G^T$ 的作用对应复柔度的共轭转置。一次转置求解 $J^T z=\nabla_q A$ 后，可用 $-z^T R_p$ 求不显含参数的幅值 $A$ 对多个接触参数 $p$ 的导数。切换、擦边和病态闭合默认报错，不能据非光滑点的有限差分回退宣称得到解析灵敏度。

| 环节 | 原实现 JenkinsBalance | WarpJenkinsBalance 的默认配置 |
|---|---|---|
| 法向开闭事件、弧长及傅里叶投影 | 主机 | 主机，沿用相同事件与积分规则 |
| 切力时间推进、局部导数推进 | NumPy | 设备上按点和导数列并行，每列按时间顺序推进 |
| 周期偏移与其 2×2 导数方程 | 主机 | 主机，切力及其导数会回传 |
| 全局端口线性化 | SciPy 算子 | 设备按点应用局部块，按阶应用柔度，支持锁相秩一项 |
| 线性校正 | SciPy GMRES，重启 32，最多 6 轮 | Warp GMRES，每轮最多 16 步，最多 12 轮，主机另验真残差 |
| 外层收敛、回溯、全阶独立复核 | 主机 | 主机 |

没有装配全局跨谐波雅可比。每阶柔度仍是稠密矩阵，设备存储随接触点数的平方增长。构造时复制柔度并上传，改变频率或模型后重新构造。线性化对象有可变工作区，不能并发复用。

## 逐点预载与增量反力

两个接头的静态压紧力不同，即使发生相同的法向位移，也可能只有一个接头开离。
用 `preload_offset` 传入各点相对名义预载的偏差 $b_i$，形状为点数，每项满足 $P+b_i\geq 0$。
它与预载同单位，尚未乘面积。只给法向试算的直流项加 $b_i$。投影后再去掉这部分静态参考，结构收到的法向增量为

$$
F_{ni}=a_i\left[\max(P+b_i+k_n u_{ni},0)-(P+b_i)\right].
$$

例如 $P=k_n=1$，两点位移均为 $-1.25$，面积份额为 $0.25,0.75$。下表的残差取同一组外载与柔度，对应[两点解析算例](../tests/test_warp_distributed.py)的直流平衡。

| 设置 | 开离比例 | 两点法向增量 | 最大位移残差 |
|---|---|---|---|
| 忽略偏差 | 1，1 | −0.25，−0.75 | 0.04296875 |
| 偏差为 0.75，−0.25 | 0，1 | −0.3125，−0.5625 | 0 |

`newton(with_tangent=True)` 返回同一次线性化的轨道和切线，`lin.orbit` 保留预载、开离、滑移和闭合缺陷。
独立回放时也要将同一偏差传给 `PhaseGrid.reaction`。这些检查仅针对离散解，不能证明相位采样已经收敛。
Warp 路径使用采样返回映射，连续时间参考仍在 CPU 上计算。

## 最小复算

安装可选依赖 `python -m pip install ".[warp,fem]"`。以下示例使用 Warp CPU，可将 device 改为 "cuda:0"。使用 newton 调用设备 Krylov 校正，继承的 solve 仍走 Anderson。仅支持 Law 的 return 方法。

~~~python
import numpy as np
from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import pairs
from nhp.harmonic.warp_distributed import WarpJenkinsBalance

g = np.tile(0.04 * np.eye(3), (2, 1, 1))
free = np.array([[0, 0, 0], [0.17, 1.3, -1.1j]])
data = g, free, [1.0], Law(1.1, 0.7, 0.85, 0.46, 64)
grid = PhaseGrid(2)
options = dict(grid=grid, preload_offset=[0.05])
eq = WarpJenkinsBalance(*data, **options, device="cpu")
orbit, lin = eq.newton(with_tangent=True)
assert orbit is lin.orbit
q = pairs(orbit.displacement.reshape(free.shape))
rhs = np.ones_like(q)
z = lin.solve(rhs, transpose=True)
ref = JenkinsBalance(*data, **options).linearize(q)
assert np.max(abs(ref.residual)) < 1e-9
assert np.linalg.norm(ref.jacobian.T @ z.ravel() - rhs.ravel()) < 1e-8
~~~

~~~bash
python -m unittest discover -s tests -p "test_warp*.py" -v
python -m research.cuda_fem.warp_distributed --device cuda:0 --repeat 3
python -m research.cuda_fem.warp_distributed_scale --device cuda:0 --repeat 3
~~~

## 默认配置的结果怎样读

叶盘对照需要已经缓存的 NDCSI4 H8 网格，见[扇区网格](../research/sector_mesh/README.md)。两法使用相同的全阶柔度和全粘预测，每次独立起步。每组预热一次，交替次序，三次正式计时取中位数。端口 Newton 计时排除柔度生成和构造，伴随计时包括重新线性化。额外的主机重放、稀疏全阶回代和末轮全场伴随核对不计时。

| 复算点 | 已核对的量 | 观察 |
|---|---|---|
| 2810 Hz，3 N，H1，4 分区，64 相位 | 轴向基波、滑移、功平衡 | 全粘预测起步约 7.127547344 µm，四区均滑移 |
| 2800 Hz，3 N，16 点，锁相 H3 | 128 与 256 相位 | 轴向约 7.09935 与 7.09802 µm |
| 2800 Hz，3 N，16 点，128 相位 | H3 与 H5 | H5 约 7.10812 µm。升阶与相位加密分别考察 |
| 2800 Hz，0.105 N，16 点，H3，128 相位 | 开离、滑移、周期耗能 | 4 点出现开离，轴向约 4.02841 µm |

在上述 16 点 H3、256 相位工况，单线程 CPU 与 Warp CUDA 的端口 Newton 中位耗时之比在 A40、RTX 3090 上分别约 2.86 和 2.41。4 分区的重新线性化加伴随在两机均以原 CPU 实现更快。结果限该配置，不能外推整机速度。每次返回后用 CPU 核对端口残差小于 $2\times10^{-9}$ µm、转置相对残差小于 $10^{-8}$，并检查位移、反力、开离比例、滑移集合、接触功和全阶场平衡。

规模对照单独用种子 413 的已知解构造 16、128、512 点方程，施加相同的邻近初值扰动，包含全粘、滑移和开离。H3、128 相位，独立重放残差不超过 $2\times10^{-10}$ µm，位移相对差不超过 $10^{-8}$。这些方程只用于端口求解对照。相同离散下的解一致不能证明连续滑移、解支唯一或物理叶盘实验已经验证。

## 如何分开比较每项优化

旧版设备接口默认保持原有配置。大数组回传、事件搜索、切线求解的开销随工况改变。以下开关可以独立选择。

| 选项 | 关闭 | 开启 | 失败或代价 |
|---|---|---|---|
| resident | 整圈试探、切线逐样本返回主机 | 滑移整周偏移、力和导数投影在设备完成 | 偏移不闭合则从原初值按旧路径整组重放 |
| fast_windows | 逐点搜索法向驻点 | 首谐波占优时批量定位两个法向零点 | 证明条件不足、近擦边、跨周期切点附近均回到逐点算法 |
| tiled | 实系数逐行求和 | 复相量成对分块归约，共轭转置不额外复制柔度 | 小矩阵启动成本占比可能增加 |
| policy | 固定 Warp GMRES | 正向和伴随分别实测 CPU 和 Warp，每次核对真实残差 | 首次需要预热和计时，推荐同一工况多次求解时使用 |

### 整周强制核验

[设备闭合](../nhp/forces/warp_periodic.py)使用同一对圆盘初值，先循环试算，随后用两方向偏移扰动近似闭合映射的导数。最多进行八次设备迭代，病态逆或未收敛时不能直接接受终点。每次都从候选初值重放一整周，要求偏移无穷范数差小于 $10^{-10}$ N，否则由主机按原伪逆算法重新求解。closure_fallbacks 记录要求重放的批次数。开离窗口仍使用原来的弧段推进。

对切力导数，令 $A_j$ 是固定初值对位移系数的导数，$B_j$ 是对初始切力的导数。周期性给出 $(I-B_m)C=A_m$。因 $C$ 与样本序号无关，傅里叶投影满足 $P(A+B C)=P(A)+P(B)C$。设备只回传投影块和末端两行等数据，主机仍检查最小奇异值并求解该 $2\times2$ 系统。切换与病态阈值不变。这里的常驻范围限于一批整周滑移点的试算、导数和投影。

### 单窗判据

令法向力 $N=P+A\cos(\theta-\phi)+R$，高阶项以 $B=\sum_{h\ge 2}A_h$ 和 $D=\sum_{h\ge 2} h A_h$ 分别约束 $|R|$ 与 $|R'|$。对含舍入余量的容差 $t$，若

$$
c=|P|+B+t<A,\qquad \sqrt{(A-c)(A+c)}>D+t ,
$$

则两个半周期端点异号，在 $|N|\le t$ 内导数由基波决定符号，每半周只有一个横穿零点。[批量定位](../nhp/forces/jenkins_windows.py)还检查根的方向、残差和周期切点。没有通过的点继续搜索全部窗口。CPU 的 JenkinsBalance 同样接受 fast_windows。

### 分阶段选择

~~~python
from nhp.harmonic.jenkins_policy import JenkinsPolicy

policy = JenkinsPolicy(repeat=3, margin=0.1)
accelerated = WarpJenkinsBalance(*data, grid=grid, device="cpu",
                                resident=True, fast_windows=True, policy=policy)
solution = accelerated.newton()
state = accelerated.linearize(pairs(solution.displacement.reshape(free.shape)))
dual = state.solve(rhs, transpose=True)
assert np.linalg.norm(ref.jacobian.T @ dual.ravel() - rhs.ravel()) < 1e-8
assert set(policy.choices) == {False, True}
~~~

此例接续前面的最小复算，正式设备测试将 device 改为 "cuda:0"。每个模型使用独立的 [JenkinsPolicy](../nhp/harmonic/jenkins_policy.py)。每个方向的第一个非零右端各预热一次，再交替计时。两种解均通过时，只有 CPU 比原 Warp 时间缩短超过指定余量才选择 CPU。复用的是策略，后续每次仍独立检查当前切线方程。容差改变会重新校准。负载或接触状态明显变化后调用 policy.reset()。数值失败会尝试另一个可验证后端，两个后端均失败时报告错误。选择 CPU 时接触推进仍在 Warp 上。

~~~bash
python -m unittest tests.test_jenkins_windows tests.test_jenkins_policy tests.test_warp_periodic tests.test_warp_transfer
python -m research.cuda_fem.warp_distributed --device cuda:0 --repeat 3 --compare
python -m research.cuda_fem.warp_distributed_scale --device cuda:0 --repeat 3 --compare
~~~

配对中 cpu 和 warp 分别保留原路径，cpu_fast 打开单窗，resident 打开整周设备路径，events 叠加单窗，构造解中的 tiled 再叠加分块。adaptive 在叶盘以 events 为基础，在构造解以 tiled 为基础。五组叶盘在两台设备上均选 CPU 解切线；512 点构造解两机均选 Warp，固定分块方案的整步计时却更短。策略自身的残差复核与调度也有成本。

16 点 H3、256 相位的叶盘对照中，A40 的 CPU、原 Warp、整周设备路径、自适应路径的暖态 Newton 中位数依次约 997、349、273、208 ms，RTX 3090 对应 657、273、221、176 ms。首轮包含校准且不纳入上述中位数。以此算例的伴随为例，首轮自适应在 A40、3090 分别约 44、32 ms，暖态约 8、6 ms。只做一次求解应把首次成本一起考虑。
