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

| 环节 | 原实现 JenkinsBalance | 可选 WarpJenkinsBalance |
|---|---|---|
| 法向开闭事件、弧长及傅里叶投影 | 主机 | 主机，沿用相同事件与积分规则 |
| 切力时间推进、局部导数推进 | NumPy | 设备上按点和导数列并行，每列按时间顺序推进 |
| 周期偏移与其 2×2 导数方程 | 主机 | 主机，切力及其导数会回传 |
| 全局端口线性化 | SciPy 算子 | 设备按点应用局部块，按阶应用柔度，支持锁相秩一项 |
| 线性校正 | SciPy GMRES，重启 32，最多 6 轮 | Warp GMRES，每轮最多 16 步，最多 12 轮，主机另验真残差 |
| 外层收敛、回溯、全阶独立复核 | 主机 | 主机 |

没有装配全局跨谐波雅可比。每阶柔度仍是稠密矩阵，设备存储随接触点数的平方增长。构造时复制柔度并上传，改变频率或模型后重新构造。线性化对象有可变工作区，不能并发复用。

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
eq = WarpJenkinsBalance(*data, grid=grid, device="cpu")
orbit = eq.newton()
q = pairs(orbit.displacement.reshape(free.shape))
lin = eq.linearize(q)
rhs = np.ones_like(q)
z = lin.solve(rhs, transpose=True)
ref = JenkinsBalance(*data, grid=grid).linearize(q)
assert np.max(abs(ref.residual)) < 1e-9
assert np.linalg.norm(ref.jacobian.T @ z.ravel() - rhs.ravel()) < 1e-8
~~~

~~~bash
python -m unittest discover -s tests -p "test_warp*.py" -v
python -m research.cuda_fem.warp_distributed --device cuda:0 --repeat 3
python -m research.cuda_fem.warp_distributed_scale --device cuda:0 --repeat 3
~~~

## 结果怎样读

叶盘对照需要已经缓存的 NDCSI4 H8 网格，见[扇区网格](../research/sector_mesh/README.md)。两法使用相同的全阶柔度和全粘预测，每次独立起步。每组预热一次，交替次序，三次正式计时取中位数。端口 Newton 计时排除柔度生成和构造，伴随计时包括重新线性化。额外的主机重放、稀疏全阶回代和末轮全场伴随核对不计时。

| 复算点 | 已核对的量 | 观察 |
|---|---|---|
| 2810 Hz，3 N，H1，4 分区，64 相位 | 轴向基波、滑移、功平衡 | 全粘预测起步约 7.127547344 µm，四区均滑移 |
| 2800 Hz，3 N，16 点，锁相 H3 | 128 与 256 相位 | 轴向约 7.09935 与 7.09802 µm |
| 2800 Hz，3 N，16 点，128 相位 | H3 与 H5 | H5 约 7.10812 µm。升阶与相位加密分别考察 |
| 2800 Hz，0.105 N，16 点，H3，128 相位 | 开离、滑移、周期耗能 | 4 点出现开离，轴向约 4.02841 µm |

在上述 16 点 H3、256 相位工况，单线程 CPU 与 Warp CUDA 的端口 Newton 中位耗时之比在 A40、RTX 3090 上分别约 2.86 和 2.41。4 分区的重新线性化加伴随在两机均以原 CPU 实现更快。结果限该配置，不能外推整机速度。每次返回后用 CPU 核对端口残差小于 $2\times10^{-9}$ µm、转置相对残差小于 $10^{-8}$，并检查位移、反力、开离比例、滑移集合、接触功和全阶场平衡。

规模对照单独用种子 413 的已知解构造 16、128、512 点方程，施加相同的邻近初值扰动，包含全粘、滑移和开离。H3、128 相位，独立重放残差不超过 $2\times10^{-10}$ µm，位移相对差不超过 $10^{-8}$。这些方程只用于端口求解对照。相同离散下的解一致不能证明连续滑移、解支唯一或物理叶盘实验已经验证。
