# Warp 接触力、方向导数与谐波平衡

[有限元入口](fem.md) · [算子](../nhp/harmonic/warp_contact.py) · [对照实验](../research/cuda_fem/warp_contact.py) · [测试](../tests/test_warp_contact.py)

双切向共用摩擦圆盘的叶冠接头见[分布式 Newton 与伴随](warp_distributed.md)。本页摩擦示例采用单切向与法向耦合。

## 选择计算路径

原有装配 API 仍返回主机 SciPy CSR。安装可选依赖 `python -m pip install ".[warp,fem]"` 后，可以独立选择三种计算路径。建议先用 CPU 验证，再在空闲 CUDA 设备上复测。所有求解采用双精度。

| 任务 | 原路径 | 可选 Warp 路径 | 验收对象 |
| --- | --- | --- | --- |
| 约束静力 | 显式 CSR | [设备常驻 T4/H8 块稀疏 PCG](warp_static.md) | 自由坐标真残差、端点与直接解 |
| T4 刚度作用 | 装配全局刚度再做矩阵向量积 | [按单元计算的无矩阵 PCG](warp_t4.md) | 原方程及对角缩放残差、位移与柔度 |
| 采样摩擦 | CPU 解析 AFT 与稠密 LM | 周期历史、矩阵无关的方向导数、Newton–GMRES | 独立全场平衡、位移、摩擦功、开离与滑移 |

三者可以分别调用。静力 PCG 要求约束后的实对称正定系统，不能直接用于复动刚度。接触路径继续用原来的线性响应列，保留独立的 CPU 全场复核。

## 摩擦历史与线性化

每个 Jenkins 元件的两个坐标分别为切向 $x$ 与法向 $y$。保留 $H$ 阶谐波，$N>2H$ 个均匀相位样点。对复幅值 $d_h=a_h-i b_h$，用实基 $B$ 重构，按 $P$ 投影。常数项只取均值，零频正弦系数恒为零。第 $i$ 个采样点有

$$
N_i=\max(n_0+k_y y_i,0),\qquad E_i=k_x(x_i-x_0),\qquad
I_i=[-\mu N_i-E_i,\mu N_i-E_i].
$$

将首点区间的两个端点依次投影到剩余区间。以最终区间的中点作为周期偏移的初值，再走一遍完整周期，记录各样本的活跃端点。全粘时也保留两端的平均值。输出为切力 $T_i$ 与法向增量 $N_i-\max(n_0,0)$。在选定历史分支内，若参考样本为 $r$、端点符号为 $s$，有

$$
T_i=k_x(x_i-x_r)+s\mu N_r,\qquad
\delta T_i=k_x(\delta x_i-\delta x_r)+s\mu k_y\,\mathbf 1_{n_0+k_y y_r>0}\,\delta y_r .
$$

两端未合并时对两个贡献取平均。法向刚好开离取零导数，切向达到边界时按离散历史规则选支。方向导数固定本轮参考索引，线搜索试探时重建历史。临界切换点没有唯一光滑切线。每个元件按时间顺序传播历史，各元件并行。谐波变换用预制的基矩阵，未引入 FFT 近似。

## 对端口方程使用 Newton–GMRES

线性结构给出每阶柔度 $G_h$ 和自由位移 $g_h$。求解 $R(d)=d+GF(d)-g=0$，内层用 $v+G\,P\,T'(Bd)\,Bv$ 作用于向量，不显式生成跨谐波的接触雅可比。这里 $T'$ 包含法向分量。每个 Newton 步在设备上执行 GMRES，主机负责外层残差检查与回溯。$G$ 仍按每阶稠密端口块存储。多接触数增大时需要单独评估端口块内存。

~~~python
import numpy as np
from nhp import HBConfig
from nhp.forces import Friction
from nhp.harmonic.warp_contact import WarpContact

law = Friction((0, 1), 2.0, 4.0, 0.15, 0.3, integration="aft")
cfg = HBConfig(3, 128, "analytic")
op = WarpContact([law], cfg, device="cpu")
g = np.zeros((4, 2), complex)
g[1] = [0.72 + 0.18j, -0.17j]
G = np.tile(0.05 * np.eye(2), (4, 1, 1))
d, f = op.solve(G, g)
check, jv = op.evaluate(d, g)
assert np.max(np.abs(d + np.einsum("hij,hj->hi", G, check) - g)) < 2e-10
~~~

已构建 ContactHarmonics 的单元件模型可调用 `system.solve(omega, amplitudes, law, cfg, warp_device="cuda:0")`。省略 warp_device 仍走原算法。仅支持耦合法向、采样 AFT、解析导数和一对连续坐标。多元件用 WarpContact 单独传入多个按 (0,1)、(2,3) 顺序编号的元件。构造时复制材料与预载，改变参数时重新构造。对象含可变工作数组，不能跨并发求解共用。

事件积分、指定法向载荷、LM 抛光、低阶起步或事件预条件选项不能混入该路径。可提供同形状、实 DC 的附近初值。每步最多六轮重启，每轮最多 16 个 Krylov 向量，最多 12 个 Newton 步，回溯最多九个步长。未达线性容差、无下降步或外层不收敛会显式报错。求解失败不触发稠密回退。

## 复算与局限

~~~text
python -m unittest discover -s tests -p "test_warp*.py" -v
python -m research.cuda_fem.warp_contact --device cpu --repeat 3
python -m research.cuda_fem.warp_contact --device cuda:0 --repeat 3
~~~

- 算子实验在 H5、128 相位点用 1、32、128 个接触元件。与 NumPy 的同历史矩阵无关实现配对计时，用每个元件的解析雅可比单独核对力和方向导数。含主机输入和返回，首次运行不计时。不能把该倍率解释为整机求解加速。
- 八自由度链在角频率 1.4、预载 0.15 下，用同一线性缓存和初值对照原 LM 与新路径，另用独立全场 Newton 复核。三组为 H3/128、H3/256 和 H5/256。位移相对差、全场残差及周期功缺陷均须不超过 $10^{-8}$。H3/128 本机 CPU 复核得到 51 个开离样本、58 个达到摩擦极限的闭合样本、57 个相邻闭合且有偏移变化的滑移样本，周期耗能约 0.03491639。达到极限不必然表示滑移。
- 加密相位网格与提高谐波阶次分开比较。相同离散方程的结果吻合不能证明采样点间没有微滑，也不能穷尽多解。需要连续事件和近临界研究时，保留[事件积分路径](contact_krylov.md)和[独立微滑核验](shroud_patches.md)。小系统须把同步、设备传输和迭代开销一起计入。
