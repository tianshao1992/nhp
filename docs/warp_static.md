# Warp 常驻块稀疏静力求解

[有限元入口](fem.md) · [求解器](../nhp/fem/warp_static.py) · [对照程序](../research/cuda_fem/warp_static.py) · [测试](../tests/test_warp_static.py)

给定三维各向同性线弹性实体、零位移支座和节点力，计算静位移。选用 T4 一阶四面体或 C3D8 次序的 H8 三线性六面体。使用双精度和一致单位，网格编号从零开始，每节点按 xyz 排列。原有装配接口仍返回主机 CSR，下面的独立入口允许在同一设备上重复求解不同载荷。

```python
import numpy as np
from nhp.fem.warp_static import WarpStatic

x = np.vstack((np.zeros(3), np.eye(3)))
system = WarpStatic(x, [[0, 1, 2, 3]], range(9), young=10.0, poisson=0.25, device="cpu")
f = np.zeros(12)
f[-1] = 1
result = system.solve(f, rtol=1e-9)
print(result.x[-1], result.residual, result.iterations)
```

该单元体积为 1/6，两个 Lamé 常数均为 4。固定底面九个自由度，轴向有效刚度为 $(\lambda+2\mu)/6=2$，顶点单位力对应位移 0.5。选择 `device="cuda:0"` 可在 GPU 上装配和求解。

## 约束与验收

令 $P$ 为自由坐标上等于 1、约束坐标上等于 0 的对角投影。装配得到每节点一行、块尺寸为 3×3 的刚度矩阵 $K$。设备核按自由度同时消去行和列，构造

$$
A = P K P + I-P, \qquad b=P f, \qquad A u=b .
$$

这保留了对称性。在零初值上使用 Jacobi 预条件共轭梯度，复用刚度和对角逆。约束处载荷被投影掉，接口未输出支反力。若自由载荷为零，直接返回零解。其余载荷先归一化，恢复位移后再用设备上的块稀疏乘法计算 $\lVert A u-b\rVert_2/\lVert b\rVert_2$。超过容差或出现非有限值时抛出异常。Warp 按检查间隔报告迭代次数，可能包括到达容差后的空步。

调用者须保证每个实体按面连接且约束后正定。几何预检包括积分点 Jacobian 和每个节点连通分量的六个刚体方向。刚体检查不能排除仅靠共边或共点连接引入的内部机构。该路径不支持非零指定位移、一般多点约束、复动刚度或不定系统。

## 复算与代价

安装项目的 `fem` 与 `warp` 可选依赖。执行

```text
python -m unittest discover -s tests -p test_warp_static.py
python -m research.cuda_fem.warp_static --device cpu --repeat 3
python -m research.cuda_fem.warp_static --device cuda:0 --repeat 3
```

默认悬臂实体按 16×6×6 个单位立方体离散，固定左面，在右端角点施加单位 z 向力。分别使用 3,456 个 T4 和 576 个 H8，每组 2,499 个总自由度及 2,352 个自由度参与平衡。比较同一离散下的静位移。角点集中载荷的局部应力有奇异性，两种单元的位移差不能当作求解器误差。

| 环节 | 主机基线 | 常驻求解 |
|---|---|---|
| 建立系统 | scikit-fem 装配质量与刚度，取自由子块 | Warp 仅装配刚度，原位施加约束 |
| 迭代 | SciPy CSR 与对角预条件 | Warp BSR 与对角预条件 |
| 传输 | 数值数组均在主机 | 刚度和迭代向量留在设备，输入载荷、检查标量和最终位移跨设备 |
| 交叉验证 | SciPy 直接解作为位移参照 | 另用主机刚度重算平衡残差 |

两条路径使用相同的相对残差门槛 $10^{-9}$ 和 1,500 步上限。独立主机残差上限为 $2\times10^{-9}$，两条路径相对直接解的位移误差及 Warp 端点相对误差上限为 $10^{-7}$。每组预热一次，正式轮取中位数。准备时间包括预条件器，基线还计算了质量，故不能将准备时间比直接解释为刚度核的加速比。求解时间包括自身残差复核与接口传输。直接参考解与独立交叉验证不计时。小系统的传输、调度和同步开销可能超过迭代收益。
