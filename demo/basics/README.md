# 基础算例 01–14 / Worked examples

想看共振峰怎样随参数变化，可先运行 **04、06、11**。想排查收敛困难，可对照 **02** 的迭代诊断和 **05** 的短时接触积分。每本都能从头独立运行，依次给出模型、方程、计算设置、核验和图。初次接触谐波平衡法时，可先看[四本入门教程](../tutorials/README.md)。

~~~bash
python -m pip install -e ".[demo,notebooks]"
python -m demo.basics 04 06 11
python -m demo.basics
~~~

在仓库根目录运行。第二条只算指定编号，第三条运行全部。打开 `demo/results/basics/index.html` 查看本机图册，单篇网页内嵌曲线与公式。同目录还有已执行的 Notebook 和各张 PNG。Git 中的源 Notebook 保持空输出，在 Jupyter 中选择安装了 nhp 的环境即可逐格修改和运行。

| Notebook | 原脚本 | 可以检查什么 |
| --- | --- | --- |
| [01 · 立方刚度扫频](01_cubic_1d.ipynb) | [1_cubic_1d.py](../1_cubic_1d.py) | 10 档硬化刚度从 10 增至 10000，分支上的采样最大位移由 7.60172 降至 1.38407。 |
| [02 · 割线定向与迭代诊断](02_cubic_convergence.ipynb) | [1_cubic_1d_.py](../1_cubic_1d_.py) | 统计弧长重试和 Newton 迭代。本次有 501 个接受点、50 次重试。 |
| [03 · 两自由度软化耦合](03_cubic_2d.ipynb) | [1_cubic_2d.py](../1_cubic_2d.py) | 线性固有频率 4.174、9.137 Hz，比较两坐标的弯曲频响。 |
| [04 · 立方弹簧追峰](04_cubic_peaks.ipynb) | [1_cubic_r.py](../1_cubic_r.py) | 刚度首次越过 2000 时，基幅约 2.4859，全波形采样峰值约 2.5968。 |
| [05 · 单侧间隙扫频](05_gap_1d.ipynb) | [1_gap_1d.py](../1_gap_1d.py) | 用事件积分扫 $10^1$ 至 $10^8$，八档均到达 0.5 rad/s。 |
| [06 · 单侧间隙追峰](06_gap_peaks.ipynb) | [1_gap_1d_r.py](../1_gap_1d_r.py) | 在 $k=2\times10^6$ 时核对峰频约 10.07786 rad/s，检查峰两侧。 |
| [07 · 双侧间隙 H=2](07_double_gap_h2.ipynb) | [1_gap_3d.py](../1_gap_3d.py) | 三自由度模型，第三坐标的采样峰值约 0.11281。 |
| [08 · 双侧间隙 H=4](08_double_gap_h4.ipynb) | [1_cubic_3d.py](../1_cubic_3d.py) | 同一模型提高谐波阶数和相位点数，第三坐标峰值约 0.11303。 |
| [09 · 周期法向力](09_friction_1d.ipynb) | [1_friction_1d.py](../1_friction_1d.py) | 法向载荷幅值 400、800、3200，观察分离时长和滞回环。 |
| [10 · 定频扫预载](10_friction_preload.ipynb) | [1_friction_1d_p.py](../1_friction_1d_p.py) | 保留两次 2.5 Hz，核对路径重现性和全粘极限。 |
| [11 · 摩擦追峰与最优预载](11_friction_peaks.ipynb) | [1_friction_1d_r.py](../1_friction_1d_r.py) | 在所追踪的峰支上，预载约 410.17 时的局部最小峰幅为 7.98839。 |
| [12 · 切法向耦合](12_friction_2d.ipynb) | [1_friction_2d.py](../1_friction_2d.py) | 八档切向刚度，检查两个方向的响应与库仑力上限。 |
| [13 · 转子同步碰摩](13_rub_2d.ipynb) | [1_rub_2d.py](../1_rub_2d.py) | 激励随 $\omega^2$ 增大，用接触前后的解析半径核验。 |
| [14 · 四叶片集中参数环](14_blade_lumped.ipynb) | [1_blade_lumped.py](../1_blade_lumped.py) | 16 自由度、8 档预载，检查相邻接触对的内力平衡。 |

## 比较时保持哪些设置一致

- Notebook 默认用 `derivatives = "analytic"`。改为 `"ad"`，从头执行即可比较 PyTorch 自动微分。原脚本默认 `ad`，要对照上表请运行 `python -m demo.1_gap_1d --derivatives analytic --no-show` 等对应命令。
- 图按弧长延拓的接受顺序连接。扫频最大样本、整周期绝对峰值和校正后的基频极大值含义不同。接受点数可能随数值环境改变。
- 07 与 08 都用 `DoubleGap`。原名 `1_cubic_3d.py` 沿用至今，名称中的 cubic 不代表实际力律。13 使用径向碰摩，12 使用切法向摩擦与分离。
- 需要 MAT、CSV、SVG 或分阶段计时时，使用表中的原脚本。详见[原脚本参数与结果目录](../../docs/examples.md)和[算例导航](../README.md)。
