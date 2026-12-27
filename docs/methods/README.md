# 数值计算技巧 / Numerical methods

[项目首页](../../README.md) · [离线图文版](../guide.html) · [基本理论](../theory.md) · [算法解读](../algorithms.md)

十八个独立的 Jupyter Notebook 都已保存代码、运行输出和图。每本都从本项目导入求解器，无需读取历史结果。可以先看结论，再从头运行并改变一个参数。[论文复算](../../papers/) 按年份和关键词组织，另行标注原文输入、必要假设和可核验的读数。

| 实验 | 可以直接复核的现象 | 推荐练习 |
| --- | --- | --- |
| [01 · 大刚度间隙与事件积分](01_gap_integration.ipynb) | 1024 个相位样本全部漏掉一次接触，事件平均力为 0.295282 | 固定波形，再把采样数增加一倍 |
| [02 · 响应灵敏度](02_sensitivity.ipynb) | 刚度从 60 增至 65，二阶预测的幅值误差约 0.000730 | 改变 Newton 容差，看二阶差分的误差下限 |
| [03 · 周期解的稳定性](03_stability.ipynb) | 同一频率有三个周期解，中间支失稳。用时域变分独立复核 Hill 谱 | 比较一阶和九阶谐波的判定 |
| [04 · 共振峰与预载寻优](04_resonance.ipynb) | 沿局部峰值轨迹求得 $n_0^*\approx410.17$，再用 AD 复核 | 在相邻预载处重求峰频 |
| [05 · 摩擦、粘滑与分离](05_friction_events.ipynb) | 采样加密后，力误差和切线误差有时朝不同方向变化 | 调小法向波动，观察分离区间消失 |
| [06 · 摩擦分离与非光滑共振峰](06_nonsmooth_resonance.ipynb) | 尖峰两侧 $d(A_2^2/2)/d\omega$ 分别约为 $+260.59$ 和 $-46.95$，新滑移段在峰附近出现 | 改变检查间距、二分次数与频窗，核对哪些峰可以连线 |
| [07 · 为什么接触力的二阶导数会消失？](07_event_derivatives.ipynb) | 手推和 AD 在事件积分下均得到 3.675526，固定采样下均为零 | 移动平均位移，比较力、切线与二阶导数 |
| [08 · 扫频漏掉的孤立环怎样找回来？](08_cubic_isola.ipynb) | 70 Hz 有两个解在独立闭环上，80 Hz 的三个解都在主支上 | 比较 37 Hz 的升阶初值与延拓交点，再改变多起点扰动方向 |
| [09 · 摩擦接触的多解与选阶](09_contact_discovery.ipynb) | 固定网格漏掉 64 个短窗。H95 回程找回第二个根，H127 仅按位移会过早停止 | 将弧长步长减半，比较同一截面的根和最短接触段 |
| [10 · 漏掉的高阶共振](10_omitted_resonance.ipynb) | H5 残差极小，接触时长仍有 4.23% 的误差。试探两阶后继续求到 H11 | 改变法向固有频率，再比较试探带宽和分解次数 |
| [11 · 折返点移动与根的消失](11_contact_turns.ipynb) | 一个弧步跨过两个根。升阶可能让两个交点同时出现或消失 | 固定目标刚度，比较峰下重追和切线传递 |
| [12 · 时域复核也会漏掉碰撞吗？](12_event_replay.ipynb) | 同一轨道在相同步长下可检出四次或五次接触。返回矩阵差分存在精度下限 | 关闭极大值检查，再减半步长和初态扰动 |
| [13 · 残差已很小，为什么第五次接触仍会消失？](13_contact_krylov.ipynb) | H223 开离段内漏掉了持续 0.000318 rad 的重接。H1055 找回并通过时域核验 | 关闭驻点余量检查，切换 Newton–GMRES 预条件阶次 |
| [14 · 折返处的刚度对预载和摩擦有多敏感？](14_turn_sensitivity.ipynb) | 一个伴随方程给出三个导数，重求邻点和时域峰分别复核 | 改变相对差分步长，检查小导数 |
| [15 · 三条周期解与一个两周期响应](15_contact_family.ipynb) | 追过两个折返，定位负乘子穿越，分辨两周期解与重复单周期 | 改变初始阶次，观察高阶重启 |
| [16 · 快要消失的两周期解，怎样继续追？](16_contact_amplitude.ipynb) | 用奇次幅值锁定非零截面，比较同阶时域误差和跨阶漂移 | 改变幅值截面，观察超出夹区时保留的固定刚度对照 |
| [17 · 一条几乎看不见的两周期解，算准了吗？](17_contact_adaptive.ipynb) | 弱信号误差与独立的两段时间射击 | 改变刚度，看非零交替量何时超出夹区 |
| [18 · 位移几乎不变，微滑会消失吗？](18_shroud_stick.ipynb) | 64、128 步都漏掉脱离前的滑移，利用闭合弧两端的切力反证 | 改变法载幅值，再用[八叶盘](../shroud_patches.md)检查空间与时间收敛 |

[实验 10–12 的公式、方法对照和适用边界](../contact_survey.md) · [实验 13 的卷积、判据与计时](../contact_krylov.md) · [实验 14–15 的公式、程序和对照](../contact_family.md) · [实验 16 与高刚度反例](../contact_limits.md) · [实验 17 的跳阶、误差与耗时](../contact_adaptive.md)

[实验 09 的方法对照](../contact_discovery.md) · [升阶策略](../harmonic.md) · [双支搜索程序](../../research/sparse_solvers/contact_discovery.py)

[实验 08 的 PDF 讲义](../../papers/2022_cubic_isola/nhp_cubic_isola.pdf) · [孤立环的论文对照](../../papers/2022_cubic_isola/README.md) · [推导与算法边界](../cubic_isola.md)

[尖峰与接触状态图](../figures/peak_corner.png) · [分段与越窗图](../figures/peak_segments.png) · [完整图 4 与算例说明](../../papers/2006_direct_resonance/README.md)

## 在本地执行

在项目根目录、同一个 Python 3.11 环境中运行以下命令。JupyterLab 是阅读和修改实验的可选依赖。

```powershell
python -m pip install -r requirements.txt
python -m pip install -e ".[demo,notebooks]"
python -m pip install jupyterlab
python -m jupyterlab docs/methods
```

打开实验，选择安装了本项目依赖的 Python 内核，执行 **Restart Kernel and Run All Cells**。若用 VS Code，也可以直接选择装有 `ipykernel` 的项目解释器。首个代码单元会从当前目录向上定位 `nhp/__init__.py`。示例暂将本内核的 PyTorch 计算线程数设为 1。

## 如何读数值结果

- **残差**衡量指定离散方程的平衡。先确认所跟踪的分支，再核对独立积分和谐波加密。
- **导数**要比较同一工作点、同一积分规则和同一接触状态序列。擦边和切换重合时不宜强行解释二阶导数。
- **解的覆盖范围**取决于初值、延拓分支和谐波截断。单个解的残差很小，仍可能漏掉同一频率上的其他解。
- **稳定性**描述微扰是否增长。Newton 能收敛到失稳轨道，带记忆摩擦的稳定性还需要扩展状态。
- **峰值**要说明自由度、谐波阶数和参数范围。本组实验是程序数值验证，教学参数和原 demo 的取值在各章单独标明。
