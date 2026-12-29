# nhp 算例导航 / Demos

初次使用建议从[四本入门教程](tutorials/README.md)开始。要完整扫频、扫参或追峰，请按编号选择 [01–14 基础算例](basics/README.md)。想直接修改两自由度系统的矩阵、载荷与求解配置，可打开 [workflow.py](workflow.py)。

在仓库根目录使用 Python 3.11 或更新版本。

~~~bash
python -m pip install -e ".[demo,notebooks]"
python -m demo.tutorials
python -m demo.basics 05 06 11
python -m demo.basics.run 05 --derivatives analytic --no-show
~~~

教程与基础算例的网页分别在 `demo/results/tutorials/index.html` 和 `demo/results/basics/index.html`。省略 `demo.basics` 后的编号会运行全部 14 本。最后一条命令用同一个 [05 · 单侧间隙 Notebook](basics/05_gap_1d.ipynb) 导出数据和图。可用 `python -m demo.basics.run 05 --help` 查看参数。

[同阶解和带外力的对照](../docs/stop_balance.md) · [单侧和双侧限位复算](stop_balance.py)

[极短接触弧](../docs/short_arc.md) · [70 位精度复算](gap_short_arc.py)

## 按问题选择

- [基础算例目录](basics/README.md)列出每本的方程类型、谐波阶数和核验值。01–04 讲立方力，05–08 讲间隙，09–12 讲摩擦，13–14 讲转子碰摩与叶片环。
- [导出和批量对照](../docs/examples.md)介绍结果目录与分阶段计时。独立实验另有[自动微分与解析微分](compare_derivatives.py)、[时域配点与谐波增阶](harmonic_methods.py)、[折返支稳定性与灵敏度](branch_stability.py)以及[转子峰值与稳定性](rub_peaks.py)。

## 进阶案例 / Studies

| Notebook | 可单独运行的计算与核验 |
| --- | --- |
| [01 · 两方向摩擦接触、分离与共振](01_contact_peaks.ipynb) | [参数峰值](contact_peaks.py) · [宽参数区间搜索](contact_wide.py) |
| [02 · 三自由度大刚度限位](02_stiff_stops.ipynb) | [多解与频响](stiff_stops.py) |
| [03 · 接触稳定性与灵敏度](03_contact_stability.ipynb) | [稳定性导数](contact_sensitivity.py) · [边界追踪](contact_boundary.py) |
| [04 · 四质量立方弹簧与孤立环](04_cubic_isola.ipynb) | [搜索孤立支](cubic_isola.py) · [多起点核验](cubic_multistart.py) · [一阶折点核验](verify_cubic_folds.py) |
| [05 · 八叶盘有限元与叶冠摩擦](05_disk_contact.ipynb) | [模型与单位](../docs/disk_contact.md) · [30 篇有限元替代算例](../papers/README.md) |

[算法实验](../docs/methods/README.md) 解释积分、导数与收敛。[逐篇复算](../papers/README.md) 给出文献参数和原文对照。
