# nhp 算例导航 / Demos

第一次使用建议从 [四本入门教程](tutorials/README.md) 开始。每本给出物理方程、可运行代码和结果核验。要按原脚本参数完整扫频和追峰，请看 [01–14 基础算例 Notebook](basics/README.md)。想直接修改一套完整的两自由度模型，可打开 [workflow.py](workflow.py)。

在仓库根目录使用 Python 3.11 或更新版本。

```powershell
python -m pip install -e ".[demo,notebooks]"
python -m demo.tutorials
python -m demo.basics 05 06 11
python -m demo.workflow --derivatives analytic --no-show
```

执行教程后打开 `demo/results/tutorials/index.html`。基础算例的图册在 `demo/results/basics/index.html`，运行 `python -m demo.basics` 可生成全部 14 本。脚本的默认输出位于 `demo/results/` 下各自的目录。可用 `python -m demo.1_gap_1d --help` 查看可选参数。

## 从力律选择脚本

| 模型 | 计算入口 |
| --- | --- |
| 立方弹簧 | [刚度扫参](1_cubic_1d.py) · [迭代诊断](1_cubic_1d_.py) · [两自由度耦合](1_cubic_2d.py) · [峰值](1_cubic_r.py) |
| 间隙与限位 | [单侧接触](1_gap_1d.py) · [峰值](1_gap_1d_r.py) · 三自由度双侧限位 [H=2](1_gap_3d.py) 和 [H=4](1_cubic_3d.py) |
| 摩擦与分离 | [规定法向力](1_friction_1d.py) · [扫预载](1_friction_1d_p.py) · [追踪峰值](1_friction_1d_r.py) · [切法向耦合](1_friction_2d.py) |
| 其他模型 | [四叶片集中参数模型](1_blade_lumped.py) · [转子碰摩](1_rub_2d.py) · [转子峰值与稳定性](rub_peaks.py) |
| 数值方法 | [自动微分与解析微分](compare_derivatives.py) · [时域配点与谐波增阶](harmonic_methods.py) · [折返支稳定性与灵敏度](branch_stability.py) |

保留原有脚本名。`1_cubic_3d.py` 实际计算双侧间隙。`1_rub_2d.py` 演示转子碰摩，Petrov 的两方向摩擦接触见下表。

## 进阶案例 / Studies

| Notebook | 可单独运行的计算与核验 |
| --- | --- |
| [01 · 两方向摩擦接触、分离与共振](01_contact_peaks.ipynb) | [参数峰值](contact_peaks.py) · [宽参数区间搜索](contact_wide.py) |
| [02 · 三自由度大刚度限位](02_stiff_stops.ipynb) | [多解与频响](stiff_stops.py) |
| [03 · 接触稳定性与灵敏度](03_contact_stability.ipynb) | [稳定性导数](contact_sensitivity.py) · [边界追踪](contact_boundary.py) |
| [04 · 四质量立方弹簧与孤立环](04_cubic_isola.ipynb) | [搜索孤立支](cubic_isola.py) · [多起点核验](cubic_multistart.py) · [一阶折点核验](verify_cubic_folds.py) |
| [05 · 八叶盘有限元与叶冠摩擦](05_disk_contact.ipynb) | [模型与单位](../docs/disk_contact.md) · [20 篇有限元替代算例](../papers/README.md) |

[算法实验](../docs/methods/README.md) 解释积分、导数与收敛。[逐篇复算](../papers/README.md) 给出文献参数和原文对照。
