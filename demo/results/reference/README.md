# 可复核的结果快照

[主页](../../../README.md) · [算例与参数](../../../docs/examples.md)

这里保存文档引用的小型结果。正常运行会写入 `demo/results/<算例名>/`，可以与本目录对照。论文图表与系数则在 `examples/<论文目录>/results/`。

| 数据 | 生成入口与核验范围 |
| --- | --- |
| [工作流图](workflow.png) · [解析峰值](peaks.csv) · [自动微分峰值](peaks_ad.csv) | `python -m demo.workflow --derivatives analytic --no-show`，再把 `analytic` 改为 `ad`。两条扫频各 90 点，六个校正峰的最大幅值差为 $8.89\times10^{-16}$ 以内 |
| [微分精度与耗时](derivatives/summary.csv) · [逐次计时](derivatives/timings.csv) · [图](derivatives/comparison.png) | `python -m demo.compare_derivatives --repeat 11 --no-show`。2026-12-17 单线程 CPU 结果，[方法和环境](../../../docs/derivatives.md) |
| [间隙峰](gap_resonance.png) · [摩擦峰](friction_resonance.png) | `demo.1_gap_1d_r` 与 `demo.1_friction_1d_r` 的解析后端，见[算例说明](../../../docs/examples.md) |
| [高刚度扫频 AD](gap_ad.csv) · [解析](gap_analytic.csv) | `demo.1_gap_1d` 的两套事件积分结果，来自 2026-12-13 基线。[接触窗检查](../../../docs/gap_1d_solver.md) |
| [矩阵接入](fe_branch.csv) | 2026-12-13 小型教学矩阵的频响，[模型与复跑方法](../../../docs/fem.md) |
