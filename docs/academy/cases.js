window.CASES=[
 [
  "demo/01_contact_peaks.ipynb",
  "摩擦接触与分离，为什么法向共振旁又有一个切向峰？",
  "",
  "手册"
 ],
 [
  "demo/02_stiff_stops.ipynb",
  "三自由度刚性限位，为什么同一频率有五个解？",
  "",
  "手册"
 ],
 [
  "demo/03_contact_stability.ipynb",
  "同一频率有三个周期解，调高接触刚度会让哪一支更稳定？",
  "",
  "手册"
 ],
 [
  "demo/04_cubic_isola.ipynb",
  "怎样发现主支之外的孤立环？",
  "",
  "手册"
 ],
 [
  "demo/05_disk_contact.ipynb",
  "叶冠摩擦如何改变共振、耗能和稳定性",
  "",
  "手册"
 ],
 [
  "demo/basics/01_cubic_1d.ipynb",
  "立方刚度与频响",
  "",
  "手册"
 ],
 [
  "demo/basics/02_cubic_convergence.ipynb",
  "弧长重试与 Newton 迭代",
  "",
  "手册"
 ],
 [
  "demo/basics/03_cubic_2d.ipynb",
  "两自由度软化耦合",
  "",
  "手册"
 ],
 [
  "demo/basics/04_cubic_peaks.ipynb",
  "从线性峰到硬化支",
  "",
  "手册"
 ],
 [
  "demo/basics/05_gap_1d.ipynb",
  "单侧间隙的八档刚度扫频",
  "",
  "手册"
 ],
 [
  "demo/basics/06_gap_peaks.ipynb",
  "单侧间隙的共振峰追踪",
  "",
  "手册"
 ],
 [
  "demo/basics/07_double_gap_h2.ipynb",
  "三自由度双侧间隙与半波对称",
  "",
  "手册"
 ],
 [
  "demo/basics/08_double_gap_h4.ipynb",
  "三自由度双侧间隙与三次谐波",
  "",
  "手册"
 ],
 [
  "demo/basics/09_friction_1d.ipynb",
  "周期法向载荷下的摩擦与分离",
  "",
  "手册"
 ],
 [
  "demo/basics/10_friction_preload.ipynb",
  "定频扫描法向预载",
  "",
  "手册"
 ],
 [
  "demo/basics/11_friction_peaks.ipynb",
  "摩擦共振峰与最优预载",
  "",
  "手册"
 ],
 [
  "demo/basics/12_friction_2d.ipynb",
  "切向摩擦与法向运动耦合",
  "",
  "手册"
 ],
 [
  "demo/basics/13_rub_2d.ipynb",
  "转子同步碰摩",
  "",
  "手册"
 ],
 [
  "demo/basics/14_blade_lumped.ipynb",
  "四叶片环的预载扫描",
  "",
  "手册"
 ],
 [
  "demo/basics/__main__.py",
  "基础 Notebook 调度",
  "python -m demo.basics",
  "工具与调度"
 ],
 [
  "demo/basics/run.py",
  "立方刚度和响应峰值 · 01",
  "python -m demo.basics.run 01 --no-show --profile --output ../basic",
  "计算与示范"
 ],
 [
  "demo/branch_stability.py",
  "同频三解的稳定性与灵敏度",
  "python -m demo.branch_stability --output [本地路径] --no-show",
  "计算与示范"
 ],
 [
  "demo/compare_derivatives.py",
  "解析切线与自动微分",
  "python -m demo.compare_derivatives --output [本地路径] --no-show",
  "计算与示范"
 ],
 [
  "demo/contact_boundary.py",
  "开离分支与稳定边界",
  "python -m demo.contact_boundary --output [本地路径] --no-show",
  "计算与示范"
 ],
 [
  "demo/contact_peaks.py",
  "摩擦接头的切向峰与法向峰",
  "python -m demo.contact_peaks --output [本地路径] --no-show",
  "计算与示范"
 ],
 [
  "demo/contact_sensitivity.py",
  "含摩擦记忆的分支导数",
  "python -m demo.contact_sensitivity --output [本地路径] --no-show",
  "计算与示范"
 ],
 [
  "demo/contact_wide.py",
  "宽频带内的主次峰与分离",
  "python -m demo.contact_wide --output [本地路径] --no-show",
  "计算与示范"
 ],
 [
  "demo/cubic_isola.py",
  "孤立环的折点随阶次移动",
  "python -m demo.cubic_isola --output [本地路径] --no-show --refine",
  "计算与示范"
 ],
 [
  "demo/cubic_multistart.py",
  "盲搜能找全孤立环的三个解吗",
  "python -m demo.cubic_multistart",
  "计算与示范"
 ],
 [
  "demo/gap_short_arc.py",
  "极短擦边的反力和曲率",
  "python -m demo.gap_short_arc --output [本地路径]",
  "计算与示范"
 ],
 [
  "demo/harmonic_methods.py",
  "谐波平衡与时域配点的区别",
  "python -m demo.harmonic_methods",
  "计算与示范"
 ],
 [
  "demo/rub_peaks.py",
  "同步碰摩的峰值与稳定性",
  "python -m demo.rub_peaks --output [本地路径] --no-show",
  "计算与示范"
 ],
 [
  "demo/stiff_stops.py",
  "96 rad/s 截面的五个交点",
  "python -m demo.stiff_stops --output [本地路径] --no-show --refine",
  "计算与示范"
 ],
 [
  "demo/stop_balance.py",
  "单双侧限位的外部校验",
  "python -m demo.stop_balance --out [本地路径]",
  "计算与示范"
 ],
 [
  "demo/tutorials/01_cubic.ipynb",
  "立方刚度与谐波平衡",
  "",
  "手册"
 ],
 [
  "demo/tutorials/02_stiff_gap.ipynb",
  "大刚度单侧接触",
  "",
  "手册"
 ],
 [
  "demo/tutorials/03_friction.ipynb",
  "摩擦、滑移与分离",
  "",
  "手册"
 ],
 [
  "demo/tutorials/04_response_peaks.ipynb",
  "两自由度频响与峰值追踪",
  "",
  "手册"
 ],
 [
  "demo/tutorials/__main__.py",
  "入门 Notebook 调度",
  "python -m demo.tutorials",
  "工具与调度"
 ],
 [
  "demo/verify_cubic_folds.py",
  "代数判别式与四个折点",
  "python -m demo.verify_cubic_folds",
  "计算与示范"
 ],
 [
  "demo/workflow.py",
  "两自由度间隙计算流程",
  "python -m demo.workflow --output [本地路径] --no-show",
  "计算与示范"
 ],
 [
  "docs/build_guide.py",
  "文档合集生成",
  "python -m docs.build_guide",
  "工具与调度"
 ],
 [
  "docs/build_pages.py",
  "离线技术页生成",
  "python -m docs.build_pages",
  "工具与调度"
 ],
 [
  "docs/changelog.py",
  "更新记录完整性",
  "python -m docs.changelog --json",
  "工具与调度"
 ],
 [
  "docs/figures/response_atlas.py",
  "响应图集生成",
  "python -m docs.figures.response_atlas",
  "工具与调度"
 ],
 [
  "docs/methods/01_gap_integration.ipynb",
  "大刚度间隙与事件积分",
  "",
  "手册"
 ],
 [
  "docs/methods/02_sensitivity.ipynb",
  "响应灵敏度",
  "",
  "手册"
 ],
 [
  "docs/methods/03_stability.ipynb",
  "周期解的稳定性",
  "",
  "手册"
 ],
 [
  "docs/methods/04_resonance.ipynb",
  "共振峰与预载寻优",
  "",
  "手册"
 ],
 [
  "docs/methods/05_friction_events.ipynb",
  "摩擦、粘滑与分离",
  "",
  "手册"
 ],
 [
  "docs/methods/06_nonsmooth_resonance.ipynb",
  "摩擦分离时，为什么共振峰会跳过去？",
  "",
  "手册"
 ],
 [
  "docs/methods/07_event_derivatives.ipynb",
  "为什么接触力的二阶导数会消失？",
  "",
  "手册"
 ],
 [
  "docs/methods/08_cubic_isola.ipynb",
  "扫频漏掉的孤立环怎样找回来？",
  "",
  "手册"
 ],
 [
  "docs/methods/09_contact_discovery.ipynb",
  "摩擦接触中，怎样区分漏解和过早停阶？",
  "",
  "手册"
 ],
 [
  "docs/methods/10_omitted_resonance.ipynb",
  "为什么连续两次升阶都通过，还会漏掉共振？",
  "",
  "手册"
 ],
 [
  "docs/methods/11_contact_turns.ipynb",
  "折返附近，两个交点为什么会一起消失？",
  "",
  "手册"
 ],
 [
  "docs/methods/12_event_replay.ipynb",
  "时域复核也会漏掉碰撞吗？",
  "",
  "手册"
 ],
 [
  "docs/methods/13_contact_krylov.ipynb",
  "残差已很小，为什么第五次接触仍会消失？",
  "",
  "手册"
 ],
 [
  "docs/methods/14_turn_sensitivity.ipynb",
  "折返处的刚度对预载和摩擦有多敏感？",
  "",
  "手册"
 ],
 [
  "docs/methods/15_contact_family.ipynb",
  "三条周期解与一个两周期响应",
  "",
  "手册"
 ],
 [
  "docs/methods/16_contact_amplitude.ipynb",
  "快要消失的两周期解，怎样继续追？",
  "",
  "手册"
 ],
 [
  "docs/methods/17_contact_adaptive.ipynb",
  "一条几乎看不见的两周期解，算准了吗？",
  "",
  "手册"
 ],
 [
  "docs/methods/18_shroud_stick.ipynb",
  "位移几乎不变，微滑会消失吗？",
  "",
  "手册"
 ],
 [
  "docs/methods/19_sampling_phase.ipynb",
  "频响曲线上的三个峰都是真的吗？",
  "",
  "手册"
 ],
 [
  "docs/methods/20_pressure_peak.ipynb",
  "固定频率调预载，为什么会把峰值调得更高？",
  "",
  "手册"
 ],
 [
  "nhp/tools/Benchmark.py",
  "五个基础案例的两种导数",
  "python -m nhp.tools.Benchmark --jobs 1 --demo 01 05 07 09 13 --output raw",
  "计算与示范"
 ],
 [
  "papers/2001_worst_mistuning/fem.py",
  "2001 · 最坏失谐",
  "python -m papers.2001_worst_mistuning.fem",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/fem.py",
  "2003 · 接触、粘滑与分离",
  "python -m papers.2003_friction_interface.fem",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/fit_sensitivity.py",
  "制造公差如何传到峰值",
  "python -m papers.2003_friction_interface.fit_sensitivity",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/friction_boundary.py",
  "四段接触的折点与失稳",
  "python -m papers.2003_friction_interface.friction_boundary",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/friction_replay.py",
  "分离截面上的时域回放",
  "python -m papers.2003_friction_interface.friction_replay",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/friction_shooting.py",
  "间歇接触的事件射击",
  "python -m papers.2003_friction_interface.friction_shooting",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/installation.py",
  "装配过盈和动态分离",
  "python -m papers.2003_friction_interface.installation",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/mixed.py",
  "高刚度下反力回代误差",
  "python -m papers.2003_friction_interface.mixed",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/normal_shooting.py",
  "无摩擦双斑块的周期射击",
  "python -m papers.2003_friction_interface.normal_shooting",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/notebook.ipynb",
  "Petrov & Ewins · 接触、滑移与分离",
  "",
  "手册"
 ],
 [
  "papers/2003_friction_interface/period_doubling.py",
  "两周期轨道与半频分量",
  "python -m papers.2003_friction_interface.period_doubling",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/period_four.py",
  "四周期解支的独立追踪",
  "python -m papers.2003_friction_interface.period_four --orders 12 28 60",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/run.py",
  "2003 · 接触、粘滑与分离",
  "python -m papers.2003_friction_interface.run",
  "计算与示范"
 ],
 [
  "papers/2003_friction_interface/stiffness.py",
  "固定配合量下的刚度折回",
  "python -m papers.2003_friction_interface.stiffness",
  "计算与示范"
 ],
 [
  "papers/2003_time_domain_friction/fem.py",
  "2003 · 时域摩擦与微凸体",
  "python -m papers.2003_time_domain_friction.fem",
  "计算与示范"
 ],
 [
  "papers/2003_time_domain_friction/notebook.ipynb",
  "Petrov & Ewins · 时域摩擦与平面轨迹",
  "",
  "手册"
 ],
 [
  "papers/2003_time_domain_friction/run.py",
  "2003 · 时域摩擦与微凸体",
  "python -m papers.2003_time_domain_friction.run",
  "计算与示范"
 ],
 [
  "papers/2004_direct_parameters/fem.py",
  "2004 · 直接参数延拓",
  "python -m papers.2004_direct_parameters.fem",
  "计算与示范"
 ],
 [
  "papers/2004_direct_parameters/notebook.ipynb",
  "固定频率下直接延拓接触参数",
  "",
  "手册"
 ],
 [
  "papers/2004_direct_parameters/run.py",
  "2004 · 直接参数延拓",
  "python -m papers.2004_direct_parameters.run",
  "计算与示范"
 ],
 [
  "papers/2004_mistuned_contacts/fem.py",
  "2004 · 失谐与接触离散性",
  "python -m papers.2004_mistuned_contacts.fem",
  "计算与示范"
 ],
 [
  "papers/2005_response_sensitivity/fem.py",
  "2005 · 受迫响应灵敏度",
  "python -m papers.2005_response_sensitivity.fem",
  "计算与示范"
 ],
 [
  "papers/2005_response_sensitivity/notebook.ipynb",
  "摩擦阻尼器的一、二阶响应灵敏度",
  "",
  "手册"
 ],
 [
  "papers/2005_response_sensitivity/run.py",
  "2005 · 受迫响应灵敏度",
  "python -m papers.2005_response_sensitivity.run",
  "计算与示范"
 ],
 [
  "papers/2006_direct_resonance/constant.py",
  "2006 · 直接求共振",
  "python -m papers.2006_direct_resonance.constant",
  "计算与示范"
 ],
 [
  "papers/2006_direct_resonance/continuous.py",
  "采样滑移与连续滑移重平衡",
  "python -m papers.2006_direct_resonance.continuous",
  "计算与示范"
 ],
 [
  "papers/2006_direct_resonance/cubic.py",
  "2006 · 直接求共振",
  "python -m papers.2006_direct_resonance.cubic",
  "计算与示范"
 ],
 [
  "papers/2006_direct_resonance/distributed.py",
  "逐节点叶冠的轴向共振峰",
  "python -m papers.2006_direct_resonance.distributed --minimum --locus",
  "计算与示范"
 ],
 [
  "papers/2006_direct_resonance/fem.py",
  "2006 · 直接求共振",
  "python -m papers.2006_direct_resonance.fem",
  "计算与示范"
 ],
 [
  "papers/2006_direct_resonance/gap.py",
  "2006 · 直接求共振",
  "python -m papers.2006_direct_resonance.gap",
  "计算与示范"
 ],
 [
  "papers/2006_direct_resonance/notebook.ipynb",
  "摩擦、间隙和立方弹簧的共振轨迹",
  "",
  "手册"
 ],
 [
  "papers/2006_direct_resonance/optimal_preload.py",
  "GT2006-90147 Fig. 1. Local constant-load optimum from a two-arc orbit.",
  "python -m papers.2006_direct_resonance.optimal_preload --output optimum",
  "计算与示范"
 ],
 [
  "papers/2006_direct_resonance/overlay.py",
  "2006 · 直接求共振",
  "python -m papers.2006_direct_resonance.overlay",
  "计算与示范"
 ],
 [
  "papers/2006_direct_resonance/run.py",
  "2006 · 直接求共振",
  "python -m papers.2006_direct_resonance.run",
  "计算与示范"
 ],
 [
  "papers/2006_direct_resonance/separation.py",
  "2006 · 直接求共振",
  "python -m papers.2006_direct_resonance.separation",
  "计算与示范"
 ],
 [
  "papers/2007_stochastic_response/fem.py",
  "2007 · 随机响应",
  "python -m papers.2007_stochastic_response.fem",
  "计算与示范"
 ],
 [
  "papers/2007_stochastic_response/notebook.ipynb",
  "摩擦参数不确定性与二阶响应近似",
  "",
  "手册"
 ],
 [
  "papers/2007_stochastic_response/run.py",
  "2007 · 随机响应",
  "python -m papers.2007_stochastic_response.run",
  "计算与示范"
 ],
 [
  "papers/2008_peak_sensitivity/fem.py",
  "2008 · 峰值灵敏度·会议稿",
  "python -m papers.2008_peak_sensitivity.fem",
  "计算与示范"
 ],
 [
  "papers/2008_peak_sensitivity/notebook.ipynb",
  "沿共振轨迹计算接触参数灵敏度",
  "",
  "手册"
 ],
 [
  "papers/2008_peak_sensitivity/run.py",
  "2008 · 峰值灵敏度·会议稿",
  "python -m papers.2008_peak_sensitivity.run",
  "计算与示范"
 ],
 [
  "papers/2009_aeroelastic_forcing/fem.py",
  "2009 · 气动耦合失谐响应",
  "python -m papers.2009_aeroelastic_forcing.fem",
  "计算与示范"
 ],
 [
  "papers/2009_peak_sensitivity/fem.py",
  "2009 · 峰值灵敏度·期刊版",
  "python -m papers.2009_peak_sensitivity.fem",
  "计算与示范"
 ],
 [
  "papers/2009_peak_sensitivity/notebook.ipynb",
  "共振灵敏度的独立校验与波形峰扩展",
  "",
  "手册"
 ],
 [
  "papers/2009_peak_sensitivity/run.py",
  "2009 · 峰值灵敏度·期刊版",
  "python -m papers.2009_peak_sensitivity.run",
  "计算与示范"
 ],
 [
  "papers/2009_response_robustness/fem.py",
  "2009 · 响应稳健性",
  "python -m papers.2009_response_robustness.fem",
  "计算与示范"
 ],
 [
  "papers/2009_response_robustness/notebook.ipynb",
  "Petrov 2009 · 受迫响应灵敏度与鲁棒性",
  "",
  "手册"
 ],
 [
  "papers/2009_response_robustness/run.py",
  "2009 · 响应稳健性",
  "python -m papers.2009_response_robustness.run",
  "计算与示范"
 ],
 [
  "papers/2009_rotating_rig/fem.py",
  "2009 · 旋转台架与气动试验",
  "python -m papers.2009_rotating_rig.fem",
  "计算与示范"
 ],
 [
  "papers/2010_reduced_frf/fem.py",
  "2010 · 高精度降阶",
  "python -m papers.2010_reduced_frf.fem",
  "计算与示范"
 ],
 [
  "papers/2010_reduced_frf/notebook.ipynb",
  "高刚度界面的参考频响修正",
  "",
  "手册"
 ],
 [
  "papers/2010_reduced_frf/refinement.py",
  "H8 网格加密与峰位变化",
  "python -m papers.2010_reduced_frf.refinement",
  "计算与示范"
 ],
 [
  "papers/2010_reduced_frf/run.py",
  "2010 · 高精度降阶",
  "python -m papers.2010_reduced_frf.run",
  "计算与示范"
 ],
 [
  "papers/2011_flutter_energy/fem.py",
  "2011 · 颤振极限环耗能",
  "python -m papers.2011_flutter_energy.fem",
  "计算与示范"
 ],
 [
  "papers/2011_flutter_energy/notebook.ipynb",
  "Petrov · 颤振极限环与宏观滑移耗能",
  "",
  "手册"
 ],
 [
  "papers/2011_flutter_energy/run.py",
  "2011 · 颤振极限环耗能",
  "python -m papers.2011_flutter_energy.run",
  "计算与示范"
 ],
 [
  "papers/2011_multiparametric_peaks/fem.py",
  "2011 · 多参数峰值寻优",
  "python -m papers.2011_multiparametric_peaks.fem",
  "计算与示范"
 ],
 [
  "papers/2011_multiparametric_peaks/pressure.py",
  "预载沿叶冠半径再分配",
  "python -m papers.2011_multiparametric_peaks.pressure --neighbors",
  "计算与示范"
 ],
 [
  "papers/2012_friction_measurement/fem.py",
  "2012 · 摩擦参数实测与估计",
  "python -m papers.2012_friction_measurement.fem",
  "计算与示范"
 ],
 [
  "papers/2014_flutter_sensitivity/fem.py",
  "2014 · 极限环灵敏度",
  "python -m papers.2014_flutter_sensitivity.fem",
  "计算与示范"
 ],
 [
  "papers/2015_symmetry_breaking/fem.py",
  "2015 · 对称性破缺",
  "python -m papers.2015_symmetry_breaking.fem",
  "计算与示范"
 ],
 [
  "papers/2015_symmetry_breaking/notebook.ipynb",
  "负刚度转子的对称破缺与超谐波分支",
  "",
  "手册"
 ],
 [
  "papers/2015_symmetry_breaking/run.py",
  "2015 · 对称性破缺",
  "python -m papers.2015_symmetry_breaking.run",
  "计算与示范"
 ],
 [
  "papers/2016_periodic_stability/fem.py",
  "2016 · 周期解稳定性",
  "python -m papers.2016_periodic_stability.fem",
  "计算与示范"
 ],
 [
  "papers/2016_periodic_stability/notebook.ipynb",
  "受迫周期解的稳定性",
  "",
  "手册"
 ],
 [
  "papers/2016_periodic_stability/run.py",
  "2016 · 周期解稳定性",
  "python -m papers.2016_periodic_stability.run",
  "计算与示范"
 ],
 [
  "papers/2017_mistuning_sensitivity/fem.py",
  "2017 · 失谐叶盘受迫响应导数",
  "python -m papers.2017_mistuning_sensitivity.fem",
  "计算与示范"
 ],
 [
  "papers/2017_stability_sensitivity/fem.py",
  "2017 · 稳定性灵敏度",
  "python -m papers.2017_stability_sensitivity.fem",
  "计算与示范"
 ],
 [
  "papers/2017_stability_sensitivity/notebook.ipynb",
  "稳定性指数的参数灵敏度",
  "",
  "手册"
 ],
 [
  "papers/2017_stability_sensitivity/run.py",
  "2017 · 稳定性灵敏度",
  "python -m papers.2017_stability_sensitivity.run",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/bloch.py",
  "交替分离轨道的横向失稳",
  "python -m papers.2018_instability_boundary.bloch",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/branch_resolution.py",
  "谐波阶数与漏滑的分离诊断",
  "python -m papers.2018_instability_boundary.branch_resolution",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/critical_winding.py",
  "临界预压附近的伪零计数",
  "python -m papers.2018_instability_boundary.critical_winding --order 31 --solver pardiso",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/distributed_folds.py",
  "逐节点双切向接触的多根与折点",
  "python -m papers.2018_instability_boundary.distributed_folds",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/fem.py",
  "2018 · 失稳边界",
  "python -m papers.2018_instability_boundary.fem",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/full_symmetry.py",
  "八接头独立校正与横向穿越",
  "python -m papers.2018_instability_boundary.full_symmetry",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/jenkins_budget.py",
  "速度冲击后的扰动能量收支",
  "python -m papers.2018_instability_boundary.jenkins_budget",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/jenkins_feedback.py",
  "给定接头运动与结构反馈的差别",
  "python -m papers.2018_instability_boundary.jenkins_feedback",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/jenkins_impulse.py",
  "何时施加速度冲击",
  "python -m papers.2018_instability_boundary.jenkins_impulse --orders",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/jenkins_jumps.py",
  "入滑时刻的切线跃迁",
  "python -m papers.2018_instability_boundary.jenkins_jumps",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/jenkins_modes.py",
  "粘滑扰动在 0/4 阶模态空间中的传播",
  "python -m papers.2018_instability_boundary.jenkins_modes --count 4 6",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/jenkins_ring.py",
  "正压力粘滑轨道的全环扰动",
  "python -m papers.2018_instability_boundary.jenkins_ring",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/mesh_folds.py",
  "正预压下的频率折叠与网格",
  "python -m papers.2018_instability_boundary.mesh_folds",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/mesh_symmetry.py",
  "横向 +1 穿越在加密网格上的迁移",
  "python -m papers.2018_instability_boundary.mesh_symmetry",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/notebook.ipynb",
  "稳定边界和双参数曲面",
  "",
  "手册"
 ],
 [
  "papers/2018_instability_boundary/port_folds.py",
  "端口载荷方向校正同频多根",
  "python -m papers.2018_instability_boundary.port_folds --compare all",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/projected_winding.py",
  "降阶柔度的有限阶绕数检验",
  "python -m papers.2018_instability_boundary.projected_winding",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/run.py",
  "2018 · 失稳边界",
  "python -m papers.2018_instability_boundary.run",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/symmetry.py",
  "交替轨道的对称破缺分支",
  "python -m papers.2018_instability_boundary.symmetry",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/symmetry_arcs.py",
  "定频失效后继续追踪分叉轨道",
  "python -m papers.2018_instability_boundary.symmetry_arcs",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/winding.py",
  "有限双边 Hill 展开的增长指数",
  "python -m papers.2018_instability_boundary.winding",
  "计算与示范"
 ],
 [
  "papers/2018_instability_boundary/work_sensitivity.py",
  "接触功对预载的显式与隐式导数",
  "python -m papers.2018_instability_boundary.work_sensitivity",
  "计算与示范"
 ],
 [
  "papers/2018_microslip_damping/fem.py",
  "2018 · 叶根微滑模态阻尼",
  "python -m papers.2018_microslip_damping.fem",
  "计算与示范"
 ],
 [
  "papers/2019_anisotropic_modes/fem.py",
  "2019 · 单晶取向与模态导数",
  "python -m papers.2019_anisotropic_modes.fem",
  "计算与示范"
 ],
 [
  "papers/2019_anisotropic_response/fem.py",
  "2019 · 各向异性受迫响应",
  "python -m papers.2019_anisotropic_response.fem",
  "计算与示范"
 ],
 [
  "papers/2019_high_energy_rubbing/fem.py",
  "2019 · 高能碰摩",
  "python -m papers.2019_high_energy_rubbing.fem",
  "计算与示范"
 ],
 [
  "papers/2019_high_energy_rubbing/notebook.ipynb",
  "Petrov · 高能碰摩的周期响应",
  "",
  "手册"
 ],
 [
  "papers/2019_high_energy_rubbing/run.py",
  "2019 · 高能碰摩",
  "python -m papers.2019_high_energy_rubbing.run --workers 1",
  "计算与示范"
 ],
 [
  "papers/2019_static_uncertainty/fem.py",
  "2019 · 静力响应不确定性",
  "python -m papers.2019_static_uncertainty.fem",
  "计算与示范"
 ],
 [
  "papers/2020_blade_root_joint/fem.py",
  "2020 · 叶根接头建模",
  "python -m papers.2020_blade_root_joint.fem",
  "计算与示范"
 ],
 [
  "papers/2020_blade_root_joint/patches.py",
  "叶冠分区与时间采样收敛",
  "python -m papers.2020_blade_root_joint.patches",
  "计算与示范"
 ],
 [
  "papers/2022_contadyn_validation/fem.py",
  "2022 · ContaDyn 台架验证",
  "python -m papers.2022_contadyn_validation.fem",
  "计算与示范"
 ],
 [
  "papers/2022_cubic_isola/notebook.ipynb",
  "Wang 等（2022）· 四自由度立方弹簧的孤立环",
  "",
  "手册"
 ],
 [
  "papers/2022_cubic_isola/run.py",
  "2022 · Wang 等 · 四自由度立方弹簧的孤立环",
  "python -m papers.2022_cubic_isola.run",
  "计算与示范"
 ],
 [
  "papers/atlas.py",
  "论文图文汇编",
  "python -m papers.atlas --output [本地路径] --run [本地路径]",
  "工具与调度"
 ],
 [
  "papers/atlas_experiments.py",
  "论文扩展调度",
  "python -m papers.atlas_experiments --repo [本地路径] --ref 2c59903773a141125d5da08a750843673c5125fc --mesh [本地路径] --output [本地路径] --only jenkins_feedback",
  "工具与调度"
 ],
 [
  "papers/atlas_run.py",
  "论文复算调度",
  "python -m papers.atlas_run --repo [本地路径] --ref 2c59903773a141125d5da08a750843673c5125fc --mesh [本地路径] --output [本地路径]",
  "工具与调度"
 ],
 [
  "papers/build.py",
  "论文阅读器生成",
  "python -m papers.build",
  "工具与调度"
 ],
 [
  "papers/fem.py",
  "统一叶盘有限元调度",
  "python -m papers.fem --paper 2001_worst_mistuning",
  "工具与调度"
 ],
 [
  "papers/geometry.py",
  "2010 · 高精度降阶",
  "python -m papers.geometry",
  "计算与示范"
 ],
 [
  "papers/source_pages.py",
  "原文页导出与缺页保护",
  "python -m papers.source_pages 2010_reduced_frf output\\pdf\\targets.pdf",
  "工具与调度"
 ],
 [
  "research/blade_contact/axial.py",
  "轴向自由度与线搜索失败",
  "python -m research.blade_contact.axial",
  "计算与示范"
 ],
 [
  "research/blade_contact/figures.py",
  "叶片接触数据重绘",
  "python -m research.blade_contact.figures",
  "工具与调度"
 ],
 [
  "research/blade_contact/modes.py",
  "叶根质量模型如何影响燕尾连接的固有频率？",
  "python -m research.blade_contact.modes dovetail research/blade_contact/results/FE_Reduced_Model.mat",
  "计算与示范"
 ],
 [
  "research/blade_contact/report.py",
  "叶片接触报告生成",
  "python -m research.blade_contact.report",
  "工具与调度"
 ],
 [
  "research/blade_contact/run.py",
  "叶片连接处的周期载荷",
  "python -m research.blade_contact.run --check-path",
  "计算与示范"
 ],
 [
  "research/blade_contact/study.py",
  "三维叶片摩擦与预载扫描",
  "python -m research.blade_contact.study all",
  "计算与示范"
 ],
 [
  "research/contact_branches/run.py",
  "同一频率下的三个周期解",
  "python -m research.contact_branches.run",
  "计算与示范"
 ],
 [
  "research/cuda_fem/benchmark.py",
  "三维有限元装配误差 · 02",
  "python -m research.cuda_fem.benchmark --case rotor --repeat 4",
  "计算与示范"
 ],
 [
  "research/cuda_fem/correction_order.py",
  "降阶基中的惯性修正 · 01",
  "python -m research.cuda_fem.correction_order --figure ../correction.svg",
  "计算与示范"
 ],
 [
  "research/cuda_fem/harmonics.py",
  "18 叶模型的逐阶反力 · 02",
  "python -m research.cuda_fem.harmonics",
  "计算与示范"
 ],
 [
  "research/cuda_fem/reduction_benchmark.py",
  "Craig–Bampton 降阶对照",
  "python -m research.cuda_fem.reduction_benchmark --case both --repeat 3",
  "计算与示范"
 ],
 [
  "research/cuda_fem/run.py",
  "线性降阶与非线性端口 · 02",
  "python -m research.cuda_fem.run",
  "计算与示范"
 ],
 [
  "research/cuda_fem/warp_contact.py",
  "接触力及方向导数复核 · 01",
  "python -m research.cuda_fem.warp_contact --device cpu --repeat 3",
  "计算与示范"
 ],
 [
  "research/cuda_fem/warp_distributed.py",
  "叶冠多点接触的 Newton 迭代 · 02",
  "python -m research.cuda_fem.warp_distributed --device cpu --repeat 3 --compare",
  "计算与示范"
 ],
 [
  "research/cuda_fem/warp_distributed_scale.py",
  "合成双切向接触的规模变化 · 01",
  "python -m research.cuda_fem.warp_distributed_scale --device cpu --repeat 3 --compare",
  "计算与示范"
 ],
 [
  "research/cuda_fem/warp_static.py",
  "静力求解的独立残差 · 01",
  "python -m research.cuda_fem.warp_static --device cpu --repeat 3",
  "计算与示范"
 ],
 [
  "research/cuda_fem/warp_t4.py",
  "02 · T4 梁的矩阵自由 PCG",
  "python -m research.cuda_fem.warp_t4 --device cpu --repeat 3",
  "计算与示范"
 ],
 [
  "research/full_annulus/academic.py",
  "交换周期约束主从面会改变多少？",
  "python -m research.full_annulus.academic",
  "计算与示范"
 ],
 [
  "research/full_annulus/academic_plot.py",
  "18 扇区模型的哪条频率曲线变化明显？",
  "python -m research.full_annulus.academic_plot",
  "计算与示范"
 ],
 [
  "research/full_annulus/fw05.py",
  "FW05 的接缝误差集中在哪里？",
  "python -m research.full_annulus.fw05",
  "计算与示范"
 ],
 [
  "research/full_annulus/td45.py",
  "TD‑45 的叶根界面两侧是否贴合？",
  "python -m research.full_annulus.td45",
  "计算与示范"
 ],
 [
  "research/full_annulus/td45_plot.py",
  "22 份扇区拼接后能否闭合？",
  "python -m research.full_annulus.td45_plot",
  "计算与示范"
 ],
 [
  "research/interface_reduction/run.py",
  "五模态截断与峰频恢复",
  "python -m research.interface_reduction.run",
  "计算与示范"
 ],
 [
  "research/mistuning/adaptive_sweep.py",
  "整环扫频的自适应加点",
  "python -m research.mistuning.adaptive_sweep --solver pardiso --band first --limit 36 --output ../runs/adaptive/sweep.npz",
  "计算与示范"
 ],
 [
  "research/mistuning/aero.py",
  "TD-45 单叶气动复刚度",
  "python -m research.mistuning.aero",
  "计算与示范"
 ],
 [
  "research/mistuning/ahmed.py",
  "双侧叶冠试验",
  "python -m research.mistuning.ahmed",
  "计算与示范"
 ],
 [
  "research/mistuning/arrangement.py",
  "重排 22 片叶片后，峰值落在哪个范围？",
  "python -m research.mistuning.arrangement --solver pardiso --seed 67045 --count 8 --mapped --output ../runs/arrange/layouts.npz",
  "计算与示范"
 ],
 [
  "research/mistuning/blisk20.py",
  "静止叶盘的第一族模态如何复核？",
  "python -m research.mistuning.blisk20 ../inputs/blisk20 --stationary --solver pardiso",
  "计算与示范"
 ],
 [
  "research/mistuning/botto.py",
  "双燕尾自由衰减",
  "python -m research.mistuning.botto",
  "计算与示范"
 ],
 [
  "research/mistuning/botto_fe.py",
  "双燕尾接头的两个边界",
  "python -m research.mistuning.botto_fe",
  "计算与示范"
 ],
 [
  "research/mistuning/botto_friction.py",
  "双燕尾接触的驻波近似",
  "python -m research.mistuning.botto_friction",
  "计算与示范"
 ],
 [
  "research/mistuning/botto_path.py",
  "窄接触区间的事件追踪",
  "python -m research.mistuning.botto_path",
  "计算与示范"
 ],
 [
  "research/mistuning/botto_ritz.py",
  "接触弹簧撤除后的弯曲模态",
  "python -m research.mistuning.botto_ritz",
  "计算与示范"
 ],
 [
  "research/mistuning/botto_static.py",
  "燕尾槽静接触与截断误差",
  "python -m research.mistuning.botto_static",
  "计算与示范"
 ],
 [
  "research/mistuning/campbell.py",
  "五叶转速交点复核",
  "python -m research.mistuning.campbell",
  "计算与示范"
 ],
 [
  "research/mistuning/check_impeller_arc.py",
  "折点附近的两个截面根",
  "python -m research.mistuning.check_impeller_arc --output [本地路径]",
  "计算与示范"
 ],
 [
  "research/mistuning/compare.py",
  "对照逐频求解与极点展开",
  "python -m research.mistuning.compare wheel",
  "计算与示范"
 ],
 [
  "research/mistuning/contact.py",
  "材料与预压失谐同时出现时，响应如何变化？",
  "python -m research.mistuning.contact",
  "计算与示范"
 ],
 [
  "research/mistuning/contact_inventory.py",
  "同频的六个谐波平衡候选能通过周期打靶吗？",
  "python -m research.mistuning.contact_inventory ../runs/trial97/trial97.npz ../runs/trial169/trial169.npz ../runs/trial182/trial182.npz --hz 3228 --order 3 --extrema --modes 48",
  "计算与示范"
 ],
 [
  "research/mistuning/contact_path.py",
  "同一条延拓路径如何多次穿过固定频率？",
  "python -m research.mistuning.contact_path --trial 97 --order 3 --split-grazing --hz 3222 3225 3228 3236.34 3240 3259.8345 --verify --output ../runs/trial97/trial97.npz",
  "计算与示范"
 ],
 [
  "research/mistuning/contact_slice.py",
  "窄窗口的交点数如何随谐波截断变化？",
  "python -m research.mistuning.contact_slice --orders 3 5 9 --window narrow --verify",
  "计算与示范"
 ],
 [
  "research/mistuning/contact_starts.py",
  "同一截面增加初值能找到多少不同的根？",
  "python -m research.mistuning.contact_starts --limit 24",
  "计算与示范"
 ],
 [
  "research/mistuning/contact_survey.py",
  "均匀预压下，两种临界点算法相差多少？",
  "python -m research.mistuning.contact_survey --hz 2690 2700 2710 --orders 3 5 --shifts -1 --baseline",
  "计算与示范"
 ],
 [
  "research/mistuning/contact_window.py",
  "擦边与折点的间隔小到什么程度？",
  "python -m research.mistuning.contact_window --window narrow --order 5 --modes 48",
  "计算与示范"
 ],
 [
  "research/mistuning/dgen380.py",
  "DGEN 380 光学探头互校",
  "python -m research.mistuning.dgen380",
  "计算与示范"
 ],
 [
  "research/mistuning/diamond.py",
  "35 ms 窗宽下，瞬态模型如何改变峰频预测？",
  "python -m research.mistuning.diamond ../inputs/ramp.db --sigma 0.035",
  "计算与示范"
 ],
 [
  "research/mistuning/diamond_timing.py",
  "两个探头是否指向同一叶片？",
  "python -m research.mistuning.diamond_timing ../inputs/ramp.db",
  "计算与示范"
 ],
 [
  "research/mistuning/impeller.py",
  "航空燃机离心叶轮",
  "python -m research.mistuning.impeller",
  "计算与示范"
 ],
 [
  "research/mistuning/impeller_h97.py",
  "H97 · 四个高刚度截面的全场复核",
  "python -m research.mistuning.impeller_h97 [本地路径] --verify --solver pardiso",
  "计算与示范"
 ],
 [
  "research/mistuning/impeller_joint.py",
  "H7 · 从开闭滑移到近似粘着",
  "python -m research.mistuning.impeller_joint [本地路径] --verify --solver pardiso --order 7 --preload 0 1.5 4 10 40 --samples 4096 65536",
  "计算与示范"
 ],
 [
  "research/mistuning/impeller_mass.py",
  "附加惯量怎样改变叶轮的峰值",
  "python -m research.mistuning.impeller_mass --solver pardiso --mass-g 1 --points 21 --output ../runs/mass-samples/inertia.npz",
  "计算与示范"
 ],
 [
  "research/mistuning/impeller_order_arc.py",
  "从 H97 出发，绕折点回到另一个 H97 解",
  "python -m research.mistuning.impeller_order_arc [本地路径] --csv [本地路径]",
  "计算与示范"
 ],
 [
  "research/mistuning/impeller_response.py",
  "TD-13 预应力叶轮频响",
  "python -m research.mistuning.impeller_response --solver pardiso --adjust --mass exact --case nonlinear --direct",
  "计算与示范"
 ],
 [
  "research/mistuning/impeller_stiffness.py",
  "TD‑13 在 H15 下的法向峰力如何变化？",
  "python -m research.mistuning.impeller_stiffness ports --order 15 --preload 0 1.5 40 --samples 16384 --polish",
  "计算与示范"
 ],
 [
  "research/mistuning/impeller_transfer.py",
  "从 H96 到 H97，再返回",
  "python -m research.mistuning.impeller_transfer [本地路径] --start lower --csv [本地路径]",
  "计算与示范"
 ],
 [
  "research/mistuning/layout_batch.py",
  "08 · 22 叶失谐排列的降阶筛选与全场复核",
  "python -m research.mistuning.layout_batch --solver pardiso --count 8 --chunk 4 --model mapped --seed 67045 --interpolate --output ../layout.npz",
  "计算与示范"
 ],
 [
  "research/mistuning/lp350.py",
  "94 叶汽轮机",
  "python -m research.mistuning.lp350 research/mistuning/results/lp350.xml --gain",
  "计算与示范"
 ],
 [
  "research/mistuning/lp380.py",
  "380 MW 汽轮机末级 53 叶",
  "python -m research.mistuning.lp380",
  "计算与示范"
 ],
 [
  "research/mistuning/material_layout.py",
  "换位排序对预应力重算敏感吗",
  "python -m research.mistuning.material_layout --solver pardiso --check",
  "计算与示范"
 ],
 [
  "research/mistuning/peak_gradient.py",
  "局部梯度能预测整片换位吗",
  "python -m research.mistuning.peak_gradient --solver pardiso --swaps --check",
  "计算与示范"
 ],
 [
  "research/mistuning/pressure.py",
  "Rotor 67 压力映射",
  "python -m research.mistuning.pressure",
  "计算与示范"
 ],
 [
  "research/mistuning/radial.py",
  "实测径流涡轮叶片导纳",
  "python -m research.mistuning.radial --full",
  "计算与示范"
 ],
 [
  "research/mistuning/rig_measurements.py",
  "台架测量的留出误差",
  "python -m research.mistuning.rig_measurements",
  "计算与示范"
 ],
 [
  "research/mistuning/rotating.py",
  "激励沿相反方向传播时，峰值和叶号会改变吗？",
  "python -m research.mistuning.rotating --solver pardiso --mapped",
  "计算与示范"
 ],
 [
  "research/mistuning/rotor_controls.py",
  "负荷映射、旋转和热态振型分别影响多少？",
  "python -m research.mistuning.rotor_controls --solver pardiso",
  "计算与示范"
 ],
 [
  "research/mistuning/rotor_material.py",
  "Rotor 67 叶片弹性模量",
  "python -m research.mistuning.rotor_material --solver pardiso",
  "计算与示范"
 ],
 [
  "research/mistuning/rotor_rebalance.py",
  "复制调谐位移能恢复失谐后的静平衡吗？",
  "python -m research.mistuning.rotor_rebalance --solver pardiso",
  "计算与示范"
 ],
 [
  "research/mistuning/rotor_reference.py",
  "一个指定频率的叶片柱图会低估峰值多少？",
  "python -m research.mistuning.rotor_reference",
  "计算与示范"
 ],
 [
  "research/mistuning/so3.py",
  "SO-3 轴流压气机原始叶尖定时",
  "python -m research.mistuning.so3",
  "计算与示范"
 ],
 [
  "research/mistuning/so3_peaks.py",
  "SO-3 高速实测峰值",
  "python -m research.mistuning.so3_peaks",
  "计算与示范"
 ],
 [
  "research/mistuning/steam.py",
  "汽轮机末级叶冠实测",
  "python -m research.mistuning.steam --figures",
  "计算与示范"
 ],
 [
  "research/mistuning/verify.py",
  "降阶叶尖响应的逐频全阶检验",
  "python -m research.mistuning.verify --output ../runs/verify/checks.jsonl --solver pardiso",
  "计算与示范"
 ],
 [
  "research/mistuning/wheel.py",
  "13 叶涡轮增压器的实测失谐",
  "python -m research.mistuning.wheel --raw",
  "计算与示范"
 ],
 [
  "research/sector_mesh/benchmark.py",
  "转子接触的有限元与谐波求解",
  "python -m research.sector_mesh.benchmark",
  "计算与示范"
 ],
 [
  "research/sector_mesh/run.py",
  "扇区模态与存档频率",
  "python -m research.sector_mesh.run --plot",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/adjoint.py",
  "H8 测点误差",
  "python -m research.sparse_solvers.adjoint --nx 24 --width 4 --loads 3 --repeat 3",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/campaign.py",
  "分区 Schur 调度与逐列校验",
  "python -m research.sparse_solvers.campaign schur --execute 2c59903773a141125d5da08a750843673c5125fc",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/compensated.py",
  "百万维热环的两列微小增量",
  "python -m research.sparse_solvers.compensated --size 1048576 --device cpu",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/compliance.py",
  "同位自柔度预警",
  "python -m research.sparse_solvers.compliance --device cpu --spring 1e-12 --rtol 1e-4 1e-6 --repeat 3",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_adaptive.py",
  "加密、种子重试与二周期截面",
  "python -m research.sparse_solvers.contact_adaptive --section-krylov-order 15 --retry-seed --targets 45.65675 45.65660 45.656549",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_amplitude.py",
  "以振幅为参数追踪局部解",
  "python -m research.sparse_solvers.contact_amplitude --orders 479 607 735 863 --targets 45.65675 45.65665 45.6566",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_branch.py",
  "比较不同阶数的分支根",
  "python -m research.sparse_solvers.contact_branch --case 7 --orders 8 15 31",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_discovery.py",
  "升阶查找未捕捉的接触状态",
  "python -m research.sparse_solvers.contact_discovery --orders 95 127 159 191 223 255 287 319 351 --targets 562.6 562.645 --audit",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_duration.py",
  "极短滑移的事件历程",
  "python -m research.sparse_solvers.contact_duration --target 562.6 --samples 512 --difference",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_family.py",
  "同一刚度下找到了几条分支",
  "python -m research.sparse_solvers.contact_family --targets 34 38 40 42 44 46 48 50 55 60 --interval 44 46 --double 48 47 46.5 46.25 46 45.9 45.8 45.75 45.7 45.675",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_harmonics.py",
  "五千节点的接触投影",
  "python -m research.sparse_solvers.contact_harmonics --nodes 5000 --frequencies 1.4 --amplitudes 1 --preloads -1 0.15 3 --skip-full --profile --repeat 2",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_limits.py",
  "从两侧逼近 H383 的局部折返 · 收紧交点容差",
  "python -m research.sparse_solvers.contact_limits --order 383 --targets 4453.5 4454.4 4454.65 --krylov-order 95",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_order.py",
  "升阶后还能跟住接触解吗",
  "python -m research.sparse_solvers.contact_order --orders 1 3 5 9 15 23 31 --frequencies 0.7 1.4 2.1 --preloads -1 0.15 0.5 3 --compare-starts",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_precision.py",
  "高刚度会把多小的位移差放大",
  "python -m research.sparse_solvers.contact_precision --common 0 1.5 --stiffness 1e14 1e15 1e16",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_prediction.py",
  "低阶预测的代价和精度",
  "python -m research.sparse_solvers.contact_prediction --orders 3 4 5 7 11 23 --frequencies 0.7 1.4 2.1 --preloads 0.15 0.35 0.5 --refine --compare-starts",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_refinement.py",
  "谐波加密后的分支匹配",
  "python -m research.sparse_solvers.contact_refinement --orders 95 127 159 191 223 255 287 319 351 --targets 562.6 562.645 --confirmations 1",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_resonance.py",
  "共振附近的阶次探测",
  "python -m research.sparse_solvers.contact_resonance --frequency 7.3 13.3 19.3 25.3 31.3 --damping 0.0001 --probe 0 16 32",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_shooting.py",
  "时域射击与局部稳定性",
  "python -m research.sparse_solvers.contact_shooting --case 31 --stiffness 560 562.6 570 --difference",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_survey.py",
  "沿刚度跟踪折返与接触",
  "python -m research.sparse_solvers.contact_survey --omega 1.4 --preload 0.15 --bounds 316.23 950 --step 0.0003 --limit 900 --orders 95 127 159 191 223 --transfer --gradient --time-turn",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_validation.py",
  "目标截面上的独立验证",
  "python -m research.sparse_solvers.contact_validation --omega 1.4 --preload 0.15 --targets 562.6 562.645 562.67 --ceiling 511 --margin-factor 1 --krylov-order 95 --difference",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/contact_window.py",
  "局部频率窗口与接触峰值",
  "python -m research.sparse_solvers.contact_window --omega 1.4075 --preload 0.1425 --targets 840 840.1004807107535 840.2 --ceiling 319",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/elasticity.py",
  "H8 悬臂梁",
  "python -m research.sparse_solvers.elasticity --device cpu --nx 24 --width 4 --loads 3 --additive --repeat 3",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/gyro.py",
  "陀螺矩阵的频率响应",
  "python -m research.sparse_solvers.gyro --methods Static-SuperLU Static-PARDISO-1 Batch-SuperLU Batch-PARDISO-1 --block 5 --rtol 3e-9 --response-rtol 1e-7 --maxiter 32 --repeat 4",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/industrial.py",
  "工业静力与传热",
  "python -m research.sparse_solvers.industrial nasa4704 --methods CPU-J SuperLU PARDISO-1 --repeat 3",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/layered.py",
  "派生钢轨模型",
  "python -m research.sparse_solvers.layered --section 79841 --layers 8 --threads 1 --methods CPU-V --repeat 3",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/load_reuse.py",
  "局部变载时初值为何拖慢迭代",
  "python -m research.sparse_solvers.load_reuse --size 120",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/m3e.py",
  "两千万维稀疏矩阵 · 1500 步预算",
  "python -m research.sparse_solvers.m3e Utemp20m --methods CPU-Checked --trace --maxiter 16 --interval 1 --rtol 1e-8",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/max_stand.py",
  "瞬态热结构算例的传感器误差",
  "python -m research.sparse_solvers.max_stand --methods SuperLU PARDISO-1 --steps 360 --repeat 3",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/penalty.py",
  "罚刚度与反力的数值抵消",
  "python -m research.sparse_solvers.penalty CPU-CG CPU-J SuperLU PARDISO-1",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/reservoir.py",
  "Guenda 节点邻域与首层预算",
  "python -m research.sparse_solvers.reservoir --device cpu --seeds 0 1908733 3817465 --radius 8 --repeat 2",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/reservoir_schur.py",
  "气藏主子块",
  "python -m research.sparse_solvers.reservoir_schur --seeds 0 --radius 8 --parts 2 --methods Nodal SuperLU-Symmetric Schur-Principal --loads 4 --cache-kib 0 1024 8192 --probe --repeat 2",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/reuse_benchmark.py",
  "分层求解的重复使用",
  "python -m research.sparse_solvers.reuse_benchmark --repeat 4",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/run.py",
  "矩阵谱与迭代误差",
  "python -m research.sparse_solvers.run spectrum --methods CPU-CG CPU-J SuperLU PARDISO-1 --repeat 3",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/schur.py",
  "分区悬臂实体",
  "python -m research.sparse_solvers.schur --manufactured --loads 12 --idle 1 --layout first --cache-kib 0 512 --pilot --methods Schur --batch-size 1 4 12 --repeat 3",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/sequence_benchmark.py",
  "稀疏矩阵序列中的分解复用",
  "python -m research.sparse_solvers.sequence_benchmark --case nasa4704 --backend pardiso --repeat 4",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/spring_balance.py",
  "硬弹簧接头的平衡重算",
  "python -m research.sparse_solvers.spring_balance --maxiter 512",
  "计算与示范"
 ],
 [
  "research/sparse_solvers/verification.py",
  "弱模态、实体近零空间和弹簧内力",
  "python -m research.sparse_solvers.verification",
  "计算与示范"
 ],
 [
  "research/stiff_contact/grazing.py",
  "擦碰附近，平衡与平均力误差",
  "python -m research.stiff_contact.grazing --csv [本地路径]",
  "计算与示范"
 ],
 [
  "research/stiff_contact/grazing_double.py",
  "两周期解的局部稳定性",
  "python -m research.stiff_contact.grazing_double --digits 75 --asymmetry 0.001 0.1 0.5 0.61 0.62 0.7",
  "计算与示范"
 ],
 [
  "research/stiff_contact/grazing_four.py",
  "四周期解失去一次接触",
  "python -m research.stiff_contact.grazing_four",
  "计算与示范"
 ],
 [
  "research/stiff_contact/run.py",
  "接触变硬后为何需要事件积分",
  "python -m research.stiff_contact.run",
  "计算与示范"
 ]
];
