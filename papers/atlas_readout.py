"""Condition-matched examples for the paper atlas. Read only freshly verified CSVs."""

import math
from statistics import fmean

from .atlas_audit import number, read_csv
from .atlas_run import require


def select(data, **settings):
    def matches(row):
        for key, val in settings.items():
            if isinstance(val, str):
                if row[key] != val:
                    return False
            elif not math.isclose(number(row[key]), val, rel_tol=1e-10, abs_tol=1e-12):
                return False
        return True

    found = [r for r in data if matches(r)]
    require(found, f"Missing operating point {settings}")
    return found


def point(data, **settings):
    found = select(data, **settings)
    require(len(found) == 1, f"Ambiguous operating point {settings}")
    return found[0]


def show(row, key, precision=5):
    return f"{number(row[key]):.{precision}g}"


def values(rows, key, precision=5):
    return "、".join(show(r, key, precision) for r in rows)


def strongest(data, key):
    return max(data, key=lambda r: number(r[key]))


def weakest(data, key):
    return min(data, key=lambda r: number(r[key]))


def fe_text(name, read):
    if name == "2001_worst_mistuning":
        data = read("worst")
        text = []
        for hz in (2700, 2800):
            r = strongest(select(data, frequency_Hz=hz, H=5), "direct_ratio")
            percent = (number(r["direct_ratio"]) - 1) * 100
            text.append(f"{hz} Hz 下 {r['pattern']} 的最大放大为 {percent:.2f}%")
        return "按 H5 复解，" + "，".join(text) + "。固定排列的排名需要随频率复核。"
    if name == "2003_friction_interface":
        r = read("friction_peaks")
        return f"μ 依次取 {values(r, 'mu')} 时，首峰幅值分别为 {values(r, 'axial_um')} µm。应连同滑移时间占比一起判断摩擦对峰值的影响。"
    if name == "2003_time_domain_friction":
        r = select(read("refinement"), steps=10000, modes_per_sector=24)
        pairs = [point(r, preload_N=p, mu=u) for p, u in [(0.5, 0), (0.5, 0.3), (0.05, 0.3)]]
        return f"每节径 24 模态、10,000 步时，从无摩擦到 μ = 0.3，再将预压从 0.50 减到 0.05 N，最大跳量依次为 {values(pairs, 'max_jump_um')} µm。"
    if name == "2004_direct_parameters":
        peak = strongest(read("parameters"), "loss_uJ")
        return f"所有采样点中，最大接头功出现在 {show(peak, 'Hz')} Hz、{show(peak, 'p_N')} N，此处轴向幅为 {show(peak, 'axial_um')} µm。"
    if name == "2004_mistuned_contacts":
        r = read("mistuning")
        a, b = [strongest(select(r, frequency_Hz=f), "ratio") for f in (2700, 2800)]
        return f"2700 与 2800 Hz 的最大响应分别落在第 {a['blade']}、{b['blade']} 片，幅值比分别为 {show(a, 'ratio')} 与 {show(b, 'ratio')}。"
    if name == "2005_response_sensitivity":
        r = max(read("sensitivity"), key=lambda row: abs(number(row["normalized"])))
        return f"本次频率网格上，最大绝对归一化导数对应 {show(r, 'Hz')} Hz 的 {r['parameter']}，带符号值为 {show(r, 'normalized')}。这反映局部小扰动。"
    if name == "2006_direct_resonance":
        rows = read("backbone")
        best = weakest(rows, "axial_um")
        ordered = sorted(rows, key=lambda r: number(r["p_N"]))
        return f"从最小到最大预压，首峰先经过低谷再回升。两端和谷底的轴向幅按预压顺序为 {values([ordered[0], best, ordered[-1]], 'axial_um')} µm。"
    if name == "2007_stochastic_response":
        r = read("stochastic")
        a, b = [strongest(select(r, mean_p_N=p), "order") for p in (0.50, 0.085)]
        return f"以各自最高阶重算值为参照，0.50 N 和 0.085 N 下的一阶标准差偏差分别为 {show(a, 'sd_bias_percent')}% 和 {show(b, 'sd_bias_percent')}%。第二档更靠近接头开离边界。"
    if name == "2008_peak_sensitivity":
        r = sorted(select(read("peak_derivatives"), parameter="n0"), key=lambda x: number(x["p_N"]))
        cuts = [(a, b) for a, b in zip(r, r[1:]) if number(a["dA_dp"]) < 0 <= number(b["dA_dp"])]
        require(cuts, "No stationary interval")
        a, b = cuts[0]
        return f"峰幅对预压的导数首次由负变为非负，落在 {show(a, 'p_N')} 至 {show(b, 'p_N')} N 的采样区间。要精确定位仍需在区间内求根。"
    if name == "2009_aeroelastic_forcing":
        r = select(read("peaks"), scatter=0.75, aero="True")
        a, b = [point(r, eo=e) for e in (3, -3)]
        return f"附加质量散布 75% 且含气动项时，+3 与 −3 阶行波的峰幅为 {values([a, b], 'max_um')} µm，相对各自调谐基准的比值为 {values([a, b], 'ratio')}。"
    if name == "2009_peak_sensitivity":
        r = sorted(read("crossings"), key=lambda a: number(a["rank"]))
        return f"同频截面找到 {len(r)} 个交点，法向跳量依次为 {values(r, 'normal_jump_um')} µm。单片轴向基幅仅为 {values(r, 'axial_um')} µm。"
    if name == "2009_response_robustness":
        r = read("robustness")
        a, b = strongest(r, "nominal_um"), weakest(r, "sampled_R")
        return f"标称峰在 {show(a, 'hz')} Hz，最低样本稳健性 {show(b, 'sampled_R')}% 在 {show(b, 'hz')} Hz。仅检查最高振幅处会忽略其他敏感频率。"
    if name == "2009_rotating_rig":
        data = read("rig")
        result = []
        for eo in (7, 5):
            r = select(data, eo=eo)
            u, v = [
                100 * fmean(number(x[key]) for x in r)
                for key in ("relative_clock", "relative_tracked")
            ]
            result.append(f"{eo} 阶由 {u:.3f}% 降至 {v:.3f}%")
        return "由匀速时钟改为角度拟合后，平均相对误差在 " + "，".join(result) + "。"
    if name == "2010_reduced_frf":
        r = select(read("frf"), modes=24)
        a, b = [strongest(select(r, reference_correction=c), "error") for c in ("False", "True")]
        return f"每个空间阶次保留 24 模态，六个频点上的最大相对误差由 {show(a, 'error')} 变为 {show(b, 'error')}。两者均与同一全阶参考比较。"
    if name == "2011_flutter_energy":
        r = select(read("energy"), Hz=2700)
        a, b = strongest(r, "friction_uJ"), weakest(r, "axial_um")
        return f"在 2700 Hz 的离散预压上，最大摩擦功对应 {show(a, 'p_N')} N，最小轴向响应对应 {show(b, 'p_N')} N。"
    if name == "2011_multiparametric_peaks":
        r = read("refinement")
        low, high = point(r, modes=24, h=3), point(r, modes=48, h=15)
        return f"从 24 模态 H3 到 48 模态 H15，最优预压为 {values([low, high], 'p_N')} N，对应峰幅为 {values([low, high], 'axial_um')} µm。比较两级时两种截断都变了。"
    if name == "2012_friction_measurement":
        r = read("identification")
        data = [point(r, case=k) for k in ("Nominal", "Fit μ", "Fit μ and k")]
        return f"依次采用经验参数、只校准 μ、同时校准 μ 和 kₜ，峰幅为 {values(data, 'axial_um')} µm，峰频为 {values(data, 'Hz', 6)} Hz。"
    if name == "2014_flutter_sensitivity":
        r = select(read("flutter"), gamma=0.01)
        a, b = point(r, branch="small"), point(r, branch="large")
        return f"净负阻尼比 1% 时，两条时域轨道的基幅为 {values([a, b], 'time_first_um')} µm，截面乘子为 {values([a, b], 'multiplier')}。乘子模大于 1 表示扰动在该方向放大。"
    if name == "2015_symmetry_breaking":
        r = read("order")
        a, b = weakest(r, "order"), strongest(r, "order")
        return f"H{a['order']} 和 H{b['order']} 的临界载荷分别为 {values([a, b], 'critical_N', 7)} N。需先检查临界位置随谐波阶变化，再据此选择切支初值。"
    if name == "2016_periodic_stability":
        data = sorted(
            select(read("verification"), frequency_Hz=3240), key=lambda r: number(r["y1_um"])
        )
        bad = sum(number(x["rho"]) > 1 for x in data)
        return f"按法向基幅排序，3240 Hz 三解的谱半径为 {values(data, 'rho', 6)}，其中 {bad} 个大于 1。"
    if name == "2017_mistuning_sensitivity":
        d = select(read("sensitivity"), blade=1)
        a, b = [point(d, frequency_Hz=f) for f in (2700, 2800)]
        return f"相同失谐方向下，第 1 片的 2700 与 2800 Hz 导数分别为 {values([a, b], 'dA_ds_um_per_pp')} µm/百分点。符号记录了响应改变的方向。"
    if name == "2017_stability_sensitivity":
        r = max(read("sensitivity"), key=lambda x: abs(number(x["drho_dp"])))
        return f"网格中绝对导数最大的位置在预压 {show(r, 'preload_N', 7)} N，解析与差分结果分别为 {show(r, 'drho_dp', 8)} 和 {show(r, 'central_difference', 8)} N⁻¹。"
    if name == "2018_instability_boundary":
        r = sorted(
            select(read("boundary"), branch="meeting"), key=lambda x: number(x["frequency_Hz"])
        )
        return f"两端会合的频率为 {values(r, 'frequency_Hz', 6)} Hz，对应预压为 {values(r, 'preload_N')} N。"
    if name == "2018_microslip_damping":
        r = select(read("damping"), mu=0.3, kt_N_um=0.1)
        vals = [strongest(select(r, sliders=n), "eta") for n in (1, 64)]
        return f"固定 μ = 0.3 和总刚度 0.10 N/µm，1 个和 64 个滑块的最大采样损耗因子为 {values(vals, 'eta')}，分别出现在 {values(vals, 'axial_um')} µm。"
    if name == "2019_anisotropic_modes":
        r = select(read("orientation"), mode=1)
        a, b = point(r, angle_deg=0), point(r, angle_deg=45)
        return f"从 0° 转至 45°，第一阶频率由 {show(a, 'frequency_Hz', 6)} 变为 {show(b, 'frequency_Hz', 6)} Hz。导数复核固定在 12°，与上述区间平均斜率应分开。"
    if name == "2019_anisotropic_response":
        r = select(read("distributed"), frequency_Hz=2800, preload_N=0.105, H=3, samples=256)
        a, b = [point(r, points=n) for n in (1, 16)]
        delta = abs(number(a["axial_um"]) - number(b["axial_um"]))
        return f"2800 Hz、0.105 N、H3、256 个周期采样点下，轴向幅值只差 {delta:.4g} µm，单点和 16 点模型却分别有 {a['open_points']} 和 {b['open_points']} 处开离。"
    if name == "2019_high_energy_rubbing":
        r = select(read("rubbing"), frequency_Hz=2697, normal_N=1, H=5)
        a, b = [point(r, speed_m_s=v) for v in (0, 2)]
        return f"2697 Hz、法载 1 N，带速从 0 提到 2 m/s，振动摩擦功由 {show(a, 'dynamic_work_uJ')} 变为 {show(b, 'dynamic_work_uJ')} µJ，后者热功率为 {show(b, 'heat_W')} W。"
    if name == "2019_static_uncertainty":
        r = sorted(select(read("statics"), field="radial_um"), key=lambda a: number(a["order"]))[
            -2:
        ]
        return f"最后两级求积的径向均值为 {values(r, 'mean_um', 8)} µm，而开离权重分别为 {values(r, 'open_weight')}。"
    if name == "2020_blade_root_joint":
        r = select(read("convergence"), preload_N=4.6, H=3, samples=128)
        a, b = point(r, points=1), point(r, points=16)
        fail = [x["frequency_Hz"] for x in read("discretization") if x["first_failure"]]
        result = (
            f"另有 {'、'.join(fail)} Hz 的首轮求解失败，随后改用 Newton 重算。"
            if fail
            else "本轮扫频未触发迭代回退。"
        )
        return (
            f"4.6 N、H3 和 128 点下，单区与 16 区模型的滑移分区数为 {a['slip_points']} 和 {b['slip_points']}。"
            + result
        )
    if name == "2022_contadyn_validation":
        r = point(read("drive"), p_N=0.105, drive_N=3)
        return f"预压 0.105 N、激励 3 N 时，平均压缩为 {1000 * number(r['normal_dc_um']):.4g} nm，最大瞬时间隙却为 {show(r, 'peak_gap_um')} µm。"
    raise KeyError(name)


def run_text(name, read):
    if name == "2003_friction_interface":
        r = select(read("comparison"), selected="True")
        failed = sum(row["within_tolerance"] == "False" for row in r)
        return f"{len(r)} 个选定峰点中，{failed} 个超过读图容差。单独的定频 Newton 扫描保留失败点，不把失败迭代用作下一点初值。"
    if name == "2003_time_domain_friction":
        r = strongest(read("checks"), "max_abs_difference_1024_4096")
        return f"两种步长下最大力分量差出现在 {r['case']}。该轨迹的最大力界比为 {show(r, 'max_ratio', 7)}。"
    if name == "2004_direct_parameters":
        r = select(read("parameters"), parameter="kx", omega=5)
        a, b = weakest(r, "value"), strongest(r, "value")
        return f"5 rad/s 下保持全粘，kₓ 从 {show(a, 'value')} 提到 {show(b, 'value')}，相应的最大正位移由 {show(a, 'max_x')} 变为 {show(b, 'max_x')}。"
    if name == "2005_response_sensitivity":
        r = read("comparison")
        a, b = point(r, metric="Fig. 2 same phase"), point(r, metric="Fig. 2 phase +90")
        return f"图 2 的同相与 +90° 两种解释给出 {values([a, b], 'calculated')} rad/s。与文献 {show(a, 'paper')} rad/s 的差异应与相位假设一起报告。"
    if name == "2006_direct_resonance":
        (r,) = read("fig1_optimum")
        delta = 100 * (number(r["preload"]) / number(r["paper"]) - 1)
        original = point(read("fig1_peaks"), preload=number(r["paper"]), kt=30, order=1)
        height = 100 * (number(original["max_x"]) / number(r["max_x"]) - 1)
        return (
            f"图 1 文本给出的预压为 {show(r, 'paper')}，本次最小峰值处为 {show(r, 'preload', 7)}，"
            f"相差 {delta:+.3f}%。按原文预压重新定位，波形峰为 {show(original, 'max_x', 7)}，"
            f"相对低谷 {show(r, 'max_x', 7)} 仅变动 {height:+.3f}%。预压位置偏差与响应幅值偏差应分别判断。"
        )
    if name == "2007_stochastic_response":
        r = max(read("moments"), key=lambda x: abs(number(x["sd1"]) - number(x["sd_hb"])))
        return f"一阶标准差偏差最大处为 {show(r, 'omega')} rad/s。该点一阶、二阶和重算标准差依次为 {show(r, 'sd1')}、{show(r, 'sd2')}、{show(r, 'sd_hb')}。"
    if name == "2008_peak_sensitivity":
        (r,) = read("harmonic_optimum")
        return f"以基波幅值为优化目标时，得到预压 {show(r, 'n0')}，对应 {show(r, 'omega')} rad/s 的基波峰幅为 {show(r, 'H1')}。波形极大值改变时需重新求最优点。"
    if name == "2009_peak_sensitivity":
        r = read("peak_sensitivity")
        a, b = [point(r, H=h, k=30) for h in (1, 10)]
        return f"固定 k = 30，H1 与 H10 的最大正位移为 {values([a, b], 'max_x')}，对应角频率分别是 {values([a, b], 'omega', 6)} rad/s。"
    if name == "2009_response_robustness":
        r = read("response")
        a, b = strongest(r, "peak"), weakest(r, "R2")
        return f"最大响应与最低二阶稳健性相距 {abs(number(a['omega']) - number(b['omega'])):.4g} rad/s，最低二阶指标为 {show(b, 'R2')}%。"
    if name == "2010_reduced_frf":
        r = select(read("errors"), modes=5, k=1e10)
        data = [point(r, method=k) for k in ("modal", "ref_0Hz", "ref_3Hz")]
        return f"五模态、界面刚度 10¹⁰ N/m 时，直接截断、0 Hz 修正和 3 Hz 修正的相对二范数误差依次为 {values(data, 'frf_relative_l2')}。"
    if name == "2011_flutter_energy":
        r = point(read("energy"), limit=360, A=0.09)
        return f"幅值 0.09 mm、滑移界限 360 N 时，闭式耗能为 {show(r, 'exact')} N·mm，大滑移近似为 {show(r, 'asymptotic')} N·mm。差值来自进入滑移前的弹性区。"
    if name == "2015_symmetry_breaking":
        r = read("bifurcations")
        return f"本次找到 {len(r)} 个分岔候选，覆盖 {show(weakest(r, 'frequency_Hz'), 'frequency_Hz')} 至 {show(strongest(r, 'frequency_Hz'), 'frequency_Hz')} Hz。不能把这一范围内的所有频率都判为失稳。"
    if name == "2016_periodic_stability":
        r = sorted(select(read("omega17"), branch=2), key=lambda a: number(a["c"]))
        return f"按阻尼从小到大，中间支的时域乘子最大模为 {values(r, 'rho_time')}，稳定性阈值为 1。"
    if name == "2017_stability_sensitivity":
        r = strongest(read("omega17"), "max_error")
        return f"三条支中，导数核对偏差最大的是第 {r['branch']} 支。该支第一指数的解析与差分虚部导数分别为 {show(r, 'analytic_beta1', 8)}、{show(r, 'fd_beta1', 8)}。"
    if name == "2018_instability_boundary":
        r = sorted(select(read("cubic_boundaries"), branch="cusp"), key=lambda a: number(a["c"]))
        return f"阻尼按 {values(r, 'c')} 取值时，立方振子尖点分别在 {values(r, 'omega')} rad/s。阻尼解释改变后，边界应重新计算。"
    if name == "2019_high_energy_rubbing":
        r = select(read("comparison"), case="v10", paper_w=3.95)
        a, b = point(r, interpretation="printed"), point(r, interpretation="diagnostic")
        return f"图 8 文献峰为 3.95 rad/s。按印刷参数和诊断假设分别得到 {values([a, b], 'w')} rad/s，均保留在对照表中。"
    if name == "2022_cubic_isola":
        r = sorted(read("table2"), key=lambda x: number(x["H"]))
        return f"在 70 Hz 截面，H1 至 H4 分别求得 {values(r, 'nhp_roots')} 个根。需进一步沿频率跟踪才能把主支折返与独立闭环区分开。"
    raise KeyError(name)


def readout(name, mode, folder):
    files = []

    def read(table):
        files.append(table + ".csv")
        return read_csv(folder / (table + ".csv"))

    return (fe_text if mode == "fem" else run_text)(name, read), files
