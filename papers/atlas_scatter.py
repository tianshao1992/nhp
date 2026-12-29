"""Deterministic, self-contained scatter plots for the research study atlas."""

import math
from html import escape

from .atlas_audit import fmt
from .atlas_run import require

LABEL = {
    "Hz": "频率 (Hz)",
    "hz": "频率 (Hz)",
    "H": "谐波阶 H",
    "axial_um": "轴向幅值 (µm)",
    "normal_um": "法向幅值 (µm)",
    "kn": "法向刚度 (N/µm)",
    "pressure_N": "预压 (N)",
    "p_N": "预压 (N)",
    "preload_N": "预压 (N)",
    "mean_um": "平均配合量 (µm)",
    "slope_um": "配合倾斜 (µm)",
    "tilt_N": "偏载 (N)",
    "total": "预载总导数 (µJ/N)",
    "full": "完整导数 (µm/µm)",
    "step_um": "步长 (µm)",
    "closure_um": "闭合差 (µm)",
    "direction": "扰动方向",
    "central": "中心差分",
    "pressure_only": "仅压力项",
    "max_field_N": "最大场残差 (N)",
    "open_area_time": "开口面积时间比",
    "static_open": "静开口数",
    "slip_area": "滑移面积比",
    "work_uJ": "接触功 (µJ)",
    "jump_um": "相容差 (µm)",
    "field_N": "场残差 (N)",
    "fe_N": "场残差 (N)",
    "residual_um": "残差 (µm)",
    "residual_N": "残差 (N)",
    "replay_um": "回放差 (µm)",
    "correction_um": "校正量 (µm)",
    "force_change_N": "力差 (N)",
    "half_um": "半频幅值 (µm)",
    "quarter_um": "四分频幅值 (µm)",
    "diff_2T_um": "2T 距离 (µm)",
    "radius": "乘子半径",
    "rho": "谱半径 ρ",
    "reduced_Hz": "预测频率 (Hz)",
    "reduced_um": "预测位移 (µm)",
    "predicted_um": "预测位移 (µm)",
    "points": "接触点数",
    "steps": "积分步数",
    "samples": "采样数",
    "phase_deg": "相位 (°)",
    "split": "细分数",
    "sector_dofs": "扇区自由度",
    "dofs_sector": "扇区自由度",
    "size": "投影维数",
    "max_residual_N": "最大残差 (N)",
    "error_um_N": "柔度误差 (µm/N)",
    "transfer_error_um_N": "传递误差 (µm/N)",
    "split_rad": "相位分裂 (rad)",
    "even_um": "偶数组位移差 (µm)",
    "odd_um": "奇数组位移差 (µm)",
    "contact_uJ": "接触功 (µJ)",
    "input_uJ": "输入功 (µJ)",
    "defect_uJ": "收支差 (µJ)",
    "rank": "同频根序号",
    "lane": "网格 / 折点",
    "load_delta_um": "载荷方向差 (µm)",
    "tangent_delta_um": "切线方向差 (µm)",
    "case": "工况",
    "branch": "分支",
    "stage": "求解方式",
    "method": "方法",
    "event": "事件",
    "type": "类型",
    "kind": "类型",
    "status": "状态",
    "flags": "判据标记",
    "failure": "失败记录",
    "side": "方向",
    "point": "位置",
    "pattern": "模式",
    "order": "阶次",
    "parameter": "参数",
    "order_pair": "空间阶对",
    "pair": "空间阶对",
    "modes": "每阶模态数",
    "m": "每阶模态数",
    "even": "偶子空间根数",
    "odd": "奇子空间根数",
    "raw_even": "8 维未校核偶根数",
    "raw_odd": "8 维未校核奇根数",
    "coarse_even": "粗网格偶根数",
    "coarse_odd": "粗网格奇根数",
    "max_phase": "最大相角变化 (rad)",
    "unit": "单位",
    "step": "步长",
    "source": "来源",
    "coupling": "耦合系数",
    "gain": "反馈系数",
    "highest_sample": "采样最大增益",
    "start": "起始增益",
    "change": "归一化能量变化",
    "residual": "残差",
    "relative": "相对扰动步长",
    "point_error": "跳变量点误差",
    "width": "过渡层宽度",
    "HB_um": "HB 幅值 (µm)",
    "passed": "通过判据",
    "agreements": "一致次数",
    "dA_dhz": "频率导数 (µm/Hz)",
    "dA_dpreload": "预压导数 (µm/N)",
    "setting": "再优化的压力工况",
    "transfer": "反力表示",
    "field_bound_N": "整场残差界 (N)",
    "neglected_work_uJ": "忽略间隙功 (µJ)",
    "fixed": "固定量",
    "one": "单周期增益",
    "two": "双周期增益",
    "impulse": "速度冲击增益",
    "frozen": "冻结压力增益",
    "implicit": "隐式项",
    "rhs_shared": "共享右端数",
    "det": "行列式",
    "phase": "相位 (rad)",
    "aligned": "对齐",
    "arcs": "区段数",
    "near_plus": "距 +1",
    "near_minus": "距 −1",
    "entering": "进入",
    "real": "实部",
    "imag": "虚部",
    "rho04": "谱半径 0/4",
    "rho26": "谱半径 2/6",
    "lower_z": "增长率下界 z",
    "upper_z": "增长率上界 z",
    "singular": "最小奇异值",
    "next_singular": "次小奇异值",
    "value": "校正值",
    "estimate": "预测值",
    "return_error": "回返差",
    "fd_error": "差分误差",
    "replay_gap": "回放差",
    "damping": "阻尼",
    "rotation": "方向转动",
    "feedback": "压力反馈",
    "radial_loss": "径向损失",
    "radial_gain": "径向增益",
    "hits": "命中数",
    "groups": "组数",
    "time_error": "时刻导数误差",
    "before_error": "事件前误差",
    "after_error": "事件后误差",
    "slope_um_Hz": "间隙斜率 (µm/Hz)",
    "acceleration_um_rad2": "相位曲率 (µm/rad²)",
}


def label(k):
    return LABEL.get(k, k)


def value(x):
    try:
        y = float(x)
    except (ValueError, TypeError):
        return None
    return y if math.isfinite(y) else None


def figure_data(study, rows):
    require(rows, "No measured observations")
    required = {study.x, study.y, *study.columns.split()}
    if study.group:
        required.add(study.group)
    require(all(required <= set(row) for row in rows), f"Missing columns {required - set(rows[0])}")
    points = []
    categories = []
    numeric = all(value(r[study.x]) is not None for r in rows if r[study.x])
    for i, r in enumerate(rows):
        raw = r[study.x]
        y = value(r[study.y])
        if y is None or not raw or str(raw).lower() in ("nan", "inf", "-inf"):
            continue
        if not numeric and raw not in categories:
            categories.append(raw)
        x = value(raw) if numeric else float(categories.index(raw))
        g = r[study.group] if study.group else ""
        points.append((x, y, g, i))
    require(points, "The selected chart has no finite data")
    return points, categories


def coordinate(values, first, last, log=False):
    if log:
        require(min(values) > 0, "Logarithms require positive observations")
    low, high = min(values), max(values)
    if log:
        low, high = math.log10(low), math.log10(high)
    if low == high:
        delta = 0.08 if log else (abs(low) * 0.03 or 1.0)
    else:
        delta = (high - low) * 0.08
    lo, hi = low - delta, high + delta
    if not log and low >= 0 and high > 0:
        lo = max(0.0, lo)

    def scale(t):
        u = math.log10(t) if log else t
        return first + (last - first) * (u - lo) / (hi - lo)

    ticks = []
    for i in range(5):
        u = lo + (hi - lo) * i / 4
        ticks.append(10**u if log else u)
    if log and hi - lo >= 1.9:
        gap = max(1, math.ceil((hi - lo) / 6))
        ticks = [10.0**k for k in range(math.ceil(lo), math.floor(hi) + 1, gap)]
    return scale, ticks


def scatter(study, rows):
    points, categories = figure_data(study, rows)
    xs, ys, groups, indices = zip(*points, strict=True)
    logx = study.axes in ("logx", "logxy") and min(xs) > 0 and not categories
    logy = study.axes in ("logy", "logxy") and min(ys) > 0
    sx, xticks = coordinate(xs, 120, 890, logx)
    sy, yticks = coordinate(ys, 340, 92, logy)
    distinct = sorted(set(xs))
    if 1 < len(distinct) <= 6 and min(sx(j) - sx(i) for i, j in zip(distinct, distinct[1:])) >= 88:
        xticks = distinct
    if categories:
        xticks = list(range(len(categories)))
    keys = list(dict.fromkeys(groups))
    palette = ["#056557", "#b34426", "#3853a1", "#8a407f", "#996300", "#137696"]
    colored = bool(study.group and 1 < len(keys) <= len(palette) and sum(map(len, keys)) < 48)
    colors = {k: palette[i] if colored else palette[0] for i, k in enumerate(keys)}
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 440" role="img">',
        f"<title>{escape(study.title)} · {escape(label(study.y))}</title>",
        '<rect width="960" height="440" rx="9" fill="#fff"/>',
        '<g font-family="Segoe UI,Microsoft YaHei,sans-serif" font-size="15" fill="#193752">',
    ]

    def line(x1, y1, x2, y2, color="#dce4e7", dash=""):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        elements.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}"{extra}/>'
        )

    def text(x, y, s, anchor="middle", size=15, fill="#193752"):
        elements.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def decimal(t, ticks):
        for n in range(4, 13):
            if len({fmt(v, n) for v in ticks}) == len(ticks):
                return fmt(t, n)
        return fmt(t, 15)

    text(16, 30, label(study.y) + (" · 对数" if logy else ""), "start", 18)
    text(930, 30, f"{len(points)} / {len(rows)} 个可绘制观测", "end", 14)
    if colored:
        text(16, 60, label(study.group), "start", 14)
        left = 165
        for k in keys:
            elements.append(f'<circle cx="{left}" cy="55" r="5" fill="{colors[k]}"/>')
            text(left + 11, 60, k or "—", "start", 14)
            left += max(72, 30 + len(k) * 10)
    for t in yticks:
        line(120, sy(t), 890, sy(t))
        text(107, sy(t) + 5, decimal(t, yticks), "end", 14)
    for i, t in enumerate(xticks):
        line(sx(t), 92, sx(t), 340)
        text(sx(t), 366, categories[i] if categories else decimal(t, xticks))
    line(120, 340, 890, 340, "#4c6571")
    line(120, 340, 120, 92, "#4c6571")
    if study.y in ("rho", "radius", "highest_sample") and min(ys) < 1 < max(ys):
        line(120, sy(1), 890, sy(1), "#b34426", "6 5")
        text(902, sy(1) + 5, "1", "start", 14, "#b34426")
    text(505, 410, label(study.x) + (" · 对数" if logx else ""), size=18)
    for x, y, g, i in points:
        radius = 4.8 if len(points) < 60 else 3.1
        hint = f"{i + 1} · {study.x}={rows[i][study.x]}, {study.y}={rows[i][study.y]}"
        elements.append(
            f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="{radius:.1f}" fill="{colors[g]}" opacity=".82" stroke="#fff" stroke-width=".7"><title>{escape(hint)}</title></circle>'
        )
    elements.append("</g></svg>")
    return "\n".join(elements)


def observation(study, rows):
    pts, _ = figure_data(study, rows)
    low = min(pts, key=lambda p: p[1])
    high = max(pts, key=lambda p: p[1])

    def where(item):
        i = item[3]
        raw = rows[i][study.x]
        x = fmt(value(raw), 7) if value(raw) is not None else raw
        text = label(study.x) + " = " + x
        if study.group:
            text += "，" + label(study.group) + " = " + str(rows[i][study.group])
        return text + f"，第 {i + 1} 行"

    text = f"{label(study.y)}在 {len(pts)} 个有效观测中"
    if high[1] == low[1]:
        return text + f"为 {fmt(low[1])}（{where(low)}）。"
    return text + f"最小为 {fmt(low[1])}（{where(low)}），最大为 {fmt(high[1])}（{where(high)}）。"


# Distinct trajectories often have exactly the same growth count or transfer
# error. A scatter plot would hide those repetitions and unresolved rows.
COUNT_PANELS = {"winding", "projected_winding", "critical_winding"}


def count_panel(key, rows):
    """One cell per finite-order orbit and discretization. Never impute a missing root count."""
    from .atlas_audit import number

    require(key in COUNT_PANELS and rows, "No winding experiments to display")
    full = key == "winding"
    critical = key == "critical_winding"
    dimension = "H" if full else "size"
    levels = sorted({int(r[dimension]) for r in rows})
    groups = {}
    names = {
        "alternating": "交替",
        "even": "偶数组分裂",
        "both": "两组分裂",
        "small": "小分裂",
        "middle": "中分裂",
        "large": "大分裂",
    }
    for r in rows:
        if critical:
            group = f"H{r['H']}"
        else:
            # Each order uses its own critical pressure. Never pool nearby roots for estimates.
            group = names[r["pattern"]] + (
                " · 定预压" if abs(number(r["p_N"]) - 0.16) < 1e-12 else " · 临界附近"
            )
        by_level = groups.setdefault(group, {})
        i = int(r[dimension])
        require(i not in by_level, "Duplicate orbit at the same discretization")
        by_level[i] = r
    require(all(sorted(group) == levels for group in groups.values()), "Incomplete winding panel")
    width = 1020
    start = 220
    extent = (width - start - 10) / len(levels)
    row_height = 76
    height = 124 + row_height * len(groups)
    require(extent >= 188, "Too many contour sizes")
    title = "偶、奇子空间的增长根计数"
    subtitle = (
        "每格下行给出同工况的粗采样计数" if full else "每格下行给出柔度误差 (µm/N) · 未决不计作 0"
    )
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        f'<title>{title}</title><rect width="{width}" height="{height}" rx="10" fill="white"/>',
        '<g font-family="Segoe UI,Microsoft YaHei,sans-serif" fill="#193752">',
    ]

    def note(x, y, t, size=16, color="#193752", anchor="middle"):
        out.append(
            f'<text x="{x:.2f}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(t)}</text>'
        )

    note(17, 32, title, 21, anchor="start")
    note(width - 20, 32, subtitle, 16, "#536774", "end")
    note(17, 74, "谐波阶 · 预压" if critical else "轨道 · 预压", 17, anchor="start")
    for j, level in enumerate(levels):
        note(start + (j + 0.5) * extent, 74, f"H{level}" if full else f"{level} 维", 18)
    for i, (group, cells) in enumerate(groups.items()):
        y = 91 + i * row_height
        note(17, y + 26, group, 17, anchor="start")
        values = [number(r["pressure_N" if critical else "p_N"]) for r in cells.values()]
        same = min(values) == max(values)
        p = f"{values[0]:.10g} N" if same else "预压按 H 重新定位"
        note(17, y + 50, p, 14, "#536774", "start")
        for j, level in enumerate(levels):
            r = cells[level]
            status = r.get("status", "accepted")
            require(status in ("accepted", "unresolved"), "Unknown count status")
            unresolved = status == "unresolved"
            if unresolved:
                require(not r["even"] and not r["odd"], "Unresolved count must be blank")
                top = "未决"
            else:
                require(
                    all(int(r[k]) >= 0 for k in ("even", "odd")), "Negative controlled root count"
                )
                top = f"({r['even']}, {r['odd']})"
            if full:
                bottom = f"粗采样 ({r['coarse_even']}, {r['coarse_odd']})"
                if not same:
                    bottom += f" · {number(r['p_N']):.7g} N"
            else:
                error = number(r["error_um_N" if critical else "transfer_error_um_N"])
                bottom = f"{error:.4g} µm/N"
            x = start + j * extent
            cx = x + 0.5 * extent
            color = "#f8ecdf" if unresolved else "#e2f3ef"
            out.append(
                f'<rect x="{x + 3:.2f}" y="{y}" width="{extent - 6:.2f}" height="{row_height - 5}" rx="7" fill="{color}"/>'
            )
            note(cx, y + 29, top, 20, "#8e441e" if unresolved else "#075d51")
            note(cx, y + 54, bottom, 14, "#536774")
    out.append("</g></svg>")
    return "\n".join(out)
