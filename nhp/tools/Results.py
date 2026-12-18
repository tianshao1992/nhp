"""算例数据导出 / Record gap diagnostics and export MAT and CSV results."""

from csv import DictWriter
from pathlib import Path

import numpy as np
from scipy.io import savemat

from nhp.continuation import FrequencySweep, SweepLimit
from nhp.local import SolverError


def write_csv(path, rows):
    """Write nonempty records in field order, retaining the original column names."""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_mat(sweep, path):
    """保留原 MAT 布局 / w: (n, 1), X: (n, 1, 2 Nh Nf), optional x: (n, d, Nt)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {sweep.coordinate: sweep.values[:, None], "X": sweep.coefficients}
    if sweep.history is not None:
        # 兼容原立方弹簧的空诊断列 / Uncomputed stability fields remain empty.
        data.update(x=sweep.history, L=np.empty(0), V=np.empty(0), dL=np.empty(0))
    savemat(path, data)


def gap_records(problem, start, stop, **options):
    """单侧间隙的力与位移 / Record sampled peaks and the projected mean separately."""
    aft, gap = problem.aft, problem.fn
    rows = []
    try:
        for w, _, info in FrequencySweep(start, stop, endpoints=True, **options).steps(problem):
            rows.append(
                dict(
                    index=len(rows),
                    stiffness=gap.k,
                    integration=gap.integration,
                    harmonics=aft.Nh - 1,
                    omega_rad_s=w.item(),
                    x_abs=aft.x_time.abs().max().item(),
                    sampled_peak_normal_force=aft.f_time.max().item(),
                    mean_normal_force=aft.get_vector()[0, 0].item(),
                    residual_inf=info.residual_norm,
                )
            )
    except (SolverError, SweepLimit) as error:
        if not rows:
            raise
        return rows, str(error)
    return rows, "到达扫频下界" if stop < start else "到达扫频上界"


def save_peaks(points, path, parameter):
    """驻值点和残差 / Corrected peaks in continuation order."""
    rows = [
        {
            parameter: p.parameter,
            "omega_rad_s": p.frequency.item(),
            "amplitude": p.amplitude,
            "harmonic": p.harmonic,
            "dof": p.dof,
            "residual_inf": p.info.residual_norm,
        }
        for p in points
    ]
    write_csv(path, rows)


def save_resonance(response, path, parameter):
    """频率允许折返，保留原始弧长顺序 / Store the branches in continuation order."""
    rows = [
        {
            parameter: branch.parameter,
            "omega_rad_s": w,
            "amplitude": amplitude,
            "harmonic": response.harmonic,
        }
        for branch in response.sweeps
        for w, amplitude in zip(branch.frequency, branch.amplitude, strict=True)
    ]
    write_csv(path, rows)
