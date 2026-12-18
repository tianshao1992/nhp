"""沿平衡支求导 / Derivatives for resonance and sensitivity calculations."""

import torch

from .linear import solve_linear


def frequency_second(problem, w, q):
    """固定 q 的频率二阶偏导 / R_ωω = A_ωω q - F_E,ωω at fixed q."""
    matrix_second = getattr(problem.linear, "get_D2ADw2", None)
    forcing_second = getattr(problem.fl, "get_d2fdw2", None)
    if matrix_second is None or forcing_second is None:
        raise ValueError("analytic frequency curvature requires get_D2ADw2 and get_d2fdw2")
    return matrix_second(w).detach() @ q.unsqueeze(-1) - forcing_second(w).detach().reshape(
        1, -1, 1
    )


def stationarity_row(
    problem, q, w, parameter, selected, tangent, gradient, response_w, *, vary_parameter
):
    # 伴随方程 / The adjoint satisfies Jᵀ λ = ∇H.
    # dg = (Pv)ᵀ(P dq) - λᵀ[(dJ)v + dR_ω].
    # 二阶项只需计算标量收缩 / Contract second derivatives with v and λ.
    multiplier = solve_linear(tangent.transpose(-1, -2), gradient.unsqueeze(-1))
    a_w = problem.linear.get_DADw(w).detach()
    nonlinear_row = problem.aft.get_hessian_row(
        multiplier,
        response_w,
        parameter[1] if vary_parameter else None,
    )

    row_q = -(multiplier.unsqueeze(1) @ a_w).squeeze(1) - nonlinear_row[0]
    row_q[:, selected] += response_w[:, selected]
    row_w = -(multiplier.unsqueeze(1) @ a_w @ response_w.unsqueeze(-1)).sum()
    if hasattr(problem.aft, "get_directional_jacobian"):
        row_w -= (multiplier.unsqueeze(1) @ frequency_second(problem, w, q)).sum()
    else:
        get_curvature = getattr(problem.linear, "get_D2ADw2", None)
        if get_curvature is None:
            row_w -= problem.aft.frequency_derivative(
                lambda omega: (
                    multiplier.unsqueeze(1) @ problem.linear.get_DADw(omega) @ q.unsqueeze(-1)
                ).sum(),
                w,
            )
        else:
            row_w -= (multiplier.unsqueeze(1) @ get_curvature(w).detach() @ q.unsqueeze(-1)).sum()
        row_w += problem.aft.frequency_derivative(
            lambda omega: (multiplier * problem.fl.get_dfdw(omega).reshape_as(q)).sum(),
            w,
        )
    columns = [row_q, row_w.reshape(1, 1)]
    if vary_parameter:
        columns.append(-nonlinear_row[1].reshape(1, 1))
    return torch.cat(columns, dim=1).unsqueeze(1).detach()


def directional_jacobian(problem, q, w, parameter, response, direction, *, vary_parameter):
    """沿平衡支切向求导 / Differentiate [R_q, R_ω, R_p] along the response.

    D_a = ∂_a + q_a · ∂_q,  a ∈ {ω, p}.
    解析后端直接求方向导数。The analytic backend uses directional derivatives.
    The AD backend uses centered differences of the assembled Jacobian.
    """
    analytic = getattr(problem.aft, "get_directional_jacobian", None)
    if analytic is not None:
        name = parameter[0] if vary_parameter else None
        in_frequency = direction == "w"
        nonlinear = analytic(response, name, change=0.0 if in_frequency else 1.0)
        a_w = problem.linear.get_DADw(w).detach()
        row_q = nonlinear[:, :, : problem.size]
        row_w = a_w @ response.unsqueeze(-1)
        if in_frequency:
            row_q = row_q + a_w
            row_w = row_w + frequency_second(problem, w, q)
        return torch.cat((row_q, row_w, nonlinear[:, :, problem.size :]), dim=-1)

    eps = torch.finfo(q.dtype).eps ** (1.0 / 3.0)
    value = w if direction == "w" else parameter[1]
    interval = eps * max(1.0, abs(value.item()), q.abs().max().item())
    interval /= max(1.0, response.abs().max().item())
    if direction == "w":
        interval = min(interval, w.item() / 4.0)

    def at(delta):
        frequency = w + delta if direction == "w" else w
        varied = parameter if direction == "w" else (parameter[0], value + delta)
        _, derivative = problem.equilibrium(
            q + delta * response,
            frequency,
            True,
            parameter=varied,
            frequency=True,
            vary_parameter=vary_parameter,
        )
        return derivative

    return (at(interval) - at(-interval)) / (2 * interval)
