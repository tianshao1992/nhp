"""孤立支闭环判定 / Require a transverse return with matching direction and state."""

from dataclasses import replace

import torch

from ..harmonic import same_state
from ..local import NewtonSolver
from .branch import SweepLimit


def loop_steps(config, problem, initial, rtol):
    """先离开初始截面，再沿同方向返回 / Keep the opposite-direction crossing."""
    if not 0 < rtol < 1:
        raise ValueError("require 0 < rtol < 1")
    options = {"max_iter": 20, "max_err": config.max_err} | (config.newton_options or {})
    sweep = replace(config, endpoints=True, newton_options=options)
    solver = NewtonSolver(problem, **options)
    direction = 1 if config.stop > config.start else -1

    steps = sweep.steps(problem, initial=initial)
    w0, q0, info = next(steps)
    yield w0, q0, info
    previous, delta = q0, 0.0
    departed = False
    for w, q, info in steps:
        current = direction * (w.item() - config.start)
        # 反向经过同频的另一解时继续走。Correct only a forward return.
        if departed and delta < 0 <= current:
            seed = previous + (q - previous) * (-delta / (current - delta))
            if torch.norm(seed - q0) <= torch.norm(q - previous):
                end = solver.solve_w_X(w0, X0=seed)
                if same_state(end, q0, rtol):
                    yield w0, end, solver.last_info
                    return
                problem.equilibrium(q, w, False)  # Restore the accepted AFT state.
        yield w, q, info
        departed |= current > 0
        previous, delta = q, current
    raise SweepLimit("reached frequency guard before closing the loop")
