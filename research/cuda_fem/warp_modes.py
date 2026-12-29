"""Optional matched configurations for the real and synthetic port benchmarks."""

from dataclasses import asdict

from nhp.harmonic.distributed import JenkinsBalance


def _models(cpu, device, compare, *, scale=False):
    from nhp.harmonic.jenkins_policy import JenkinsPolicy
    from nhp.harmonic.warp_distributed import WarpJenkinsBalance

    args = cpu.g, cpu.free, cpu.area, cpu.law

    options = dict(grid=cpu.grid, preload_offset=cpu.preload_offset)

    def warp(**kw):
        return WarpJenkinsBalance(*args, **options, device=device, **kw)

    models = {"cpu": cpu, "warp": warp()}
    if compare:
        models["cpu_fast"] = JenkinsBalance(*args, **options, fast_windows=True)
        models["resident"] = warp(resident=True)
        models["events"] = warp(resident=True, fast_windows=True)
        if scale:
            models["tiled"] = warp(resident=True, fast_windows=True, tiled=True)
        models["adaptive"] = warp(
            resident=True, fast_windows=True, tiled=scale, policy=JenkinsPolicy()
        )
    return models


def _decisions(models):
    if "adaptive" not in models:
        return {}
    return {
        "choices": {
            "adjoint" if transpose else "forward": asdict(choice)
            for transpose, choice in models["adaptive"].policy.choices.items()
        },
        "replays": {
            k: v.closure_fallbacks for k, v in models.items() if hasattr(v, "closure_fallbacks")
        },
    }
