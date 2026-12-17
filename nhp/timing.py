"""Optional wall-clock timing for numerical stages."""

from contextlib import contextmanager
from functools import wraps
from time import perf_counter


@contextmanager
def measure(hook, stage):
    """Report elapsed seconds, including time spent in nested stages."""
    if hook is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        hook(stage, perf_counter() - start)


def timed(stage):
    """Time a method using its instance's timing_hook, when supplied."""

    def decorate(method):
        @wraps(method)
        def run(self, *args, **kwargs):
            hook = self.timing_hook
            if hook is None:
                return method(self, *args, **kwargs)
            with measure(hook, stage):
                return method(self, *args, **kwargs)

        return run

    return decorate


class Timings:
    """Collect call counts, total seconds, and maximum seconds by stage."""

    def __init__(self):
        self._stages = {}

    def __call__(self, stage, seconds):
        count, total, longest = self._stages.get(stage, (0, 0.0, 0.0))
        self._stages[stage] = count + 1, total + seconds, max(longest, seconds)

    def summary(self):
        return dict(self._stages)

    def __str__(self):
        rows = [f"{'Stage':32} {'Calls':>8} {'Total (s)':>12} {'Max (s)':>12}"]
        for stage, (count, total, longest) in sorted(self._stages.items()):
            rows.append(f"{stage:32} {count:8d} {total:12.6f} {longest:12.6f}")
        return "\n".join(rows)
