"""独立定频多起点 / Search all 32 fundamental coordinates of the eight joints."""

import argparse
from itertools import islice

import numpy as np

from nhp.discovery.multistart import multistart, stratified_starts
from papers.mistuning import Ring
from research.mistuning.contact import EO4, SCATTER, Structure


def guesses(ring):
    """82 scalar probes followed by four stratified 32-dimensional designs."""
    q = ring.q0.reshape(ring.shape)
    for level in np.linspace(-20, 20, 41):
        for phase in (0, 1):
            seed = q.copy()
            seed[:, 1, phase, 1] = level * EO4
            yield seed
    normal = np.zeros_like(q)
    normal[:, 1, :, 1] = EO4[:, None]
    for j, center in enumerate((q, 8 * normal, np.zeros_like(q), -4 * normal)):
        for x in stratified_starts(center[:, 1].ravel(), 70, 128, seed=76543 + j, layers=4):
            seed = q.copy()
            seed[:, 1] = x.reshape(8, 2, 2)
            yield seed


def trial(full, index):
    """Rebuild one independently generated H3 root, with zero-based indexing."""
    if not 0 <= index < 2130:
        raise ValueError("Expected an index in 0…2129")
    ring = Ring(full.kernel)
    guess = next(islice(guesses(ring), index, None))
    return full.solve(np.full(8, 0.5), seed=guess).state.q


def search(full, limit=2130):
    """Keep failed trials distinct from duplicates. Verify every unique root."""
    if not 1 <= limit <= 2130:
        raise ValueError("Expected 1…2130 trials")
    ring = Ring(full.kernel)
    preload = np.full(8, 0.5)
    indices = {}

    def attempt(item):
        i, guess = item
        try:
            state = ring.solve(preload, guess)
        except ArithmeticError:
            return None
        indices[id(state.q)] = i
        return state.q

    roots = multistart(enumerate(islice(guesses(ring), limit)), attempt, rtol=0, atol=1e-6)
    print("starts, distinct, rejected", limit, len(roots), limit - sum(n for _, n in roots))
    print("first trial, matches, norm [µm], peak [µm], max open fraction, FE residual")
    for q, hits in roots:
        check = full.solve(preload, seed=q)
        if np.max(abs(check.state.q - q)) > 1e-6:
            raise ArithmeticError("Verification left the original root")
        print(
            indices[id(q)],
            hits,
            np.linalg.norm(q),
            check.state.amplitude.max(),
            check.separation.max(),
            check.relative_residual,
            flush=True,
        )
    return roots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hz", type=float, default=3228.0)
    parser.add_argument("--limit", type=int, default=210)
    args = parser.parse_args()
    search(Structure(SCATTER).condense(args.hz, 3), args.limit)
