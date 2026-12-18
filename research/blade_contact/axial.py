"""Low-preload diagnostic. The extra axial spring is a separate hypothetical structure."""

import csv
from dataclasses import replace

import numpy as np

from nhp.fem import FEMatrices

from .jenkins import Law
from .petrov import Structure
from .turbotopo import RESULTS, assemble, inputs


def mean_axial(b, blade_nodes):
    """aᵀx is mean relative axial translation over the 36 pairs, positive along global Z."""
    z = np.zeros(b.shape[1])
    z[2 : 3 * blade_nodes : 3] = 1
    direction = b @ z
    np.testing.assert_allclose(np.linalg.norm(direction.reshape(-1, 3), axis=1), 1)
    return b.T @ direction / (len(b) // 3), direction


def check():
    case = inputs()
    fe, b, _, tip, _ = assemble(case, change_frame=True)
    a, direction = mean_axial(b, blade_nodes=40)
    load = case["connectors"]["Forcing"]["amp"]
    dc = Structure(fe, b, tip, load).static[1][:, 1:]
    _, singular, vt = np.linalg.svd(dc)
    print("Smallest two singular values:", singular[-2:])
    print("Axial alignment:", abs(vt[-1] @ direction) / np.linalg.norm(direction))
    studies = [
        (1, 64, "return", 0),
        (1, 256, "return", 0),
        (1, 64, "chord", 0),
        (3, 64, "return", 0),
    ]
    studies.extend((1, 64, "return", k) for k in (1e3, 1e4, 1e5))
    path = (
        70,
        55,
        45,
        30,
        24,
        20,
        18,
        16,
        14,
        13,
        12,
        11,
        10,
        9.75,
        9.5,
        9.25,
        9,
        8.75,
        8.5,
        8.25,
        8,
        7,
        6,
        5,
        4,
        3,
        2,
        1,
    )
    base = Law(1e6, 5e5, 70, 0.4)
    for order, samples, method, spring in studies:
        # Keep M and C unchanged. Never use the control spring for the original model.
        test = fe
        if spring:
            test = FEMatrices(M=fe.M, C=fe.C, K=fe.K.toarray() + spring * np.outer(a, a))
        section = Structure(test, b, tip, load).at(5451, order)
        state = None
        for n in path:
            law = replace(base, preload=n, samples=samples, method=method)
            settings = dict(H=order, samples=samples, method=method, axial_spring=spring, preload=n)
            try:
                result = section.solve(law, state)
            except RuntimeError as error:
                print(settings, error, flush=True)
                yield dict(**settings, status=str(error))
                break
            state = result.q
            d0 = (state[:, :, 0] / [law.kn, law.kt, law.kt]).ravel()
            shift = (direction @ d0) / (len(b) // 3)
            yield dict(
                **settings,
                status="converged",
                fundamental=result.fundamental,
                sliding=sum(result.slipped),
                opening=sum(result.opened > 1e-10),
                residual=result.residual,
                shift=shift,
                reaction=spring * shift,
            )


if __name__ == "__main__":
    with (RESULTS / "contact_axial.csv").open("w", encoding="utf-8", newline="") as stream:
        for index, data in enumerate(check()):
            if not index:
                writer = csv.DictWriter(stream, fieldnames=list(data))
                writer.writeheader()
            writer.writerow(data)
