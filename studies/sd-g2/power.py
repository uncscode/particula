"""Deterministic size-only design screen, separate from finite-box scores."""

import numpy as np
from finite_box import kernel


def screen(limit, steps):
    """Integrate identical volume bins by RK4 with explicit overflow audit."""
    size = np.arange(1, limit + 1)
    i, j = np.triu_indices(limit)
    dest = i + j + 1
    factor = np.where(i == j, 0.5, 1.0) * 1e13
    rates = np.array(
        [kernel(int(x + 1), int(y + 1)) for x, y in zip(i, j, strict=True)]
    )
    avg = (kernel(1, 1) + 2 * kernel(1, 8) + kernel(8, 8)) / 4
    virgin = np.isin(size, [1, 8])
    result = {}
    for name, law in (
        ("clean", rates),
        ("constant", np.full_like(rates, avg)),
        ("slow", 0.8 * rates),
        ("first_only", rates * virgin[i] * virgin[j]),
    ):
        weights = law * factor
        x = np.zeros(limit)
        x[[0, 7]] = 0.5

        def rhs(state, weights=weights):
            flux = weights * state[i] * state[j]
            gains = np.bincount(dest, flux, minlength=limit)[:limit]
            return gains - np.bincount(i, flux) - np.bincount(j, flux)

        h = 40 / steps
        for _ in range(steps):
            a = h * rhs(x)
            b = h * rhs(x + a / 2)
            c = h * rhs(x + b / 2)
            d = h * rhs(x + c)
            x += (a + 2 * b + 2 * c + d) / 6
            if not np.all(np.isfinite(x)) or x.min() < -1e-14:
                raise ArithmeticError("invalid design integration")
        result[name] = np.array([x.sum(), x @ (size**2), 1 - (x @ size) / 4.5])
    return result


def require_discrimination(emit):
    """Require responses at both truncations. This is a power proxy only."""
    previous = None
    for limit, steps in ((160, 160), (256, 320)):
        values = screen(limit, steps)
        clean = values["clean"][:2]
        errors = {key: row[:2] / clean - 1 for key, row in values.items()}
        emit(
            lattice=limit,
            steps=steps,
            loss=1 - clean[0],
            dropped=max(abs(x[2]) for x in values.values()),
            biases={k: v.tolist() for k, v in errors.items()},
        )
        if (
            abs(errors["slow"][0]) <= 0.01
            or abs(errors["constant"][1]) <= 0.03
            or abs(errors["first_only"][1]) <= 0.03
            or max(abs(x[2]) for x in values.values()) >= 1e-6
        ):
            raise ArithmeticError("weak or truncated sensitivity screen")
        if previous is not None:
            for key, row in values.items():
                np.testing.assert_allclose(
                    row[:2], previous[key][:2], rtol=1e-5, atol=0
                )
        previous = values
