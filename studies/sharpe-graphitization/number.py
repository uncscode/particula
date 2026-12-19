"""An equal-number, unequal-loading counterexample to ignoring vapor."""

from dataclasses import asdict, dataclass

import numpy as np
import particula as par
import polars as pl
from heating import RHO, T_ROOM
from oracle import finite
from parcel import exchange
from plateau import exposure
from scipy.optimize import least_squares

LONG = 9.4 / 0.9


@dataclass(frozen=True)
class Recipe:
    """All parameters are shared across sizes, times and loadings."""

    inert: float
    saturation: float
    alpha: float
    molar: float
    diffusion: float
    rate: float = 0.0
    activation: float = 100000.0


def virtual(recipe, loading, *, equal_mass=False, wall=0.0):
    """Read small short, large short and large long at the hot outlet."""
    kw = dict(
        inert=recipe.inert,
        volatility=recipe.saturation,
        alpha=recipe.alpha,
        rate=recipe.rate,
        activation=recipe.activation,
        diff=recipe.diffusion,
        molar=recipe.molar,
        wall=wall,
        diameter=400.0,
        profile=exposure(0.9, 0.2),
    )
    small = exchange(
        **kw,
        small_nm=200.0,
        stretch=1.0,
        loading=loading if equal_mass else loading / 8.0,
    )
    large = exchange(**kw, small_nm=400.0, stretch=LONG, loading=loading)
    return {
        k: np.column_stack((small[k][:, 0], large[k]))
        for k in ("mass", "product", "gross")
    }


def fit(triplet):
    """Fit two models to three synthetic readings."""

    def pure(v):
        return Recipe(v[0], v[1], 1.0, 0.16, 6e-6)

    def loss(v):
        return virtual(pure(v), v[2] * 1000.0)["mass"][0] - triplet

    first = least_squares(
        loss,
        [0.42, 7.0, 12.0],
        x_scale="jac",
        bounds=([0.1, 3.0, 4.0], [0.5, 15.0, 25.0]),
        gtol=1e-12,
    )
    load = first.x[2] * 1000.0

    def processing(v):
        return Recipe(v[0], 400.0, 0.01, 0.2, 3e-6, v[1], v[2] * 1000.0)

    def residual(v):
        return virtual(processing(v), load)["mass"][0] - triplet

    second = least_squares(
        residual,
        [0.09, 4.8, 135.0],
        x_scale="jac",
        bounds=([0.02, 1.0, 50.0], [0.4, 12.0, 180.0]),
        gtol=1e-12,
    )
    for result in (first, second):
        if not result.success or np.max(abs(result.fun)) > 1e-8:
            raise ValueError(result.message)
    return pure(first.x), processing(second.x), load


def check(recipe, levels, wall, equal, values):
    """Use RK4 with gas eliminated by conservation at every reported setting."""
    n = len(levels)
    d = np.tile([200.0, 400.0, 400.0], n)
    scale = np.tile([1.0, 1.0, LONG], n)
    load = np.repeat(levels, 3)
    if not equal:
        load[::3] /= 8
    y, p = finite(
        (
            np.full(d.shape, recipe.inert),
            recipe.saturation,
            recipe.alpha,
            recipe.rate,
        ),
        d,
        load,
        np.full_like(d, wall),
        np.zeros_like(d),
        scale,
        diffusion=recipe.diffusion,
        molar=recipe.molar,
        activation=recipe.activation,
        spans=(0.18, 0.72, 0.0),
    )
    errors = np.maximum(
        abs(y - values["mass"].ravel()), abs(p - values["product"].ravel())
    )
    if errors.max() > 1e-7:
        raise ValueError(f"Time refinement needed at {errors.max()}")
    return errors.reshape(n, 3)


def target(plateau):
    """Use three hot readings from the equal-volume synthetic aerosol."""
    selected = plateau.filter(
        (pl.col("case") == "primary")
        & (pl.col("path") == "bulk")
        & (pl.col("rise") == 0.2)
        & (
            ((pl.col("diameter_nm") == 200) & (pl.col("seconds") == 0.9))
            | (
                (pl.col("diameter_nm") == 400)
                & pl.col("seconds").is_in([0.9, 9.4])
            )
        )
    ).sort("diameter_nm", "seconds")
    assert selected.height == 3
    return selected["remaining"].to_numpy()


def matches(plateau):
    """Evaluate equal counts, equal dry mass and irreversible gas removal."""
    pure, bulk, loading = fit(target(plateau))
    rows = []
    for name, recipe in [("evaporation", pure), ("conversion", bulk)]:
        for equal, wall in [
            (False, 0.0),
            (True, 0.0),
            (False, 0.1),
            (False, 1.0),
        ]:
            levels = np.array(
                [
                    1.0,
                    0.0625 * loading,
                    0.1 * loading,
                    0.125 * loading,
                    0.3 * loading,
                    loading,
                    3.0 * loading,
                ]
            )
            v = virtual(recipe, levels, equal_mass=equal, wall=wall)
            errors = check(recipe, levels, wall, equal, v)
            for i, load in enumerate(levels):
                for j, (d, t) in enumerate(
                    [(200.0, 0.9), (400.0, 0.9), (400.0, 9.4)]
                ):
                    mass_loading = load if equal or j else load / 8
                    n = (
                        mass_loading
                        * 1e-9
                        / (np.pi / 6 * RHO * (d * 1e-9) ** 3)
                    )
                    rows.append(
                        dict(
                            path=name,
                            **asdict(recipe),
                            equal_mass=equal,
                            wall=wall,
                            large_load=load,
                            loading=mass_loading,
                            multiple=load / loading,
                            number_cm3=n / 1e6,
                            diameter_nm=d,
                            seconds=t,
                            mass=v["mass"][i, j],
                            product=v["product"][i, j],
                            gross=v["gross"][i, j],
                            ode_error=errors[i, j],
                        )
                    )
    return pl.DataFrame(rows)


def collisions(table):
    """Estimate the largest sampled equal-size K N t/2 in the loading sweep."""
    cases = table.filter(
        (pl.col("wall") == 0) & (pl.col("path") == "evaporation")
    )
    rows = []
    for d, t in [(200.0, 0.9), (400.0, 0.9), (400.0, 9.4)]:
        initial = np.pi / 6 * RHO * (d * 1e-9) ** 3
        mass = initial * np.linspace(0.08, 1.0, 25)
        r = (3 * mass / (4 * np.pi * RHO)) ** (1 / 3)
        peak = max(
            par.dynamics.get_brownian_kernel_via_system_state(
                r, mass, float(temp), 101325.0
            )
            .diagonal()
            .max()
            * T_ROOM
            / temp
            for temp in np.linspace(T_ROOM, 573.15, 12)
        )
        for q in cases.filter(
            (pl.col("diameter_nm") == d) & (pl.col("seconds") == t)
        ).to_dicts():
            rows.append(
                dict(
                    diameter_nm=d,
                    seconds=t,
                    equal_mass=q["equal_mass"],
                    multiple=q["multiple"],
                    loading=q["loading"],
                    number_cm3=q["number_cm3"],
                    loss_scale=peak * q["number_cm3"] * 1e6 * t / 2,
                )
            )
    return pl.DataFrame(rows)
