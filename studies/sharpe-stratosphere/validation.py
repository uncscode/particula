"""Field-solver checks, grid convergence and finite detector response."""

from dataclasses import replace

import numpy as np
import polars as pl
from constraints import population, spectra, states
from design import CORES, HEADLINE
from eccentric import cross_sections
from evidence import DATA, pooled, read_table, sizes
from flight import assign, flights
from particula.optics import get_mie_efficiencies
from projection import response, test_maps


def numerical(source=DATA / "digitizations.zip"):
    """Check absorption against MSTM, energy conservation and limiting cases."""
    reference = read_table(source, "mstm")
    rows = []
    for case in reference.iter_rows(named=True):
        d, w, q, u = [
            case[k] for k in ("diameter_nm", "wave_nm", "ratio", "shift")
        ]
        area = np.pi * d**2 / 4
        v = cross_sections(d, w, q, u, order=40, inner=18)[0] / area
        mstm = np.array(
            [case[f"fixed_{name}"] for name in ("ext", "sca", "abs")]
        )
        bare = get_mie_efficiencies(d * q * 5e-10, w * 1e-9, 1.95 + 0.79j)
        vacuum = cross_sections(d, w, q, [0, u], host=1.0, order=34, inner=16)[
            :, 2
        ] / (area * q * q)
        no_loss = (
            cross_sections(d, w, q, [0, u], core=1.7, order=34, inner=16)[:, 2]
            / area
        )
        assert np.max(abs(v / mstm - 1)) < 0.001
        assert np.max(abs(vacuum / bare.absorption - 1)) < 1e-8
        assert np.max(abs(no_loss)) < 1e-9
        rows.append(
            dict(
                d_nm=d,
                wave_nm=w,
                q=q,
                u=u,
                qabs=v[2],
                auto_error=case["auto_abs"] / v[2] - 1,
                mstm_error=mstm[2] / v[2] - 1,
                bare_error=np.max(abs(vacuum / bare.absorption - 1)),
                lossless_error=np.max(abs(no_loss)),
            )
        )
    orders = []
    for w in (405, 550, 870):
        for d, dc in [
            (805.84, 40),
            (805.84, 100),
            (523.3, 50),
            (453, 150),
            (300, 250),
        ]:
            q = dc / d
            u = 1 - q - 0.025
            values = np.array(
                [
                    cross_sections(d, w, q, u, order=m, inner=degree)[0, 2]
                    for m, degree in [(20, 10), (28, 14), (38, 18), (54, 24)]
                ]
            )
            orders.append(
                dict(
                    wave_nm=w,
                    d_nm=d,
                    c_nm=dc,
                    u=u,
                    abs_nm2=values[-1],
                    low_error=values[0] / values[-1] - 1,
                    main_error=values[1] / values[-1] - 1,
                    high_error=values[2] / values[-1] - 1,
                )
            )
    return dict(mstm_checks=pl.DataFrame(rows), multipoles=pl.DataFrame(orders))


def grids(study):
    """Re-optimize after refining the grid or changing physical support."""
    pop = study.p
    for name, cores, step, order in [
        ("coarse", range(40, 301, 20), 0.05, (28, 14)),
        ("order", CORES, 0.025, (38, 18)),
        ("fine", range(40, 301, 5), 0.0125, (28, 14)),
        ("narrow", range(80, 241, 10), 0.025, (28, 14)),
        ("wide", range(20, 401, 10), 0.025, (28, 14)),
    ]:
        grid = states(pop, tuple(cores), step=step, cap=0.875)
        extra = assign(pop, grid, study.obs)
        y = spectra(pop, grid, order=order[0], inner=order[1])
        study.run(name, y, HEADLINE, grid=grid, extra=extra)
        print(f"{name} {len(grid[0])} states", flush=True)


def weights(study):
    """Change inference about bar heights and leave out each flight in turn."""
    flight = read_table(DATA / "digitizations.zip", "flights")
    for j, (hide, edge, height) in enumerate(
        ((0, -1, -1), (3, 1, 1), (0, 1, -1), (3, -1, 1))
    ):
        tables = {
            **study.tables,
            "sizes": sizes(
                DATA / "digitizations.zip", flight, hide, edge, height
            )[0],
        }
        obs = flights(tables)
        pop = population(pooled(tables["sizes"]), tables["offset"])
        pop = replace(pop, weights=obs.by_size.sum(axis=0))
        extra = assign(pop, study.grid, obs)
        y = study.spectra[550] * (study.p.equivalent / pop.equivalent) ** 3
        study.run(f"pixels_{j}", y, HEADLINE, extra=extra, p=pop)
    for j, f in enumerate(flight["flight"]):
        # Drop the indicated flight from the composition constraints. Keep the
        # pooled CDF only as a fixed benchmark since the marks lack flight IDs.
        by = study.obs.by_size.copy()
        by[j] = 0.0
        by /= by.sum()
        obs = replace(study.obs, by_size=by)
        sizes_left = study.tables["sizes"].filter(pl.col("flight") != f)
        n_carriers = flight["ec"].sum() - flight["ec"][j]
        capacity = pooled(sizes_left)["count"].to_numpy() / n_carriers
        pop = replace(study.p, weights=by.sum(axis=0), capacity=capacity)
        extra = assign(pop, study.grid, obs)
        study.run(f"omit_{f}", study.spectra[550], HEADLINE, extra=extra, p=pop)

    # Extrapolate the relative DPOPS size tilt over the two whole bands.
    # Keep each flight's S1 total and EC count. This is not an inlet correction.
    check = (
        study.tables["flight_check"].filter(pl.col("flight") > 0).sort("flight")
    )
    factor = (
        check["counter_ratio"].to_numpy() / check["imaging_ratio"].to_numpy()
    )
    panel = study.tables["sizes"].filter(
        (pl.col("flight") > 0) & pl.col("j").is_between(-16, -2)
    )
    counts = panel.sort("flight", "j")["count"].to_numpy().reshape(6, -1)
    for exponent in (0.5, 1.0):
        shift = np.where(
            study.p.diameter[None, :] < 316.23, factor[:, None] ** exponent, 1.0
        )

        def tilt(values, shift=shift):
            changed = values * shift
            return changed * (values.sum(axis=1) / changed.sum(axis=1))[:, None]

        with_counts = tilt(counts)
        by = tilt(study.obs.by_size)
        obs = replace(study.obs, by_size=by)
        pop = replace(
            study.p,
            weights=by.sum(axis=0),
            capacity=with_counts.sum(axis=0) / 135,
        )
        assert np.all(pop.weights <= pop.capacity)
        extra = assign(pop, study.grid, obs)
        study.run(
            f"tilt_{exponent}", study.spectra[550], HEADLINE, extra=extra, p=pop
        )


def detector(study):
    """Repeat on a smaller grid as forward maps are the expensive step."""
    p = study.p
    maps = pl.concat(
        [test_maps(p, draws=16, sub=3), test_maps(p, draws=64, sub=4)]
    )
    grid = states(p)
    extra = assign(p, grid, study.obs)
    values = spectra(p, grid)
    # Pilot detector outputs on unrescaled size frequencies differ only for
    # zero-frequency states. Recompute the full response for the current grid.
    obs = response(p, grid, 128)
    study.run("camera_ideal", values, grid=grid, extra=extra)
    study.run(
        "camera_128",
        values,
        grid=grid,
        extra=extra,
        base_settings=dict(response=obs),
    )
    counts = obs[:, 3]
    usable = p.weights[grid[0]] > 0
    info = pl.DataFrame(
        [
            dict(
                states=len(counts),
                nonempty=usable.sum(),
                pass90=np.sum(counts >= 0.9 * 128),
                any_detected=(counts > 0).sum(),
            )
        ]
    )
    return dict(camera=maps, camera_check=info)
