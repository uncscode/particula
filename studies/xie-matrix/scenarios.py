"""Counterexamples to transferring a single evaporation trace between loadings."""

import numpy as np
import oracle
import polars as pl
from exposure import integrated
from matrix import Host, conductance, match_mixture
from transport import match_diffusion, retention, run, traverse


def references(x):
    """Keep the post hoc W1c/F11 pair and the strongest tabulated suppression."""
    for name in ("W1c", "F11", "W1a"):
        c = 10 ** x.filter(pl.col("sample") == name)["log_c"].item()
        fitted = oracle.match(c)
        yield (
            name,
            {
                "literal": Host(c),
                "blocked": match_mixture(c),
                "diffusion": Host(13.0, 0.0, 1.0, fitted, 2.0),
            },
        )


def pulse_tests(x):
    """Simulate a closed step response, reciprocal pulses and late leakage."""
    times = np.unique(
        np.r_[
            0.0,
            np.geomspace(5, 86400, 80),
            30.0,
            60.0,
            300.0,
            900.0,
            1800.0,
            3600.0,
            10800.0,
        ]
    )
    rows = []
    fits = []
    for name, rivals in references(x):
        low = rivals["literal"]
        blocked = rivals["blocked"]
        rate = conductance(5.0) * (1 + low.c / 5)
        assert (
            abs(
                rate
                - conductance(5.0, alpha=blocked.alpha)
                * (blocked.mobile + 13 / 5)
            )
            < 1e-12
        )
        e0 = low.c / (low.c + 5) * (-np.expm1(-rate * times))
        for code, host in rivals.items():
            fits.append(
                dict(
                    sample=name,
                    model=code,
                    k=host.c,
                    mobile=host.mobile,
                    alpha=host.alpha,
                    db=host.db,
                    source_gp=host.c / 50,
                )
            )
            for mass in (1.0, 5.0, 20.0):
                e, u, left = host.transfer(times, mass=mass)
                r = left + host.c / 50 * u
                assert np.max(abs(r - 1 + (1 - mass / 50) * e)) < 1e-8
                if mass == 5 and code in ("literal", "blocked"):
                    assert np.max(abs(e - e0)) < 1e-10
                if mass == 5 and code == "diffusion":
                    assert abs(e[times == 900][0] - e0[times == 900][0]) < 3e-5
                for t, escape, uptake, ratio in zip(
                    times, e, u, r, strict=True
                ):
                    rows.append(
                        dict(
                            sample=name,
                            model=code,
                            mass=mass,
                            t_s=t,
                            escape=escape,
                            uptake=uptake,
                            particle_ratio=ratio,
                        )
                    )
    return {"fits": pl.DataFrame(fits), "pulses": pl.DataFrame(rows)}


def plumes(x):
    """Three-hour, isothermal, chemically inert histories and rival initial states."""
    rows = []
    history = []
    leaks = []
    for sample, rivals in references(x):
        for initial in (5.0, 50.0):
            for code in ("literal", "blocked"):
                host = rivals[code]

                def case(tag, **kw):
                    simulation = host.plume(initial=initial, steps=1920, **kw)
                    ratio = simulation[-1, 2]
                    gp = simulation[0, 3]
                    rows.append(
                        dict(
                            sample=sample,
                            model=code,
                            initial=initial,
                            change=tag,
                            gas_particle=gp,
                            m_end=simulation[-1, 1],
                            per_particle=ratio,
                            per_total=ratio / (1 + gp),
                        )
                    )
                    return simulation

                series = case("baseline")
                reference = oracle.retention(host.c, host.mobile, initial)
                assert abs(series[-1, 2] - reference) < 2e-6
                for seconds, mass, p, g in series[::16]:
                    history.append(
                        dict(
                            sample=sample,
                            model=code,
                            initial=initial,
                            t_s=seconds,
                            mass=mass,
                            particle=p,
                            gas=g,
                            per_total=p / (p + g),
                        )
                    )
                for g in (0.0, 0.1, 1.0, 2.6, rivals["literal"].c / initial):
                    case(f"gas_{g:.6f}", gas_ratio=g)
                for bg in (0.5, 2.0):
                    case(f"background_{bg:g}", background=bg)
                for d in (100.0, 400.0):
                    case(f"diameter_{d:g}", diameter=d)
                case("slow_dilution", rate=0.09)
                case("short", hours=1.0)
                if code == "literal":
                    continue
                for db in (1e-23, 1e-21, 1e-20, 1e-19):
                    leaky = Host(13.0, host.mobile, host.alpha, db, 2.0)
                    e, u, _ = leaky.transfer(np.array([900.0, 10800.0]))
                    for n, steps in ((48, 120), (96, 240)):
                        r = leaky.plume(initial=initial, n=n, steps=steps)[
                            -1, 2
                        ]
                        leaks.append(
                            dict(
                                sample=sample,
                                initial=initial,
                                n=n,
                                steps=steps,
                                db=db,
                                pulse_900=e[0],
                                pulse_10800=e[1],
                                uptake_900=u[0],
                                per_particle=r,
                                frozen=series[-1, 2],
                            )
                        )
    return {
        "plumes": pl.DataFrame(rows),
        "trajectories": pl.DataFrame(history),
        "leakage": pl.DataFrame(leaks),
    }


def mesh_tests(x):
    """Use independent continuous-sphere transforms, including loss and curvature-free limits."""
    rows = []
    times = np.array([30.0, 60.0, 300.0, 900.0, 3600.0, 10800.0])
    assert abs(oracle.collision() - conductance(5.0)) < 1e-12
    for label, rivals in references(x):
        c = rivals["literal"].c
        p, g, _ = integrated(Host(c), 1200.0, mass=10.0)
        assert np.max(abs(np.array([p, g]) - oracle.exposure(c))) < 1e-11
        slow = rivals["diffusion"]
        for loss in [0.0, 1 / 600]:
            for db in (
                [1e-23, 1e-21, 1e-20, slow.db] if label == "W1c" else [slow.db]
            ):

                def truth(**kwargs):
                    return np.array(
                        [
                            oracle.pulse(t, 13.0, db, loss=loss, **kwargs)
                            for t in times
                        ]
                    ).T

                ref = truth()
                verify = np.max(abs(ref - truth(a=26.0, terms=50, tail=40)))
                assert verify < 2e-8
                for power in (1.0, 2.0):
                    for n in (24, 48, 96, 192, 384):
                        e, u, _ = Host(13.0, 0.0, 1.0, db, power).transfer(
                            times, n=n, wall=loss
                        )
                        err = np.max(abs(ref - np.array([e, u])))
                        if n == 192 and power == 2:
                            assert err < 3e-5
                        rows.append(
                            dict(
                                sample=label,
                                loss=loss,
                                db=db,
                                power=power,
                                n=n,
                                transform_shift=verify,
                                max_error=err,
                            )
                        )
    return pl.DataFrame(rows)


def synthetic_descent(bins):
    """Flights only set the shape. Elapsed time and shared parcel are synthetic."""
    path = traverse(bins)
    target = bins["nemr_g_g"][-1] / bins["nemr_g_g"][0]
    fit = match_diffusion(path, 10**1.8, 101.0, target, n=96, steps=240)
    rows = []
    for c, db in ((13.0, None), (10**1.8, fit)):
        for n, steps in [
            (24, 120),
            (48, 240),
            (96, 240),
            (96, 480),
            (192, 480),
        ]:
            end = retention(run(path, c, 101.0, d_bulk=db, n=n, steps=steps))
            rows.append(
                dict(c=c, db=db, n=n, steps=steps, target=target, ratio=end)
            )
    return pl.DataFrame(rows)
