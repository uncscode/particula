"""Compare opposing pulses with simultaneous integrated gas and particle samples.

The gas-start experiment begins with no labeled tracer on the host. Measurements
are normalized by the nominal tracer dose. Zero loss time denotes no sink.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from design import ALPHA, CAMPAIGNS, ed
from matrix import Host, conductance
from scipy.linalg import expm
from scipy.stats import norm
from transport import evolve


def integrated(
    host,
    end=900.0,
    start=0.0,
    mass=5.0,
    loss_min=10.0,
    n=192,
    diameter=200.0,
    initial=None,
):
    """Exact window means per initial dose by integrating each eigenmode."""
    k = conductance(mass, diameter, host.alpha)
    loss = 1 / (60 * loss_min) if loss_min else 0.0
    gas, system = host.operator(mass, k, diameter * 0.5e-9, n, loss)
    root, values, vectors = system
    if initial is None:
        initial = np.zeros_like(root)
        initial[gas] = 1.0
    assert 0 <= start < end and abs(1 - initial.sum()) < 1e-8
    width = end - start
    z = values * width
    w = np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
    amps = vectors.T @ (initial / root)
    avg = root * (vectors @ (amps * np.exp(values * start) * w))
    end_state = evolve(initial, end, system)
    before = evolve(initial, start, system)
    assert abs(avg[gas] * loss * width + end_state.sum() - before.sum()) < 1e-7
    p = avg.sum() - avg[gas]
    if start == 0 and initial[gas] == 1:
        assert p <= mass / host.c * avg[gas] + 1e-8
    return p, avg[gas], end_state


def validate_exposure():
    """Test a time-varying measured vapor input, finite diffusion, and late starts."""
    rng = np.random.default_rng(41715)
    rows = []
    for size in (100.0, 200.0, 400.0):
        for db in (0.0, 1e-22, 1e-19, 1e-16):
            c = 11.0
            m = 5.5
            n = 24
            host = Host(c) if not db else Host(c, 0.0, 1.0, db)
            k = conductance(m, size, host.alpha)
            gas, op = host.operator(m, k, size * 0.5e-9, n)
            root, lam, v = op
            full = (root[:, None] * v * lam) @ (v.T / root)
            keep = np.arange(len(lam)) != gas
            # Substitute an arbitrary nonnegative piecewise-constant gas
            # history. The linear integral identity needs no gas loss model.
            b = full[keep][:, keep]
            source = full[keep, gas]
            capacity = np.linalg.solve(-b, source).sum()
            assert abs(capacity - m / c) < 1e-6
            step = np.zeros((len(b) + 2, len(b) + 2))
            step[:-2, :-2] = b
            step[:-2, -2] = source
            step[-1, :-2] = 1
            update = expm(step * 30)
            x = np.zeros(len(step))
            exposure = 0.0
            for factor, g in zip(
                rng.uniform(0.2, 1, 80), rng.exponential(size=80), strict=True
            ):
                x[-2] = factor * g
                x = update @ x
                exposure += 30 * factor * g
                assert x[-1] <= capacity * exposure + 1e-6
            missing = np.linalg.solve(-b, x[:-2]).sum()
            err = x[-1] + missing - capacity * exposure
            assert abs(err) < 1e-5
            rows.append(
                dict(
                    diameter=size,
                    db=db,
                    capacity=capacity,
                    exposure_s=exposure,
                    particle_s=x[-1],
                    terminal_s=missing,
                    error_s=err,
                )
            )
    return pl.DataFrame(rows)


def choose_grid(low):
    """Declared design grid. Independent campaigns are reserved for confirmation."""
    rows = []
    for alpha in (1.0, 0.5, 0.1):
        for loss in (5.0, 10.0, 30.0):
            host = Host(low, alpha=alpha)
            for mass in (
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.5,
                10.0,
                12.0,
                15.0,
                20.0,
                30.0,
            ):
                for end in (
                    300.0,
                    600.0,
                    900.0,
                    1200.0,
                    1800.0,
                    2700.0,
                    3600.0,
                ):
                    p, g, _ = integrated(host, end, mass=mass, loss_min=loss)
                    b = 1.1 * mass / 11
                    s = p - b * g
                    sd = np.hypot(1 + b, b) * np.hypot(0.02, 0.05 / np.sqrt(6))
                    rows.append(
                        dict(
                            k=low,
                            alpha=alpha,
                            loss_min=loss,
                            mass=mass,
                            end_s=end,
                            p=p,
                            g=g,
                            score=s,
                            sd=sd,
                            power=norm.sf(norm.isf(ALPHA) - (s - 0.01) / sd),
                        )
                    )
    return pl.DataFrame(rows)


def confirm(df):
    """Validate a 20 min pair of samplers at <=11 µg/m³ on new random streams.

    Independent primary channels are particle and total. Test one condition
    per experiment. Calibration and null are identical for both alternatives.
    """
    anchors = dict(
        zip(df["sample"], 10.0 ** df["log_c"].to_numpy(), strict=True)
    )
    cases = []
    for n in (6, 8, 12):
        for shared in (0.02, 0.01):
            seed = 805440 + n * 100 + round(100 * shared)
            sd = np.sqrt(5) * np.hypot(shared, 0.05 / np.sqrt(n))

            def noise(index):
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, index])
                )
                read = rng.normal(0.0, 0.05, (CAMPAIGNS, n, 2)).mean(axis=1)
                read += rng.normal(0.0, shared, (CAMPAIGNS, 2))
                return 2 * read[:, 0] - read[:, 1]

            cal = 0.01 + noise(0)
            null = 0.01 + noise(1)
            for i, sample in enumerate(("W1c", "F11")):
                p, g, _ = integrated(
                    Host(anchors[sample]), 1200.0, mass=10.0, loss_min=10.0
                )
                alt = p - g + noise(2 + i)
                values = ed.calibrate_test(cal, null, alt, alpha=ALPHA)
                thresholds = [
                    ed.calibrate_test(
                        0.01 + noise(4 + j), null, alt, alpha=ALPHA
                    ).threshold
                    for j in range(3)
                ]
                expected = 0.01 + norm.isf(ALPHA) * sd
                assert abs(expected - values.threshold) < 0.09 * sd
                cases.append(
                    dict(
                        sample=sample,
                        n=n,
                        shared=shared,
                        run_sd=0.05,
                        p=p,
                        g=g,
                        total=p + g,
                        score=p - g,
                        share=p / (p + g),
                        seed=seed,
                        sd=sd,
                        cutoff=values.threshold,
                        analytic_cutoff=expected,
                        calibration_min=min(thresholds),
                        calibration_max=max(thresholds),
                        trials=CAMPAIGNS,
                        false_calls=int(values.table[0, 1]),
                        true_calls=int(values.table[1, 1]),
                        fp=values.false_positive_rate,
                        fp_lo=values.false_positive_interval[0],
                        fp_hi=values.false_positive_interval[1],
                        power=values.power,
                        power_lo=values.power_interval[0],
                        power_hi=values.power_interval[1],
                        analytic_power=norm.sf((expected - p + g) / sd),
                        adverse_power=norm.sf((expected - p + g + 0.01) / sd),
                    )
                )
    return pl.DataFrame(cases)


def faults(df):
    """Failure surfaces at the chosen loading and collection time."""
    anchors = dict(
        zip(df["sample"], 10.0 ** df["log_c"].to_numpy(), strict=True)
    )
    labels = {
        "W1c": anchors["W1c"],
        "F11": anchors["F11"],
        "null": 11.0,
        "May": 13.0,
    }
    rows = []
    for sample, k in labels.items():
        for condition, params in {
            "base": {},
            "no_wall": {"loss_min": 0.0},
            "loss5": {"loss_min": 5.0},
            "loss30": {"loss_min": 30.0},
            "loss90": {"loss_min": 90.0},
            "M9": {"mass": 9.0},
            "M11": {"mass": 11.0},
            "M15": {"mass": 15.0},
            "alpha0.1": {"alpha": 0.1},
            "alpha0.5": {"alpha": 0.5},
            "D1e-20": {"mobile": 0.0, "db": 1e-20},
            "D1e-18": {"mobile": 0.0, "db": 1e-18},
            "100nm": {"diameter": 100.0},
            "400nm": {"diameter": 400.0},
            "late60": {"start": 60.0},
            "late300": {"start": 300.0},
            "late900": {"start": 900.0},
        }.items():
            opts = {"mass": 10.0, "end": 1200.0, "loss_min": 10.0, **params}
            host = Host(
                k,
                **{
                    key: opts.pop(key)
                    for key in ("alpha", "mobile", "db")
                    if key in opts
                },
            )
            p, g, _ = integrated(host, **opts)
            for gain in (
                [-0.25, -0.15, 0.0, 0.15, 0.25]
                if condition == "base"
                else [0.0]
            ):
                s = p - g + 2 * p * gain
                sd = np.sqrt(5) * np.hypot(0.02, 0.05 / np.sqrt(8))
                rows.append(
                    dict(
                        sample=sample,
                        k=k,
                        condition=condition,
                        p=p,
                        g=g,
                        gain=gain,
                        score=s,
                        call_probability=norm.sf(
                            norm.isf(ALPHA) + (0.01 - s) / sd
                        ),
                    )
                )
    return pl.DataFrame(rows)
