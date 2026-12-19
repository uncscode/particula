"""What incomplete sampling, changing mobility and wall loss can hide."""

import numpy as np
import polars as pl
from exposure import integrated
from matrix import Host, conductance
from scipy.linalg import expm
from scipy.stats import norm
from transport import diagonalize, radial


def port_checks():
    """Compare missed early signal with a common delay of the whole trace."""
    rows = []
    duration = 1200.0
    for m in (10.0, 11.0):
        for c in (11.0, 13.0, 10**0.68, 10**0.72):
            for mode in ("missed", "delayed"):
                for seconds in (0.0, 15.0, 30.0, 60.0, 120.0):
                    lo, hi = (
                        (seconds, duration)
                        if mode == "missed"
                        else (0.0, duration - seconds)
                    )
                    p, g, _ = integrated(Host(c), hi, lo, m)
                    p, g = np.array([p, g]) * (hi - lo) / duration
                    rows.append(
                        dict(
                            mode=mode,
                            seconds=seconds,
                            k=c,
                            m=m,
                            p=p,
                            g=g,
                            score=p - g,
                            gain2=p - g + 0.04 * p,
                            bleed15=p - g + 0.03 * g,
                            gas_loss3=p - g + 0.03 * g,
                            low_total3=p - g + 0.03 * (p + g),
                        )
                    )
    return pl.DataFrame(rows)


def changing_rates():
    """One well-mixed label pool. Close exchange but keep losing vapor."""
    k = conductance(11.0)
    # M = K = 11, so the ratio of stationary capacities is always 1.
    rows = []
    for second in (1.0, 0.1, 0.001):
        x = np.array([0.0, 1.0, 0.0, 0.0])
        for t, corr in [(120.0, 1.0), (1080.0, second)]:
            f = k * corr
            aug = np.array(
                [
                    [-f, f, 0.0, 0.0],
                    [f, -f - 1 / 300, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                ]
            )
            x = expm(t * aug) @ x
        rows.append(
            dict(
                factor=second,
                particle=x[0],
                gas=x[1],
                mean_p=x[2] / 1200,
                mean_g=x[3] / 1200,
                area_ratio=x[2] / x[3],
            )
        )
    assert rows[0]["area_ratio"] <= 1 < rows[-1]["area_ratio"]
    return pl.DataFrame(rows)


def chamber_score(host, mass, diameter, start, end, n=96):
    """Gas held at one unit, initially unlabelled host, fixed size and mass.

    Integrate the particle deficit from the stationary profile. An isolated
    fraction remains unlabelled. Gas consumed at time t is k (1−p_s/p_eq).
    """
    k = conductance(mass, diameter, host.alpha)
    a = host.mobile
    q = host.c / mass
    amount, instant = 0.0, 0.0

    def window(lam):
        return (
            np.exp(lam * start)
            * np.expm1(lam * (end - start))
            / (lam * (end - start))
        )

    if a:
        amount += a * (1 - window(-k * q)) / q
        instant += a * (-np.expm1(-k * q * end)) / q
    if a < 1 and host.db > 0:
        w, g = radial(n, diameter * 0.5e-9, host.db, q, k, host.grid_power)
        root, values, vec = diagonalize(w, g[:-1], g[-1] / w[-1], -1)
        weights = (vec.T @ root) ** 2
        amount += (1 - a) / q * (1 - weights @ window(values))
        instant += (1 - a) / q * (1 - weights @ np.exp(values * end))
    assert 0 <= amount <= instant + 1e-8 <= 1 / q + 2e-8
    return amount, instant


def cap_sensitivity(df):
    """Independent alternatives normalized by the target gas concentration."""
    rows = []
    for name, c in zip(
        df["sample"], 10.0 ** df["log_c"].to_numpy(), strict=True
    ):
        if name not in ["F11", "W1c"]:
            continue
        for variant, model in {
            "ideal_mixing": Host(c),
            "alpha0.5": Host(c, alpha=0.5),
            "alpha0.1": Host(c, alpha=0.1),
            "slow": Host(c, 0.0, 1.0, 1e-20, 2.0),
            "intermediate": Host(c, 0.0, 1.0, 1e-18, 1.5),
            "rival": Host(13.0),
            "boundary": Host(11.0),
        }.items():
            for start in (0.0, 900.0):
                p, last = chamber_score(model, 10.0, 200.0, start, 1200.0)
                for ceiling in (1.1, 1.5):
                    se = np.hypot(0.02, 0.05 / np.sqrt(8))
                    cutoff = ceiling + 0.03 + norm.isf(0.04) * se
                    rows.append(
                        dict(
                            sample=name,
                            variant=variant,
                            start=start,
                            end=1200.0,
                            ceiling=ceiling,
                            mean=p,
                            terminal=last,
                            dose=1 + 1200 / 600 + last,
                            threshold=cutoff,
                            probability=norm.cdf((p - cutoff) / se),
                        )
                    )
    return pl.DataFrame(rows)


def robustness(native):
    """Separate physical score bias from random campaign and run errors."""
    from design import ALPHA, CAMPAIGNS, ed

    rows = []
    for j, example in enumerate(("W1c", "F11")):
        k = 10 ** (0.68 if j == 0 else 0.72)
        pair = native.filter(
            (pl.col("molar") == 0.16814)
            & (pl.col("k") == k)
            & (pl.col("dt") <= 0.5)
        )
        assert (
            len(pair) == 2
            and pair["score"].max() - pair["score"].min() < 0.0002
        )
        mu = pair["score"].min()
        for n in (8, 12, 16):
            for shared in (0.01, 0.02):
                seed = 191242 + n * 100 + int(100 * shared)

                # These are two possible media for one prechosen assay.
                # Reuse calibration and null draws between alternatives.
                def noise(index):
                    rng = np.random.default_rng(
                        np.random.SeedSequence([seed, index])
                    )
                    channels = rng.normal(0.0, shared, (CAMPAIGNS, 2))
                    channels += rng.normal(
                        0.0, 0.05 / np.sqrt(n), (CAMPAIGNS, 2)
                    )
                    return 2 * channels[:, 0] - channels[:, 1]

                budget = 0.03
                result = ed.calibrate_test(
                    budget + noise(0),
                    budget + noise(1),
                    mu - budget + noise(2 + j),
                    alpha=ALPHA,
                )

                def sd(rho):
                    return np.sqrt(5 - 4 * rho) * np.hypot(
                        shared, 0.05 / np.sqrt(n)
                    )

                def power(rho=0.0, bias=-budget):
                    return norm.cdf(
                        (mu + bias - budget) / sd(rho) - norm.isf(ALPHA)
                    )

                cutoff = budget + norm.isf(ALPHA) * sd(0.0)
                assert abs(result.threshold - cutoff) < 0.07 * sd(0.0)
                max_noise = (
                    (mu - 2 * budget)
                    / (norm.isf(ALPHA) + norm.ppf(0.80))
                    / np.sqrt(5)
                )
                rows.append(
                    dict(
                        sample=example,
                        n=n,
                        shared=shared,
                        seed=seed,
                        bias=budget,
                        signal=mu,
                        score_sd=sd(0.0),
                        trials=CAMPAIGNS,
                        threshold=result.threshold,
                        gaussian_cutoff=cutoff,
                        false_calls=int(result.table[0, 1]),
                        true_calls=int(result.table[1, 1]),
                        fp=result.false_positive_rate,
                        fp_upper=result.false_positive_interval[1],
                        power=result.power,
                        lower=result.power_interval[0],
                        upper=result.power_interval[1],
                        gaussian=power(),
                        centered=power(bias=0.0),
                        positive_rho=power(0.5),
                        negative_rho=power(-0.5),
                        max_channel_sd=max_noise,
                    )
                )
    return pl.DataFrame(rows)


def crossover():
    """Can swapping channels control fixed gain mismatch at the null boundary?"""
    rows = []
    for m in (10.0, 11.0):
        for c in (11.0, 13.0, 10**0.68, 10**0.72):
            for gain in (0.02, 0.05, 0.15):
                for late in (0.0, 30.0, 60.0):
                    p, g, _ = integrated(Host(c), 1200, late, m)
                    z = p - g
                    # A high, B low. Second preparation has a different dose.
                    first = 2 * p * (1 + gain) - (p + g) * (1 - gain)
                    second = 2 * p * (1 - gain) - (p + g) * (1 + gain)
                    assert abs(z - 0.5 * (first + second)) < 1e-12
                    rows.append(
                        dict(
                            m=m,
                            k=c,
                            late=late,
                            gain=gain,
                            ideal=z,
                            fixed=first,
                            balanced=0.5 * (first + second),
                            mismatch=(first + 0.9 * second) / 1.9,
                        )
                    )
    return pl.DataFrame(rows)


def candidates(inputs, lines):
    """Evaluate sample choice under both readings of the published figure."""
    from native import chamber

    rows = []
    for r in lines.filter(
        (pl.col("upper_k") == 450) & (pl.col("tolerance") == 12)
    ).iter_rows(named=True):
        sample = r["sample"]
        if sample not in ("W1a", "W1b", "W1c", "F11"):
            continue
        for protocol, logc in (
            ("workbook", r["table_log"]),
            ("legend", r["log_fit"]),
        ):
            k = 10**logc
            assert (
                abs(
                    inputs["mixtures"]
                    .filter(pl.col("sample") == sample)["log_c"]
                    .item()
                    - r["table_log"]
                )
                < 1e-12
            )
            finite = chamber(k=k, dt=0.5, molar=0.16814)
            conditions = {
                "mixed": Host(k),
                "alpha0.5": Host(k, alpha=0.5),
                "alpha0.1": Host(k, alpha=0.1),
                "slow": Host(k, 0.0, 1.0, 1e-20, 2.0),
                "intermediate": Host(k, 0.0, 1.0, 1e-18, 1.5),
                "wall5": Host(k),
            }
            for value in (-0.2, -0.05, 0.05, 0.2):
                conditions[f"shift{value:+g}"] = Host(10 ** (logc + value))

            def add(variant, trial, p, g):
                z = p - g

                def prob(n, shared):
                    sd = np.sqrt(5) * np.hypot(shared, 0.05 / np.sqrt(n))
                    return norm.cdf((z - 2 * 0.03) / sd - norm.isf(0.04))

                rows.append(
                    dict(
                        sample=sample,
                        source=protocol,
                        model=variant,
                        k=trial,
                        p=p,
                        g=g,
                        score=z,
                        power16=prob(16, 0.01),
                        power8=prob(8, 0.02),
                    )
                )

            add("native", k, finite["p"], finite["g"])
            for code, model in conditions.items():
                p, g, _ = integrated(
                    model,
                    end=1200,
                    mass=10.0,
                    loss_min=5.0 if code == "wall5" else 10.0,
                )
                add(code, model.c, p, g)
    return pl.DataFrame(rows)
