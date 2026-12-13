# %% [markdown]
# # Can a DMA–CCN scan resolve organic co-condensation?
#
# A differential mobility analyzer (DMA) selects a narrow band of dry
# diameters. A cloud condensation nuclei (CCN) counter then exposes those
# particles to supersaturated air and counts optically detectable droplets.
# Water uptake varies with the activity model. Uptake of an organic vapor
# after size selection can also change the counts because the growing drop
# contains more solute than the original dry seed. We separate those effects
# by crossing ideal or BAT activities with fixed or exchanging organic mass.
# All measurements below are simulated.
# [Co-condensation and activation](https://doi.org/10.1038/ngeo1809)
#
# ## Grow droplets during a size-selected scan
#
# The seed is a homogeneous organic surrogate with the molar mass, density,
# and O:C of glutaric acid. Its volatility and vapor supply are prescribed.
# The model resolves a lognormal DMA passband about each selected diameter.
# We integrate the transmitted fraction above the optical cutoff using the dry
# size where it is crossed. A supplied flow maintains water and organic vapor
# at their inlet concentrations throughout the exposure.
# A table of native Particula binary activities supplies both surface pressures.
# [BAT water and organic activities](https://doi.org/10.5194/acp-19-13383-2019)

# %%
import matplotlib.pyplot as plt
import numpy as np
from particula.experimental_design import calibrate_test
from particula.gas.properties.thermal_conductivity import (
    get_thermal_conductivity,
)
from particula.particles import (
    ActivityBAT,
    ActivityIdealMolar,
    get_kelvin_radius,
)
from particula.particles.properties.kappa_kohler import (
    get_kappa_kohler_critical_dry_diameter,
)
from scipy.constants import R
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse import bmat, eye
from scipy.special import ndtr, ndtri

TEMP = 298.15
MW = np.array([0.01801528, 0.132115])
RHO = np.array([1000.0, 1424.0])
KELVIN = np.array(
    [get_kelvin_radius(0.072, d, m, TEMP) for d, m in zip(RHO, MW)]
)
DIAMETER = np.array([65.0, 100.0])
SS = np.linspace(0.025, 1.20, 236)  # percent water supersaturation


def activity_function(law):
    """Interpolate activities in log water/organic volume ratio."""
    strategy = (
        ActivityIdealMolar(MW)
        if law == "ideal"
        else ActivityBAT(MW[1], 0.8, RHO[1])
    )
    x = np.linspace(-16, 24, 1801)
    q = np.exp(x)
    mass = np.column_stack([q * RHO[0], np.full_like(q, RHO[1])])
    aw, ao = strategy.neutral_activities(
        mass, TEMP, [0, 1], np.ones(q.size, bool)
    ).T

    # In the dilute limit log(aw) ~ 1/q. Interpolate the scaled
    # deficit to retain resolution near the Köhler maximum.
    def lookup(ratio):
        log_ratio = np.log(ratio)
        return (
            np.exp(np.interp(log_ratio, x, np.log(aw) * q) / ratio),
            np.interp(log_ratio, x, ao * (1 + q)) / (1 + ratio),
        )

    return lookup


# %% [markdown]
# Water vapor diffusion and heat conduction limit the growth rate. The organic
# vapor has an imposed concentration of 0.30 µg/m³ and pure-liquid saturation
# concentration of 0.20 µg/m³. It can exchange only in the co-condensing arm.
# Organic latent heating is neglected at this trace loading. Each droplet starts
# in water equilibrium at 90% RH. At the 10 s outlet a 1 µm optical threshold
# with a 6% log-width converts its wet diameter to detection probability.
# These operating settings describe the simulated counter. A calibrated
# counter's supersaturation profile and optical efficiency can replace them.


# %%
def scan(law, exchange, classes=25):
    activity = activity_function(law)
    z = np.linspace(-4.0, 4.0, classes)
    radii = 0.5e-9 * DIAMETER[:, None] * 1.08**z
    optical = 1e-6 * np.exp(0.06 * ndtri((np.arange(9) + 0.5) / 9))
    seed, cutoffs = np.broadcast_arrays(
        radii[:, None, :], optical[None, :, None]
    )
    shape = seed.shape
    seed, cutoffs = seed.ravel(), cutoffs.ravel()
    gas_diff = np.array([2.11e-5, 7e-6]) * (TEMP / 273.15) ** 1.94
    path = 3 * gas_diff / np.sqrt(8 * R * TEMP / (np.pi * MW))
    latent = 2.45e6
    rv = R / MW[0]
    thermal_resistance = (
        latent
        * (latent / (rv * TEMP) - 1)
        / (get_thermal_conductivity(TEMP) * TEMP)
    )

    def rhs(time, state, supersaturation):
        r2, organic = np.split(state, 2)
        wet = seed * np.sqrt(r2)
        water = np.maximum(r2**1.5 - organic, 1e-9)
        aw, ao = activity(water / organic)
        kn = path[:, None] / wet
        effective = (
            gas_diff[:, None]
            * (1 + kn)
            / (1 + (4 / 3 + 0.377) * kn + 4 / 3 * kn**2)
        )
        growth = 1 / (
            RHO[0] * (rv * TEMP / (effective[0] * 3169) + thermal_resistance)
        )
        ratio = aw * np.exp(KELVIN[0] / wet)
        dr2 = 2 * growth * (1 + supersaturation / 100 - ratio) / seed**2
        dorg = np.zeros_like(organic)
        if exchange:
            driving = (0.30 - 0.20 * ao * np.exp(KELVIN[1] / wet)) * 1e-9
            dorg = 3 * wet * effective[1] * driving / (RHO[1] * seed**3)
            dr2 += (2 / 3) * dorg / np.sqrt(r2)
        return np.r_[dr2, dorg]

    growth = np.array(
        [
            brentq(
                lambda g, r=r: activity(g**3 - 1)[0]
                * np.exp(KELVIN[0] / (r * g))
                - 0.9,
                1.00001,
                4.0,
            )
            for r in radii.ravel()
        ]
    ).reshape(radii.shape)
    start_r2 = np.broadcast_to(growth[:, None, :] ** 2, shape).ravel()
    ident = eye(seed.size, format="csr")
    pattern = bmat([[ident, ident], [ident, ident]], format="csr")

    def outlet(setpoints):
        result = solve_ivp(
            rhs,
            (0, 10),
            np.r_[start_r2, np.ones(seed.size)],
            args=(setpoints,),
            method="BDF",
            jac_sparsity=pattern,
            rtol=1e-5,
            atol=1e-7,
            t_eval=[10.0],
        )
        if not result.success:
            raise RuntimeError(result.message)
        r2, organic = np.split(result.y[:, -1], 2)
        if np.any(organic <= 0) or np.any(r2**1.5 <= organic):
            raise ArithmeticError("A droplet lost a material inventory")
        return 2 * seed * np.sqrt(r2)

    # Solve for the setpoint at which each particle just reaches its optical
    # cutoff. The outlet size changes steeply there. Bisection avoids jumps
    # caused by assigning an entire DMA size class to one setpoint.
    lo, hi = np.zeros(seed.size), np.full(seed.size, 1.8)
    if np.any(outlet(lo) >= cutoffs) or np.any(outlet(hi) <= cutoffs):
        raise ValueError("A critical supersaturation is outside the bracket")
    for _ in range(16):
        mid = (lo + hi) * 0.5
        detected = outlet(mid) >= cutoffs
        lo, hi = np.where(detected, lo, mid), np.where(detected, mid, hi)
    critical = ((lo + hi) * 0.5).reshape(shape)
    return passband_fraction(critical, z)


def passband_fraction(critical, z):
    """Integrate the DMA number distribution at each critical dry size."""
    fraction = []
    for cutoff_curves in critical:
        responses = []
        for curve in cutoff_curves:
            if np.any(curve[1:] > curve[:-1]):
                raise ValueError(
                    "Nonmonotone activation across the DMA passband"
                )
            crossing_z = np.interp(SS, curve[::-1], z[::-1], left=9, right=-9)
            responses.append(ndtr(-crossing_z))
        fraction.append(np.mean(responses, axis=0))
    return np.asarray(fraction)


# %% [markdown]
# ## Refit both interpretations of each scan
#
# Each campaign measures nine supersaturations per dry size. Given the
# upstream number sampled at each setting, activated counts are binomial.
# A common supersaturation calibration offset moves every point in the scan.
# For each candidate we fit the same offset, using the same bounds and Gaussian
# calibration constraint. Either activity law is available to both candidates.
# The score compares their best binomial likelihoods after this search.
# Repeat with fresh campaigns to estimate false positives and power. The counts
# and calibration standard deviations below are design assumptions. For scale,
# at 0.5% supersaturation an offset of 0.035 percentage points is a 7%
# relative error. Rose et al. report laboratory precision as good as 1% and
# field variability near 5% under their operating conditions.
# [CCN counter calibration experiments](https://doi.org/10.5194/acp-8-1153-2008)


# %%
def evaluate_design(curves, counts, offset_sd, settings, seed):
    shifts = np.linspace(-4 * offset_sd, 4 * offset_sd, 41)
    observations = 5000
    penalties = (shifts / offset_sd) ** 2 / 2

    def expected(curve, delta):
        return np.concatenate(
            [np.interp(settings + delta, SS, row) for row in curve]
        )

    banks = []
    for exchange in (False, True):
        bank = [
            expected(curves[law, exchange], shift)
            for law in ("ideal", "BAT")
            for shift in shifts
        ]
        banks.append(np.clip(bank, 1e-10, 1 - 1e-10))

    def scores(exchange, rng):
        offsets = rng.normal(0, offset_sd, observations)
        p = [expected(curves["BAT", exchange], offset) for offset in offsets]
        draw = rng.binomial(counts, p)
        scores_by_model = []
        for bank in banks:
            # Log-likelihood omits the candidate-independent combinatorial term.
            log_like = draw @ np.log(bank / (1 - bank)).T
            log_like += counts * np.log1p(-bank).sum(axis=1)
            log_like -= np.tile(penalties, 2)
            scores_by_model.append(log_like.max(axis=1))
        return scores_by_model[1] - scores_by_model[0]

    streams = [np.random.default_rng(s) for s in seed.spawn(3)]
    test = calibrate_test(
        scores(False, streams[0]),
        scores(False, streams[1]),
        scores(True, streams[2]),
    )
    return dict(
        power=test.power,
        false_positive_rate=test.false_positive_rate,
        table=np.asarray(test.table).tolist(),
        power_interval=list(test.power_interval),
        false_positive_interval=list(test.false_positive_interval),
    )


def simulate():
    curves = {
        (law, exchange): scan(law, exchange)
        for law in ("ideal", "BAT")
        for exchange in (False, True)
    }
    refined = scan("BAT", True, classes=49)
    grid_error = float(np.max(abs(refined - curves["BAT", True])))
    if grid_error > 0.002:
        raise ArithmeticError(
            "DMA refinement changed more than 0.2% of transmitted counts"
        )
    seed = np.random.SeedSequence(17209)
    designs = [(30, 0.035), (200, 0.035), (200, 0.008)]
    settings = np.linspace(0.21, 0.85, 9)
    tests = [
        evaluate_design(curves, n, sd, settings, s)
        for (n, sd), s in zip(designs, seed.spawn(3), strict=True)
    ]
    cases = []
    for (law, exchange), curve in curves.items():
        apparent = []
        for diameter, row in zip(DIAMETER, curve, strict=True):
            if not row[0] < 0.5 < row[-1] or np.any(np.diff(row) < -1e-5):
                raise ValueError("50% optical activation is not bracketed")
            s50 = np.interp(0.5, row, SS)
            apparent.append(
                brentq(
                    lambda k,
                    s50=s50,
                    diameter=diameter: get_kappa_kohler_critical_dry_diameter(
                        k, 1 + s50 / 100, 2 * KELVIN[0]
                    )
                    - diameter * 1e-9,
                    0.0,
                    3.0,
                )
            )
        cases.append(
            dict(
                law=law,
                exchange=exchange,
                fraction=curve.tolist(),
                apparent_kappa=apparent,
            )
        )
    return dict(
        ss_pct=SS.tolist(),
        diameter_nm=DIAMETER.tolist(),
        passband_refinement_error=grid_error,
        cases=cases,
        designs=designs,
        tests=tests,
        settings_pct=settings.tolist(),
    )


# %% [markdown]
# ## Read the curves beside the discrimination test
#
# Compare fixed and exchanging organic mass at a single dry diameter. The
# apparent κ is the constant-κ equilibrium inversion of the *observed* 50%
# crossing after 10 s. It includes both the finite growth time and the DMA
# passband. The second panel holds the physical predictions fixed and changes
# how precisely the activation curves are measured.


# %%
def plot_results(report):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4.2), layout="constrained"
    )
    ss = report["ss_pct"]
    for case in report["cases"]:
        color = "#21618c" if case["law"] == "BAT" else "#a65110"
        label = case["law"] + (" + vapor" if case["exchange"] else " fixed")
        left.plot(
            ss,
            case["fraction"][0],
            "--" if case["exchange"] else "-",
            color=color,
            label=label,
        )
        print(
            label,
            "apparent κ (65, 100 nm):",
            ", ".join(f"{k:.3f}" for k in case["apparent_kappa"]),
        )
    print(
        "Max change in detected fraction after DMA grid refinement:",
        f"{report['passband_refinement_error']:.4f}",
    )
    left.set(
        xlabel="Water supersaturation (%)",
        ylabel="Detected fraction (65 nm DMA)",
        ylim=(-0.02, 1.02),
    )
    left.legend(fontsize=9)
    names = [f"{n} counts\n{sd:.3f}% SD" for n, sd in report["designs"]]
    for field, marker, label in (
        ("power", "o", "Power"),
        ("false_positive_rate", "s", "False-positive rate"),
    ):
        rates = np.array([r[field] for r in report["tests"]])
        interval = (
            "power_interval" if field == "power" else "false_positive_interval"
        )
        bounds = np.array([r[interval] for r in report["tests"]]).T
        right.errorbar(
            names, rates, yerr=abs(bounds - rates), marker=marker, label=label
        )
    right.set(ylabel="Fraction of simulated campaigns", ylim=(-0.03, 1.03))
    right.legend()
    return fig


if __name__ == "__main__":
    report = simulate()
    plot_results(report)
    plt.show()

# %% [markdown]
# ## Choose a count target for the scan
#
# Co-condensation shifts the midpoint most at the smaller dry diameter.
# Under these dilute, water-rich outlet conditions the two activity laws
# produce nearly overlapping curves. The test looks for the displacement
# that remains after refitting both the activity law and calibration.
#
# Start by increasing the count per setpoint. With a calibration SD of
# 0.035 percentage points, counting 30 particles misses 3,006 of 5,000
# simulated co-condensation campaigns. Counting 200 misses only 132.
# At that count, tightening the calibration SD to 0.008 percentage points
# cuts the remaining misses to 65. That last step matters most if missing
# even two campaigns in a hundred would be costly.
#
# The rates are conditional on a BAT
# seed under each generating hypothesis. Applying this design to a campaign
# requires a measured DMA transfer function, an inlet vapor constraint, and a
# calibration over the selected supersaturation range. A residence-time scan
# would test whether growth kinetics shifts the retrieved κ.
