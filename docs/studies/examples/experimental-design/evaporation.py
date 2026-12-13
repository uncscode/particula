# %% [markdown]
# # Can vapor measurements separate slow diffusion from low volatility?
#
# A barely shrinking particle can contain slowly diffusing material or
# readily mixed material with a smaller saturation concentration. We give
# both explanations the same 220 nm initial diameter and twenty equal-mass
# organic components, and let each adjust its volatility scale during fitting.
# Each observation is a simulated experiment. The question is whether adding
# one chemically selective vapor channel changes what the diameter history
# can establish. [Factors controlling organic aerosol evaporation](https://doi.org/10.1002/2016GL072364)
#
# ## Predict particle size and the material that escapes
#
# Reuse the moving-shell solver from the [terpene viscosity
# study](../../literature/evaporation-and-uptake/liu-terpene/viscosity.md).
# At 297.15 K the component saturation concentrations span six decades.
# Each species has the same density, molar mass and gas diffusivity. The
# surface exchanges ideal-mixture vapor with a perfect sink. One model
# restricts radial diffusion to 3.16 × 10⁻²¹ m²/s. The other mixes rapidly
# at 10⁻¹⁵ m²/s and can compensate by lowering volatility. These prescribed
# values represent alternative model families for this simulated experiment.

# %%
import runpy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from particula.experimental_design import calibrate_test
from scipy.special import log_ndtr

TIMES = np.array([30.0, 60.0, 120.0])
DIAMETER_NM = 220.0
CSTAR = np.geomspace(1e-4, 1e2, 20)  # µg/m³ in the unscaled recipe
DIFFUSIVITY = (1e-15, 10**-20.5)  # low-volatility rival, slow diffusion
LOADING = (np.pi / 6) * (DIAMETER_NM * 1e-9) ** 3 * 1200 * 3e9 * 1e9


def radial_solver():
    source = Path("studies/liu-terpene/viscosity/radial/radial.py")
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for parent in (start, *start.parents):
            if (parent / source).is_file():
                return runpy.run_path(str(parent / source))
    raise FileNotFoundError(
        "Extract the complete example download including the radial solver."
    )


def forward(model, diffusivity, log_scale, shells=32):
    def gas_rates(radius):
        # The reference solver includes curvature and transition-regime transport.
        return (
            model["gas_speeds"](radius)[-1]
            / model["CSTAR"][-1]
            * CSTAR
            * 10**log_scale
        )

    time, retained, escaped, _ = model["solve_evaporation"](
        np.full(20, 0.05),
        TIMES,
        diffusivity,
        shells,
        initial_radius=0.5e-9 * DIAMETER_NM,
        gas_rates=gas_rates,
        grid_power=2.0,
    )
    i = np.searchsorted(time, TIMES)
    diameter = DIAMETER_NM * np.cbrt(retained[i])
    # The trap captures the five most volatile bins over the first 30 min.
    # Report collected mass per volume of carrier gas passed through the trap.
    gas_ug_m3 = escaped[-5:, i[0]].sum() * LOADING * 30 / (60 * TIMES[0])
    return np.r_[diameter, gas_ug_m3]


# %% [markdown]
# ## Refit both explanations to each simulated experiment
#
# The experimental unit is one independently prepared particle population.
# Three size readings share a 0.5 nm calibration offset. A 2 nm or 0.5 nm
# independent reading error compares two mobility-sizing designs. Replace
# these assumed standard deviations with calibration and repeatability from
# the instrument at the sizes of interest. For context, Wiedensohler et al.
# proposed a 3% routine sizing tolerance near 203 nm. An allowable bias
# and a standard deviation for peak location describe different errors.
# [Mobility size calibration](https://doi.org/10.1080/02786826.2017.1387229)
#
# The optional trap reports the first 30 min of emissions in a carrier-gas
# volume equivalent to one chamber volume per 30 s. The chamber contains
# 3,000 particles/cm³. Quantitative trapping and a common calibrated response
# to these five components are design assumptions. Readings below three blank
# standard deviations contribute the probability of a nondetection. The
# per-channel threshold is an instrument requirement. The 3 and 15 ng/m³
# limits correspond to about 0.37 and 1.8 pptv at 297 K and 1 atm for these
# 200 g/mol surrogates. PTR measurements illustrate how sensitivity varies
# with analyte and background. A campaign needs calibrated trap recovery,
# response factors and blank variability at the planned integration time. [PTR3 vapor sensitivity measurements](https://doi.org/10.1021/acs.analchem.6b05110)
#
# Fit a volatility multiplier separately in each model. Our finite template
# grid defines the parameter values admitted to the fit. Null calibration,
# fresh null validation and fresh alternative validation each repeat this
# search over the whole grid.


# %%
def evaluate(design, banks, truth, seed):
    size_sd, gas_sd = design
    covariance = np.diag(np.full(3, size_sd**2)) + 0.5**2 * np.ones((3, 3))
    whitening = np.linalg.inv(np.linalg.cholesky(covariance))

    def scores(mean, rng):
        size = rng.multivariate_normal(mean[:3], covariance, 2400)
        if gas_sd is not None:
            gas = rng.normal(mean[3], gas_sd, len(size))
            detected = gas >= 3 * gas_sd
        best = []
        for bank in banks:
            delta = (size[:, None, :] - bank[None, :, :3]) @ whitening.T
            log_like = -0.5 * np.sum(delta**2, axis=2)
            if gas_sd is not None:
                log_like[detected] -= (
                    0.5 * ((gas[detected, None] - bank[:, 3]) / gas_sd) ** 2
                )
                log_like[~detected] += log_ndtr(3 - bank[:, 3] / gas_sd)
            best.append(log_like.max(axis=1))
        return best[1] - best[0]

    streams = [np.random.default_rng(child) for child in seed.spawn(3)]
    result = calibrate_test(
        scores(truth[0], streams[0]),
        scores(truth[0], streams[1]),
        scores(truth[1], streams[2]),
    )
    return dict(
        power=result.power,
        false_positive_rate=result.false_positive_rate,
        power_interval=list(result.power_interval),
        table=result.table.tolist(),
    )


def simulate():
    model = radial_solver()
    # Profile both families across the same log10 multiplier grid around their
    # nominal volatility. Select the nominal rapid-mixing rival by size alone.
    pilot_grid = np.linspace(-4.0, 0.0, 33)
    slow = forward(model, DIFFUSIVITY[1], 0)
    pilot = np.array(
        [forward(model, DIFFUSIVITY[0], shift) for shift in pilot_grid]
    )
    rival_scale = pilot_grid[
        np.argmin(np.sum((pilot[:, :3] - slow[:3]) ** 2, axis=1))
    ]
    offsets = np.linspace(-0.5, 0.5, 17)
    banks = [
        np.array([forward(model, d, base + shift) for shift in offsets])
        for d, base in zip(DIFFUSIVITY, (rival_scale, 0.0), strict=True)
    ]
    truth = np.array([bank[len(offsets) // 2] for bank in banks])
    # Compare a finer shell calculation against the smallest measurement error.
    refinement = np.array(
        [
            forward(model, d, base, shells=64)
            for d, base in zip(DIFFUSIVITY, (rival_scale, 0.0), strict=True)
        ]
    )
    mesh_error = abs(refinement - truth)
    if np.any(mesh_error[:, :3] > 0.25) or np.any(mesh_error[:, 3] > 0.0005):
        raise ArithmeticError(
            "Mesh drift exceeds half the finest reading error"
        )
    designs = [(2.0, None), (0.5, None), (2.0, 0.005), (2.0, 0.001)]
    seeds = np.random.SeedSequence(90217).spawn(len(designs))
    tests = [
        evaluate(design, banks, truth, stream)
        for design, stream in zip(designs, seeds, strict=True)
    ]
    return dict(
        times_min=TIMES.tolist(),
        diameter_nm=truth[:, :3].tolist(),
        vapor_ug_m3=truth[:, 3].tolist(),
        rival_log10_scale=float(rival_scale),
        designs=designs,
        tests=tests,
        mesh_error=mesh_error.tolist(),
    )


# %% [markdown]
# ## Compare designs on the same particle populations
#
# The left panel shows the selected low-volatility rival alongside the
# diffusion-limited case. The right panel asks how often the experiment detects
# slow diffusion after allowing each explanation to refit the measured data.
# Error bars are Wilson intervals from alternative campaigns, conditional on
# the threshold established in the independent calibration set.


# %%
def plot_results(report):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4.2), layout="constrained"
    )
    for row, label, marker in zip(
        report["diameter_nm"],
        ["Low volatility", "Slow diffusion"],
        ["o", "s"],
        strict=True,
    ):
        left.plot(
            [0, *report["times_min"]], [220, *row], marker=marker, label=label
        )
    left.set(
        xlabel="Evaporation time (min)", ylabel="Simulated dry diameter (nm)"
    )
    left.legend()
    names = [
        f"{sd:g} nm\nsize only"
        if gas is None
        else f"{sd:g} nm\n{3 * gas * 1000:g} ng/m³"
        for sd, gas in report["designs"]
    ]
    power = np.array([row["power"] for row in report["tests"]])
    limits = np.array([row["power_interval"] for row in report["tests"]]).T
    right.errorbar(
        names,
        power,
        yerr=abs(limits - power),
        fmt="o",
        label="Power (95% interval)",
    )
    right.plot(
        names,
        [r["false_positive_rate"] for r in report["tests"]],
        "s",
        label="False-positive rate",
    )
    right.set(
        xlabel="Sizing precision and vapor detection limit",
        ylabel="Fraction of simulated experiments",
        ylim=(-0.03, 1.04),
    )
    right.tick_params(axis="x", labelsize=9)
    right.legend(fontsize=9)
    print(
        "Collected vapor (ng/m³ carrier), low volatility and slow diffusion:",
        np.round(np.array(report["vapor_ug_m3"]) * 1000, 2),
    )
    print(
        "Maximum change on doubling shells (nm, nm, nm, µg/m³):",
        np.max(report["mesh_error"], axis=0),
    )
    return fig


if __name__ == "__main__":
    report = simulate()
    plot_results(report)
    plt.show()

# %% [markdown]
# ## Match the vapor trap to the predicted signals
#
# At 120 minutes the predicted diameters differ by only 0.74 nm. Improving
# the sizing precision from 2 to 0.5 nm raises power from 7% to 19%.
# The vapor measurement adds a clue about *which* material escaped.
#
# Compare the trap limit with both predicted concentrations in the carrier
# gas. The low-volatility rival gives 21.7 ng/m³ and slow diffusion gives
# 9.8 ng/m³. A 15 ng/m³ limit falls between them, so a nondetection favors
# slow diffusion at these fitted values. Noise can still put either reading
# on the other side of the limit. With 2 nm sizing this design detects slow
# diffusion in only 29% of simulated campaigns.
#
# The 3 ng/m³ design lowers the noise as well as the limit. Both signals
# now sit above the limit, so the fit can usually use their magnitudes.
# It detected slow diffusion in all 2,400 simulated alternative campaigns.
# Verify that the trap achieves the assumed 1 ng/m³ noise SD on blanks
# before expecting comparable performance.
#
# These comparisons condition on the chosen volatility family, diffusivities,
# and collection model. An additional test would fit compound-dependent
# response factors and compare a second initial diameter on held-out fills.
