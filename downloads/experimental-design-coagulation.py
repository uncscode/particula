# %% [markdown]
# # Which particle losses distinguish two collision kernels?
#
# Switching from neutral hard spheres to particles that attract one another
# increases the predicted loss of dilute tracers to a bath of larger particles.
# A faster loss at one size can also be explained by stronger chamber dilution.
# Here two size channels sample the same chamber. Compare their losses first,
# then ask whether extra chamber preparations or better relative calibration
# make the kernel difference easier to detect.
#
# ## Swap the collision kernel
#
# Compute a Particula kernel at 298.15 K and 1 atm for neutral spherical
# particles. The tracer diameters are 3 and 12 nm. A constant bath contains
# $10^{11}$ collectors per m³ at 24 nm. With negligible tracer–tracer
# collisions, the loss over 300 s is $L=-\log(C_{end}/C_{start})=K N t$.
# The state supplies particle sizes and density for the kernel. Keeping the
# bath fixed is an analytical dilute-tracer approximation.
#
# The dispersion calculation uses a Hamaker constant of $8.9\times10^{-20}$ J,
# the scenario discussed in [Cai et al., supplement](https://doi.org/10.5194/acp-22-11529-2022-supplement).
# Relative permittivity 5.9 and density 1400 kg/m³ are scenario inputs.
# The [collision study](../../validation/coagulation/dispersion/van_der_waals.py)
# compares kernels with published measurements.

# %%
import numpy as np
import particula as par
from particula.experimental_design import evaluate_designs
from scipy.stats import norm

ALPHA = 0.05
CAMPAIGNS = 10_000
SEED = 20261205
READOUT_SD = 0.06


def predicted_log_losses():
    """Return dimensionless log losses for two kernels and two tracers."""
    diameters_nm = np.array([3.0, 12.0, 24.0])
    particles = par.particles.create_particle_data_from_radii(
        radii=diameters_nm * 0.5e-9,
        population=[1, 1, 1],
        density=1400.0,
        distribution_type="discrete",
        charge=[0, 0, 0],
    )
    kernels = (
        par.dynamics.ChargedCoagulationStrategy(
            "discrete", par.dynamics.HardSphereKernelStrategy()
        ),
        par.dynamics.VanDerWaalsCoagulationStrategy("discrete", 8.9e-20, 5.9),
    )
    return np.array(
        [
            kernel.kernel(particles, 298.15, 101325.0)[:2, 2] * 1e11 * 300.0
            for kernel in kernels
        ]
    )


# %% [markdown]
# ## Turn the predicted losses into readings
#
# Each simulated campaign has a fixed number of independently prepared runs.
# In each run an unknown common dilution contributes 0.4–0.6 to both log
# losses. Each size channel has independent Gaussian readout error (SD 0.06)
# and a residual calibration drift shared across the campaign. Drift here
# means a change in response between the start and end readings. A constant
# concentration gain cancels from their ratio. These are assumed high-count
# uncertainties to explore. To design an experiment, estimate readout
# variability from repeats and relative drift from paired reference scans.
#
# Fitting a free common loss to the two channels for either kernel leaves
# one identifiable contrast, the difference between their log losses. Orient
# it toward the dispersion prediction so that large scores favor dispersion.
# At one size alone each kernel could fit the observed loss exactly.


# %%
def campaign_scores(
    prediction, baseline, direction, runs, drift_sd, campaigns, rng
):
    """Simulate a score for each campaign, profiling out dilution per run."""
    calibration = rng.normal(0, drift_sd, (campaigns, 1, 2))
    dilution = rng.uniform(0.4, 0.6, (campaigns, runs, 1))
    readout = rng.normal(0, READOUT_SD, (campaigns, runs, 2))
    observed = prediction + dilution + calibration + readout
    contrast = (observed[:, :, 0] - observed[:, :, 1]).mean(axis=1)
    return direction * (contrast - baseline)


# %% [markdown]
# ## Count false detections and missed differences
#
# Within each proposed design, one set of hard-sphere campaigns sets a
# threshold. Two fresh sets estimate how often it is exceeded under each
# kernel. Each set contains 10,000 campaigns. The closed-form Gaussian
# calculation in the [power derivation](../../../theory/methods/experimental-design.md#how-many-independent-runs-help)
# checks the simulated power at the same frozen threshold.


# %%
def simulate():
    """Return the physical contrast, decisions and uncertainty by design."""
    losses = predicted_log_losses()
    baseline, alternative = losses[:, 0] - losses[:, 1]
    effect = alternative - baseline
    designs = {
        "two runs": (2, 0.06),
        "eight runs": (8, 0.06),
        "tighter calibration": (8, 0.015),
    }

    def scores(settings, truth, campaigns, rng):
        prediction = losses[0] if truth == "null" else losses[1]
        runs, drift = settings
        return campaign_scores(
            prediction, baseline, np.sign(effect), runs, drift, campaigns, rng
        )

    results = evaluate_designs(
        designs, scores, campaigns=CAMPAIGNS, seed=SEED, alpha=ALPHA
    )
    rows = []
    for label, result in results.items():
        runs, drift = designs[label]
        sd = np.sqrt(2 * (drift**2 + READOUT_SD**2 / runs))
        rows.append(
            {
                "runs": runs,
                "drift_sd": drift,
                "threshold": result.threshold,
                "table": result.table.tolist(),
                "power": result.power,
                "power_interval": list(result.power_interval),
                "false_positive_rate": result.false_positive_rate,
                "false_positive_interval": list(result.false_positive_interval),
                "analytical_power": norm.sf(
                    (result.threshold - abs(effect)) / sd
                ),
            }
        )
    return {
        "log_losses": losses.tolist(),
        "tracer_nm": [3, 12],
        "contrast_change": effect,
        "designs": rows,
        "seed": SEED,
        "campaigns_per_group": CAMPAIGNS,
        "alpha": ALPHA,
        "readout_sd": READOUT_SD,
    }


# %% [markdown]
# ## Compare replication with calibration
#
# The left panel shows the physical change in a measurable concentration
# ratio. The right panel shows the chance of detecting that change under each
# design, alongside false detections in fresh hard-sphere campaigns. Error
# bars give conditional 95% Wilson intervals from the simulated campaigns.


# %%
def plot_results(report):
    """Plot predicted survival and the operating characteristics of the test."""
    import matplotlib.pyplot as plt
    from particula import plotting

    with plt.style.context("particula.default"):
        fig, (loss_ax, power_ax) = plotting.subplots(1, 2)
        x = np.arange(2)
        for index, (label, color) in enumerate(
            (("Hard sphere", "teal"), ("Dispersion", "rust"))
        ):
            survival = np.exp(-np.asarray(report["log_losses"][index]))
            loss_ax.bar(
                x + (index - 0.5) * 0.34,
                survival,
                width=0.33,
                label=label,
                color=plotting.COLORS[color],
            )
        loss_ax.set(
            xticks=x,
            xticklabels=report["tracer_nm"],
            ylim=(0, 1.18),
            xlabel="Tracer diameter (nm)",
            ylabel="Fraction remaining",
            title="Loss to collectors in 300 s",
        )
        plotting.legend(loss_ax, placement="inside", loc="upper left", ncols=2)
        rows = report["designs"]
        for key, bounds, label, color, offset in (
            ("power", "power_interval", "Power", "teal", -0.07),
            (
                "false_positive_rate",
                "false_positive_interval",
                "False positives",
                "rust",
                0.07,
            ),
        ):
            rates = np.array([row[key] for row in rows])
            limits = np.array([row[bounds] for row in rows])
            power_ax.errorbar(
                np.arange(len(rows)) + offset,
                rates,
                yerr=np.stack((rates - limits[:, 0], limits[:, 1] - rates)),
                fmt="o",
                capsize=4,
                label=label,
                color=plotting.COLORS[color],
            )
        power_ax.axhline(report["alpha"], color="0.4", ls=":", lw=1)
        power_ax.set(
            xticks=np.arange(len(rows)),
            xticklabels=[f"{r['runs']} runs\n{r['drift_sd']:g}" for r in rows],
            xlabel="Runs and channel drift SD",
            ylabel="Fraction of campaigns",
            ylim=(-0.025, 1.08),
            title="Detection by design",
        )
        plotting.legend(power_ax, placement="inside", loc="upper left")
        plotting.fit(fig)
        plt.show()


if __name__ == "__main__":
    plot_results(simulate())

# %% [markdown]
# ## Check whether more runs can resolve the signal
#
# Even with eight runs, the expected shift in the log-loss contrast (0.136)
# falls below the detection threshold (0.146) at a channel drift SD of 0.06.
# Each run shares the same calibration error. Averaging more runs reduces
# readout noise but leaves that error intact. Going from two runs to eight
# raises power from 37% to just 45%.
#
# Check the drift with paired reference scans before scheduling more runs.
# At a drift SD of 0.015, the eight-run threshold drops to 0.059 and power
# reaches 98%. This design also flags 561 of 10,000 fresh hard-sphere
# campaigns. A strict 5% false-positive ceiling would require a more
# conservative threshold and fresh validation.
#
# This inference rests on a common size-independent dilution and a stable
# collector bath. A size-dependent inlet loss could imitate the paired
# contrast. Measuring blank-chamber losses across both diameters supplies a
# check on that assumption before attributing a difference to dispersion.
