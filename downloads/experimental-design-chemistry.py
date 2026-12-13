# %% [markdown]
# # Which particle products return to the gas after a purge?
#
# A reaction can convert the same precursor into a volatile or a persistent
# product. Total particle mass can follow either pathway until vapor is
# removed. Swap the reaction product in Particula, fit both candidates, then
# ask whether a fragment measurement can resolve the ambiguity left by gas,
# mass, size and extinction measurements.
#
# Chamber dilution and fragment measurements revealed reversible uptake and
# evidence of persistent products in glyoxal experiments. Here all concentrations,
# rates, response weights and errors are prescribed for a simulated experiment.
# The dimensionless gain range 0.8–1.2 and the Gaussian standard deviations
# below are design assumptions. They can be replaced by instrument calibrations.
# [Galloway et al. (2009), Figure 6](https://doi.org/10.5194/acp-9-3331-2009)
#
# ## Change the reaction product
#
# A monodisperse population of 80 nm particles holds a precursor A.
# Both candidate reactions conserve one mole per mole. Product V can exchange
# with a gas reservoir. Product P remains suspended. A gas pulse at zero
# precedes first-order gas removal from 0.5 to 1.4 s. Short times and fast
# kinetics keep this illustrative experiment inexpensive. An exposure from
# 0.4 to 0.7 s spans the onset of the purge.

# %%
import matplotlib.pyplot as plt
import numpy as np
from particula.dynamics.chemistry.discovery import SearchResult, compile_network
from particula.dynamics.chemistry.inference import CandidateFit, fit_networks
from particula.dynamics.chemistry.observations import ObservationSeries
from particula.execution.chamber_fitting import ChamberFitExperiment
from particula.execution.chamber_observation import GasPurge
from particula.execution.inverse_chemistry import (
    ChamberReplay,
    SeededChamber,
    VaporExchange,
    simulate_chamber,
)
from particula.experimental_design import (
    Signals,
    calibrate_test,
    score_template_bank,
)
from studies.experimental_design.chemistry_response import responses

NAMES = ("gas:V", "particle:A", "particle:V", "particle:P", "particle:seed")
PATHS = (((0, -1, 1, 0, 0),), ((0, -1, 0, 1, 0),))
TIMES = np.array([0.3, 0.7, 1.1, 1.5])
STARTS = np.array([0.3, 0.4, 0.9, 1.3])
# Gas and organic kg/m³, one size-bin number/m³, extinction m⁻¹ and mol/m³.
CHANNELS = (
    ("gas:V", "kg/m3"),
    ("organic_mass", "kg/m3"),
    ("size_bin_0", "1/m3"),
    ("extinction_1064", "1/m"),
    ("fragment", "mol/m3"),
)
SD = np.array([3.0e-10, 3.5e-10, 1.5e9, 4.0e-9, 1.5e-9])
TRUE_RATE = 0.9
TRUE_GAIN = 1.03


def chamber(path):
    """Give both candidates the same available species, seed and transport."""
    species = {
        n: {"molar_mass_kg_per_mol": 0.1, "elements": {"X": 1}} for n in NAMES
    }
    mechanism = compile_network(path, species, [TRUE_RATE] * len(path))
    return SeededChamber(
        mechanism,
        dict.fromkeys(NAMES[1:], 1000.0),
        {"particle:A": 0.7, "particle:seed": 0.3},
        (VaporExchange("gas:V", "particle:V", 1e-5, 6e-8),),
        NAMES[1:4],
        ("gas:V",),
        (80e-9,),
        0.12,
        1,
    )


def setup(device, rate=TRUE_RATE, gain=TRUE_GAIN, release=True, selective=True):
    """Bind independently calibrated channels and exposure intervals."""
    operators, calibration = responses(gain, 0.2 if selective else 1.0)
    return dict(
        dose=[0.4e-9],
        rates=[rate],
        saturation=[4e-7 if release else 0.0],
        seed=[1e10, 80e-9, 1.0, 0.0],
        max_step=0.1,
        device=device,
        responses=operators,
        calibration=calibration,
        channels=CHANNELS,
        exposure_starts=STARTS,
        purge=GasPurge(0.5, 1.4, 1.8),
    )


def predict(path, **settings):
    """Evaluate one candidate at its rate and fragment calibration."""
    return simulate_chamber(chamber(path), TIMES, **settings).predictions


# %% [markdown]
# ## Bind a response and fit both candidate networks
#
# The companion module supplies two small Warp kernels. The fragment kernel
# binds V and P by name and returns gain × (V + 0.2 P). State columns already
# carry cohort abundances. The optical kernel weights cohort numbers by an
# extinction cross section at 1064 nm. It uses the value and logarithmic slope
# of the Particula Mie solution near 80 nm for spheres of refractive index
# 1.5. This approximation applies over this narrow size range.
#
# To add an instrument, declare the inputs in the order expected by its kernel.
# For example, the companion registers its fragment kernel with the following
# declaration. The first fitted control is gain and the second is fixed at
# the calibrated sensitivity of P. A response with hard thresholding can set
# `differentiable=False` and participate in a forward or finite-grid study.
#
# ```python
# ChamberResponse(
#     channels=(("fragment", "mol/m3"),),
#     species=("particle:V", "particle:P"),
#     kernel=fragment,
#     calibration_bounds=((0.8, 1.2), (0.2, 0.2)),
#     fields=("state",),
# )
# ```
#
# The measured covariance is passed to each replay once. During fitting the
# kernels, finite exposures, weighted residuals and parameter updates run on
# the selected Warp device. The shared index 0 controls the reaction rate,
# index 1 the fragment gain. Across experiments, assigning a new index to
# the gain would permit separate calibrations. Each candidate receives the
# same starts, bounds and budget and is scored on a second independent run.


# %%
def bind(path, readings, settings):
    """Map physical controls into the fit after binding named measured channels."""
    names, units = zip(*CHANNELS, strict=True)
    measured = Signals(np.column_stack((STARTS, TIMES)), names, units, readings)
    options = {**settings, **measured.chamber_inputs(np.diag(SD**2))}
    replay = ChamberReplay(chamber(path), gradient=True, **options)
    return ChamberFitExperiment(
        replay, (("rates", 0), ("calibration", 0)), (0, 1)
    )


def fit_pair(device, training, held_out):
    """Rank two pre-specified networks by held-out log likelihood."""

    def prepare(path):
        return CandidateFit(
            [bind(path, training, setup(device))],
            [(0.25, 1.5), (0.8, 1.2)],
            [[0.5, 1.1], [1.2, 0.9]],
            [bind(path, held_out, setup(device))],
        )

    ranking = fit_networks(
        SearchResult(PATHS, 2, None),
        prepare,
        criterion="held_out",
        tolerance=2.0,
        max_iterations=60,
    )
    return [
        {
            "path": PATHS.index(row.network),
            "rate": float(row.fit.parameters[0]),
            "gain": float(row.fit.parameters[1]),
            "training_loss": row.fit.loss,
            "held_out_loss": row.score,
            "competitive": bool(row.competitive),
            "converged": list(row.fit.converged),
            "best_start_converged": row.fit.converged[row.fit.best_start],
        }
        for row in ranking
    ]


# %% [markdown]
# ## Count correct, false and unresolved assignments
#
# For repeated simulated experiments use a bounded grid of candidate rates
# and gains. Each campaign refits its training data on the same grid for both
# candidates, then compares their predictions on fresh held-out readings.
# Each hypothesis is separately calibrated on 1,000 training/held-out pairs.
# Independent pairs generated under each truth count correct, wrong and
# unresolved calls. Assign a pathway when the signed score rejects its rival
# at the calibrated 5% threshold and the reverse test retains the pathway.
# Both thresholds concern relative prediction error. Ties stay unresolved.
# This grid comparison has finite parameter resolution. The continuous fit
# above checks what each pathway can explain between grid points. Warp
# computes the grid predictions and each campaign’s two held-out losses.
# NumPy draws measurement errors and tabulates the returned scores.


# %%
def classify(bank, truth, columns, seed, device):
    """Two directional tests for each fresh independent campaign."""
    sigma = SD[columns]
    predictions = bank[..., columns]
    truth = truth[..., columns]

    def scores(which, stream):
        rng = np.random.default_rng(stream)
        training = truth[which] + sigma * rng.normal(
            size=(1000, *truth[which].shape)
        )
        held_out = truth[which] + sigma * rng.normal(size=training.shape)
        loss = score_template_bank(
            training, held_out, predictions, scale=sigma, device=device
        )
        return loss[:, 0] - loss[:, 1]

    streams = np.random.SeedSequence(seed).spawn(4)
    ref0, ref1, valid0, valid1 = [
        scores(i % 2, s) for i, s in enumerate(streams)
    ]
    right = calibrate_test(ref0, valid0, valid1).threshold
    left = -calibrate_test(-ref1, -valid1, -valid0).threshold
    decisions = []
    for validation in (valid0, valid1):
        choose0 = (validation < left) & (validation <= right)
        choose1 = (validation > right) & (validation >= left)
        n0, n1 = int(choose0.sum()), int(choose1.sum())
        decisions.append([n0, n1, len(validation) - n0 - n1])
    return decisions


def branch_sensitivity(device, selective):
    """Move rate between products while fixing the total precursor turnover."""
    settings = setup(device, release=False, selective=selective)
    settings["rates"] = [TRUE_RATE / 2] * 2
    model = chamber(PATHS[0] + PATHS[1])
    forward = simulate_chamber(model, TIMES, **settings).predictions
    # Hold the reference one SD away in the fragment channel so a zero
    # derivative cannot be explained by fitting exactly at a loss minimum.
    reference = forward.copy()
    reference[:, -1] -= SD[-1]
    obs = ObservationSeries.create(TIMES, reference, np.diag(SD**2))
    result = simulate_chamber(
        model, TIMES, observations=obs, gradient=True, **settings
    )
    derivative = result.gradients["rates"]
    return float(TRUE_RATE * (derivative[0] - derivative[1]))


def simulate(device="cpu"):
    """Fit once continuously, then evaluate finite-grid process assignments."""
    settings = setup(device)
    truth = np.array([predict(path, **settings) for path in PATHS])
    rng = np.random.default_rng(1831)
    training, held_out = truth[0] + rng.normal(size=(2, *truth[0].shape)) * SD
    ranking = fit_pair(device, training, held_out)
    rates = (0.3, 0.6, 0.9, 1.2, 1.5)
    gains = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    banks = []
    for path in PATHS:
        traces = []
        for rate in rates:
            base = predict(path, **setup(device, rate, 1.0))
            for gain in gains:
                signal = base.copy()
                signal[:, -1] *= gain
                traces.append(signal)
        banks.append(traces)
    banks = np.array(banks)
    controls = [
        predict(path, **setup(device, release=False, selective=False))
        for path in PATHS
    ]
    control_difference = np.max(np.abs((controls[0] - controls[1]) / SD))
    if control_difference > 1e-8:
        raise AssertionError("Pathways with equal observable yields diverged")
    sensitivity = [
        branch_sensitivity(device, selective) for selective in (False, True)
    ]
    if abs(sensitivity[0]) > 1e-9 or abs(sensitivity[1]) < 1:
        raise AssertionError(
            "Branch sensitivity disagrees with response selectivity"
        )
    designs = {
        "Gas, mass, size and optics": slice(0, 4),
        "Add fragment": slice(None),
    }
    calls = {
        name: classify(banks, truth, cols, 572 + i, device)
        for i, (name, cols) in enumerate(designs.items())
    }
    return {
        "times_s": TIMES.tolist(),
        "fragment_sd": float(SD[-1]),
        "truth": truth.tolist(),
        "training": training.tolist(),
        "held_out": held_out.tolist(),
        "ranked_fits": ranking,
        "calls": calls,
        "control_difference_sd": float(control_difference),
        "branch_loss_derivative": sensitivity,
        "device": str(device),
    }


# %% [markdown]
# ## Which channel separates the pathways?
#
# Compare the post-purge fragment signal with its noise in the left panel.
# On the right, each bar counts 1,000 fresh campaigns under the indicated
# generating pathway. The unresolved fraction includes campaigns where
# neither process can be uniquely selected by the two directional tests.


# %%
def plot_results(report):
    """Show the measured fragment along with validated decision frequencies."""
    times = report["times_s"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    for values, label, color in zip(
        report["truth"],
        ("Releasing", "Persistent"),
        ("tab:blue", "tab:orange"),
        strict=True,
    ):
        axes[0].plot(
            times,
            np.asarray(values)[:, -1] * 1e9,
            "o-",
            label=label,
            color=color,
        )
    axes[0].errorbar(
        times,
        np.asarray(report["held_out"])[:, -1] * 1e9,
        yerr=report["fragment_sd"] * 1e9,
        fmt="k.",
        label="Held-out reading (1 SD)",
    )
    axes[0].axvspan(0.5, 1.4, color="0.92", zorder=-1)
    axes[0].set(
        xlabel="Exposure end (s)", ylabel="Fragment equivalent (nmol/m³)"
    )
    axes[0].legend(fontsize=8)
    rows = []
    labels = []
    for label, table in report["calls"].items():
        for i, (left, right, unresolved) in enumerate(table):
            rows.append(
                (
                    [left, right, unresolved]
                    if i == 0
                    else [right, left, unresolved]
                )
            )
            labels.append(
                ("Bulk" if label.startswith("Gas") else "+ fragment")
                + ("\nreleasing" if i == 0 else "\npersistent")
            )
    bottom = np.zeros(4)
    for values, label, color in zip(
        np.array(rows).T / 1000,
        ("Correct", "Wrong", "Unresolved"),
        ("#267998", "#b04d31", "#cccccc"),
        strict=True,
    ):
        axes[1].bar(range(4), values, bottom=bottom, label=label, color=color)
        bottom += values
    axes[1].set(
        xticks=range(4),
        xticklabels=labels,
        ylabel="Fraction of campaigns",
        ylim=(0, 1.18),
    )
    axes[1].legend(ncol=3, fontsize=8, loc="upper center")
    plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    plot_results(simulate(args.device))

# %% [markdown]
# ## Decide when the fragment channel earns its place
#
# The main risk with gas, mass, size and extinction is leaving the persistent
# pathway unresolved. Of 1,000 campaigns generated by that pathway, 645
# ended without a decision and 54 selected the releasing pathway. Only
# 301 identified the persistent pathway correctly.
#
# Adding the fragment channel reduced unresolved cases to 49. All 951
# remaining campaigns identified the persistent pathway correctly. The
# benefit was smaller for the releasing pathway, where correct decisions
# rose from 804 to 961 per 1,000 campaigns. If the experiment must resolve
# either pathway, use the weaker of the two correct-decision rates when
# comparing designs.
#
# These frequencies apply at the specified kinetics, instrument errors and held-out
# protocol. Each start's convergence flag and the selected start's status
# accompany the continuous fit. An exhausted start gives a provisional score.
#
# The equal-response control closes the attribution test. When both products
# remain suspended and generate identical signals, rerouting molecules leaves
# all five channels unchanged to numerical precision. With unequal fragment
# sensitivities, gain uncertainty and rate uncertainty compete with the
# chemical explanation. Calibrating that gain on an independent product
# standard would allow a narrower tolerance to be tested in a repeat experiment.

#
# ## Repeat the CPU and GPU comparison
#
# From the checkout or extracted download run
# `python -m studies.experimental_design.chemistry_scaling --output timing.json`.
# The accompanying `studies/experimental_design/chemistry_scaling.json` records
# the smallest wall time across three timed fits after a warm-up. The script
# varies the number of starts and training experiments in series. Setup uploads
# are counted separately from parameter and final-diagnostic transfers during
# the fit. The byte counts cover explicit arrays. Kernel-launch metadata and
# internal runtime traffic are outside that count. CUDA replays its fixed
# iteration budget even after convergence. Warp CPU can stop early.
