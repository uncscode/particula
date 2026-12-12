# %% [markdown]
# # Can stronger mixing explain the loss of charged particles?
#
# A neutral model can mimic some electric drift by increasing near-wall
# mixing. Fit each [wall model](../../../../guide/processes/wall-loss.md#electric-drift-through-a-vertical-wall-pair)
# to the same early total counts, then check which particle sizes remain.
# This CPU example uses synthetic observations throughout.
#
# ## Prescribe the seed and field
#
# Each size bin contains one diameter. At each diameter, 25% of the seed
# carries one negative elementary charge, 50% is neutral and 25% carries
# one positive charge. A uniform 3 kV/m field points along the 1 m length.
# The field, charge fractions and seed concentrations are known inputs.
# None are inferred from the decay.

# %%
import matplotlib.pyplot as plt
import numpy as np
from particula.dynamics import (
    CoupledRectangularWallLossStrategy,
    RectangularWallLossStrategy,
)
from scipy.optimize import minimize_scalar

DIAMETER_NM = np.array([40, 100, 250])
SEED_CM3 = np.array([40.0, 35.0, 25.0])
CHARGE = np.array([-1.0, 0.0, 1.0])
FRACTION = np.array([0.25, 0.5, 0.25])
DIMENSIONS_M = (1.0, 0.7, 1.4)
MINUTES = np.arange(0, 61, 5)
FIT_END = 20


# %% [markdown]
# ## Follow each charge separately
#
# Opposite charges drift toward opposite faces. Averaging them first would
# erase their contribution to deposition. Evaluate all nine classes at
# 298.15 K and 101325 Pa with density 1500 kg/m³. The neutral model ignores
# charge. Each class has a constant rate $k$ in s⁻¹, so its exact survival
# is $\exp(-kt)$. Sum the surviving classes within each bin. This assumes
# perfect core mixing, fixed sizes and charges, and no other losses.


# %%
def predict(eddy, coupled):
    """Predict suspended number from fixed size and charge classes.

    Args:
        eddy: Positive near-wall mixing coefficient [s⁻¹].
        coupled: Include electric drift if true, else use neutral loss.

    Returns:
        Concentrations [cm⁻³] of shape (sample times, diameter bins).
    """
    radius = np.repeat(DIAMETER_NM * 0.5e-9, CHARGE.size)
    density = np.full_like(radius, 1500.0)
    if coupled:
        model = CoupledRectangularWallLossStrategy(
            eddy, DIMENSIONS_M, field_axis="x", wall_electric_field=3000.0
        )
        rates = model.compute_coefficient_from_arrays(
            radius, density, np.tile(CHARGE, DIAMETER_NM.size), 298.15, 101325
        )
    else:
        neutral = RectangularWallLossStrategy(eddy, DIMENSIONS_M)
        rates = neutral.loss_coefficient_for_particles(
            radius, density, 298.15, 101325
        )
    survival = np.exp(-60 * MINUTES[:, None] * rates)
    return SEED_CM3 * (
        survival.reshape(len(MINUTES), -1, CHARGE.size) @ FRACTION
    )


# %% [markdown]
# ## Fit early totals and freeze both coefficients
#
# Generate a coupled decay at $k_e=0.05$ s⁻¹. Simulate independent Poisson
# counts in 400 cm³ samples at five-minute intervals, ignoring disturbance
# from sampling. The initial seed is exact. For each model search from
# 0.0001 to 100 s⁻¹ on a log scale, minimizing the unweighted sum of squared
# total concentration errors at minutes 5 through 20.
#
# Keep all later samples for testing. Report root-mean-square error (RMSE)
# in cm⁻³ for the total and for each bin. Totals sum the same counts, so
# these diagnostics share information.


# %%
def fit_eddy(early_totals, coupled):
    """Fit the near-wall coefficient to the first four nonzero times.

    Args:
        early_totals: Total concentrations [cm⁻³] at 5, 10, 15 and 20 min.
        coupled: Select the electric drift model if true.

    Returns:
        Fitted near-wall mixing coefficient [s⁻¹].

    Raises:
        RuntimeError: If the bounded minimization fails.
    """
    train = (MINUTES > 0) & (MINUTES <= FIT_END)

    def objective(log_eddy):
        predicted = predict(np.exp(log_eddy), coupled)[train].sum(axis=1)
        return np.sum((predicted - early_totals) ** 2)

    fit = minimize_scalar(
        objective, bounds=np.log([1e-4, 100]), method="bounded"
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return float(np.exp(fit.x))


def simulate():
    """Return synthetic observations, fitted trajectories and withheld RMSE.

    Concentration arrays [cm⁻³] have one row per time and one column per
    diameter. Each model also reports its fitted coefficient [s⁻¹] and
    total and per-bin errors [cm⁻³].
    """
    rng = np.random.default_rng(1826)
    observed = predict(0.05, True)
    observed[1:] = rng.poisson(400 * observed[1:]) / 400
    train = (MINUTES > 0) & (MINUTES <= FIT_END)
    test = MINUTES > FIT_END
    results = {}
    for label, coupled in [("Neutral", False), ("Coupled", True)]:
        eddy = fit_eddy(observed[train].sum(axis=1), coupled)
        fitted = predict(eddy, coupled)
        errors = fitted[test] - observed[test]
        results[label] = dict(
            eddy_per_s=eddy,
            bins_cm3=fitted.tolist(),
            total_rmse_cm3=float(np.sqrt(np.mean(errors.sum(axis=1) ** 2))),
            bin_rmse_cm3=np.sqrt(np.mean(errors**2, axis=0)).tolist(),
        )
    return dict(
        minutes=MINUTES.tolist(),
        fit_end=FIT_END,
        diameter_nm=DIAMETER_NM.tolist(),
        observed_cm3=observed.tolist(),
        models=results,
    )


# %% [markdown]
# ## Check the size bins behind the total
#
# At minute 20 the neutral fit overpredicts the 40 nm concentration by
# 1.76 cm⁻³ and underpredicts the two larger bins by a combined 1.63 cm⁻³.
# The total is only 0.13 cm⁻³ high. Compare the total trajectories
# on the left with the errors by diameter on the right. The shaded interval
# marks the fit window. The bars show RMSE for the later samples.


# %%
def plot_results(report):
    """Compare aggregate decay and held-out errors by size.

    Args:
        report: Observations and fitted models returned by simulate().

    Returns:
        Matplotlib figure with total concentrations and per-bin RMSE.
    """
    minutes = report["minutes"]
    observed = np.array(report["observed_cm3"])
    bins = np.arange(len(report["diameter_nm"]))
    fig, (counts, errors) = plt.subplots(
        1,
        2,
        figsize=(9, 3.9),
        dpi=170,
        layout="constrained",
        gridspec_kw={"width_ratios": [1.45, 1]},
    )
    counts.axvspan(0, report["fit_end"], color="#e6edf4")
    counts.text(10, 70, "Fit window", ha="center", color="#40536a")
    counts.scatter(
        minutes,
        observed.sum(axis=1),
        color="#192f46",
        s=22,
        zorder=4,
        label="Synthetic data",
    )
    for label, color, style, offset in [
        ("Neutral", "#b85419", "--", -0.19),
        ("Coupled", "#006f79", "-", 0.19),
    ]:
        model = report["models"][label]
        total = np.array(model["bins_cm3"]).sum(axis=1)
        counts.plot(minutes, total, style, lw=2, color=color, label=label)
        bars = errors.bar(
            bins + offset,
            model["bin_rmse_cm3"],
            width=0.36,
            color=color,
            hatch="//" if offset < 0 else None,
            edgecolor="white",
        )
        errors.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
    counts.set(
        xlim=(0, 61),
        ylim=(65, 102),
        xlabel="Time (min)",
        ylabel="Total number (cm⁻³)",
        title="Chamber decay",
    )
    counts.legend(frameon=False, fontsize=9, loc="upper right")
    errors.set(
        xticks=bins,
        xticklabels=report["diameter_nm"],
        xlabel="Particle diameter (nm)",
        ylabel="RMSE (cm⁻³)",
        title="Withheld samples, 25–60 min",
    )
    errors.margins(y=0.16)
    for ax in (counts, errors):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
    return fig


def run_example():
    """Print scores, show the comparison and return the simulation data."""
    report = simulate()
    for name, model in report["models"].items():
        print(
            f"{name}  k_e = {model['eddy_per_s']:.4f} s⁻¹  "
            f"withheld total RMSE = {model['total_rmse_cm3']:.2f} cm⁻³"
        )
    plot_results(report)
    plt.show()
    return report


if __name__ == "__main__":
    report = run_example()

# %% [markdown]
# ## What could a chamber experiment resolve?
#
# The neutral fit needs about 13 times the prescribed mixing coefficient.
# Its largest bin error occurs at 100 nm. The coupled fit reduces the
# withheld total RMSE from 2.75 to 0.40 cm⁻³ and improves all three bins.
# Its fitted 0.044 s⁻¹ differs from the generating 0.05 s⁻¹ because the
# early counts include sampling noise.
#
# The coupled law generated these data. This exercise checks parameter
# recovery for one noise realization. It cannot establish that a real
# chamber has this field, and reversing the field leaves both scores
# unchanged. A useful next experiment would measure charge fractions by
# size, switch the field off and test whether a common mixing coefficient
# predicts both runs. If particles can merge or grow, also check
# [transfer between bins](chamber_forward_simulation.py).
#
# For a sphere or upright cylinder, use the corresponding
# [factory settings](wall_loss_builders_factory.py) for both fits. Use the
# coupled strategy with zero field for the control so that both runs use
# the same surface integration. Refit the mixing coefficient for each model.
