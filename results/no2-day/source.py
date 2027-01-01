# %% [markdown]
# # Follow 20 ppb of NO₂ through a synthetic mountain day
#
# If ozone rises from dawn to noon, has the box gained odd oxygen?
# Start at midnight with 20 ppb NO₂, 40 ppb O₃ and no NO. Follow the
# same air for 24 hours, then change the dry air, starting ozone or
# light separately. Watch what happens after sunset as well as at noon.
#
# Run the downloaded script on CPU with Particula, NumPy, SciPy and
# Matplotlib. All inputs are prescribed. The mountain labels identify
# pressure and temperature pairs, with no weather or measured sunlight.
#
# ## Give the box a clock
#
# Use local hours at fixed UTC−06 from 1 July 2025. Sample a unitless
# half-sine every five minutes from 06:00 to 18:00 with exact dark
# endpoints. Multiplying by a chosen peak gives the NO₂ branch frequency
# J in s⁻¹. Particula interpolates linearly between those knots.
#
# This driver has no energy units. A physical
# [photolysis integral](../../../theory/chemistry/actinic-flux.md#theory-2.2.3-eq1)
# needs spectral actinic photon flux from all directions, absorption
# cross sections and branch yields. Broadband horizontal irradiance
# alone cannot determine J. Here the branch is already included once.

# %%
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import style
from particula import Aerosol, plotting
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from scipy.constants import Avogadro, R

SECONDS = np.arange(0, 86401, 300)
HOURS = SECONDS / 3600
SUN = np.zeros_like(HOURS)
lit = (HOURS > 6) & (HOURS < 18)
SUN[lit] = np.sin(np.pi * (HOURS[lit] - 6) / 12)


def history(peak):
    """Prescribe a branch frequency, including both nights."""
    return {
        "format": "particula.photolysis/1",
        "channel": "light",
        "branching_included": True,
        "units": "1/s",
        "times_s": SECONDS.tolist(),
        "series": {
            "source": "model",
            "provenance": f"Synthetic half-sine, peak {peak} per second",
            "interpolation": "linear",
            "max_gap_s": 300,
            "values": (SUN * peak).tolist(),
            "qc": [0] * len(SECONDS),
        },
    }


# %% [markdown]
# ## Close the cycle
#
# Start from the [ozone cycle](../../../theory/chemistry/ozone-chemistry.md#theory-2.3.2).
# Assume every O atom from NO₂ immediately forms ozone in abundant
# oxygen. The light reaction consumes O₂ for atom balance but its rate
# is J times the NO₂ concentration. Titration runs in the opposite
# direction even in darkness, at a rate proportional to both NO and O₃.
#
# Use the [SUN rate choices](https://github.com/uncscode/particula/blob/main/studies/sunlight/high_altitude/README.md)
# for the dry box. Multiply the JPL Evaluation 20 C19 coefficient in
# cm³ molecule⁻¹ s⁻¹ by Avogadro's constant and 10⁻⁶ to get m³ mol⁻¹ s⁻¹.
# The temperature is fixed in kelvin within each run.


# %%
def mechanism(temperature):
    """Build the two channels in molar units."""
    k = 3e-12 * np.exp(-1500 / temperature) * Avogadro * 1e-6
    return ReactionMechanism.from_dict(
        {
            "version": 1,
            "basis": "mol/m^3-air",
            "species": {
                "gas:NO": {"elements": {"N": 1, "O": 1}},
                "gas:NO2": {"elements": {"N": 1, "O": 2}},
                "gas:O3": {"elements": {"O": 3}},
                "gas:O2": {"elements": {"O": 2}},
            },
            "reactions": [
                {
                    "id": "light",
                    "reactants": {"gas:NO2": 1, "gas:O2": 1},
                    "products": {"gas:NO": 1, "gas:O3": 1},
                    "orders": {"gas:O2": 0},
                    "rate": {"type": "photolysis", "units": "1/s"},
                },
                {
                    "id": "titration",
                    "reactants": {"gas:NO": 1, "gas:O3": 1},
                    "products": {"gas:NO2": 1, "gas:O2": 1},
                    "rate": {
                        "type": "constant",
                        "k": float(k),
                        "units": "m^3/mol/s",
                    },
                },
            ],
        }
    )


# %% [markdown]
# ## Track both inventories
#
# One ppb means one part in 10⁹ of the initial air moles. Convert
# pressure in Pa to mol/m³ with the ideal gas law, then multiply each
# gas by its molar mass in kg/mol. O₂ occupies 20.95% of the initial
# air. The particle is an inert placeholder in a closed 0.25 m³ box.
#
# At every output check NO + NO₂ and NO₂ + O₃ against their starting
# values. At midnight check the difference between the gross forward
# and reverse counts against the NO left. Each forward event adds one
# NO and each reverse event removes one. Repeated cycles can make
# both counts much larger than the starting inventory.


# %%
def day(temperature=275.154, pressure=79397.0, ozone=40.0, peak=0.01):
    """Return sampled ppb and cumulative channel extents in ppb."""
    mass = np.array([0.030006, 0.046005, 0.047997, 0.031998])
    ppb = pressure / (R * temperature) * 1e-9
    initial = np.array([0, 20, ozone, 0.2095e9]) * ppb
    state = Aerosol(
        particles=ParticleData(
            masses=np.full((1, 1, 1), 1e-18),
            population=np.ones((1, 1)),
            charge=np.zeros((1, 1)),
            density=np.array([1000.0]),
            volume=np.array([0.25]),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            ["NO", "NO2", "O3", "O2"],
            mass,
            (initial * mass)[None],
            np.zeros(4, bool),
        ),
        environment=EnvironmentData(
            temperature=np.array([temperature]),
            pressure=np.array([pressure]),
            saturation_ratio=np.zeros((1, 4)),
        ),
    )
    process = GasChemistry(
        mechanism(temperature).bind(state.gas),
        ChemistrySolver(method="rk23", rtol=1e-8, atol=1e-19),
        photolysis=history(peak),
    )
    process.initialize_budget(state)
    run = CPUSimulation(state, process, time_step=300)
    samples = []
    for second in SECONDS.tolist():
        if second:
            run.step(second)
        samples.append(run.snapshot().gas.concentration[0] / mass / ppb)
    no, no2, o3, o2 = np.array(samples).T
    np.testing.assert_allclose(no + no2, 20, rtol=0, atol=1e-8)
    np.testing.assert_allclose(no2 + o3, 20 + ozone, rtol=0, atol=1e-8)
    np.testing.assert_allclose(o2 + no, 0.2095e9, rtol=0, atol=1e-4)
    channels = process.report(run.snapshot())["channels"]
    forward, reverse = (
        channels[key]["extent_mol_m3"] / ppb for key in ("light", "titration")
    )
    np.testing.assert_allclose(forward - reverse, no[-1], rtol=0, atol=1e-7)
    return dict(
        temperature_K=temperature,
        pressure_Pa=pressure,
        initial_o3_ppb=ozone,
        peak_s=peak,
        j_s=(SUN * peak).tolist(),
        no=no.tolist(),
        no2=no2.tolist(),
        o3=o3.tolist(),
        light_ppb=float(forward),
        titration_ppb=float(reverse),
    )


# %% [markdown]
# ## Change one input group at a time
#
# Keep the same clock in every box. The three height labels change
# air density and the temperature-dependent titration coefficient
# together. Keep J identical across those runs. For the remaining
# comparisons restore the reference air and remove the initial ozone
# or reduce peak J tenfold.


# %%
def simulate():
    """Save all inputs and output series needed for both figures."""
    return dict(
        hours=HOURS.tolist(),
        sunlight=SUN.tolist(),
        reference=day(),
        low=day(281.7, 89879.999),
        middle=day(275.2, 79500.0),
        high=day(268.7, 70120.001),
        clean=day(ozone=0.0),
        dim=day(peak=0.001),
    )


# %% [markdown]
# ## Read the day from left to right
#
# Compare the two light curves first. Their common shape comes from
# the prescription. Below them, follow the exchange of NO₂ for NO
# and compare the rise in O₃ with the NO curve. The second figure
# plots the NO response to each intervention. Zoom in on the last
# six hours to see how a box can retain NO in complete darkness.


# %%
@style.context("particula.default")
def plot_results(data):
    """Draw the reference day and the controlled comparisons."""
    h = np.array(data["hours"])
    ref = data["reference"]
    fig, axes = plotting.subplots(2, 2, sharex=True)
    sun, frequency, nitrogen, oxygen = axes.flat
    sun.plot(h, data["sunlight"])
    sun.set(title="Synthetic sunlight", ylabel="Relative light (unitless)")
    frequency.plot(h, ref["j_s"], label="Reference")
    frequency.plot(h, data["dim"]["j_s"], label="Dim")
    frequency.set(
        title="NO₂ photolysis", ylabel="J (s⁻¹)", ylim=(-0.0005, 0.014)
    )
    frequency.legend(loc="upper center", ncol=2, fontsize=10)
    nitrogen.plot(h, ref["no"], label="NO")
    nitrogen.plot(h, ref["no2"], label="NO₂")
    nitrogen.set(
        title="Nitrogen partition", ylabel="Amount (ppb)", ylim=(-1, 26)
    )
    nitrogen.legend(loc="upper center", ncol=2)
    oxygen.plot(h, ref["o3"])
    oxygen.set(title="Ozone", ylabel="O₃ (ppb)")
    for ax in axes.flat:
        ax.set(xticks=[0, 6, 12, 18, 24], xlim=(0, 24))
    for ax in axes[1]:
        ax.set_xlabel("Local hour")
    plotting.fit(fig)

    fig, axes = plotting.subplots(2, 2)
    air, ozone, light, night = axes.flat
    for key, label in zip(
        ("low", "middle", "high"), ("1 km", "2 km", "3 km"), strict=True
    ):
        air.plot(h, np.subtract(data[key]["no"], ref["no"]), label=label)
    air.set(
        title="Dry air pairs", ylabel="NO − reference (ppb)", ylim=(-1.35, 1.85)
    )
    for ax in (ozone, night):
        ax.plot(h, ref["no"], label="40 ppb")
        ax.plot(h, data["clean"]["no"], label="0 ppb")
    ozone.set_title("Initial ozone")
    light.plot(h, ref["no"], label="Reference")
    light.plot(h, data["dim"]["no"], label="Dim")
    light.set_title("Light intensity")
    night.set(
        title="After sunset",
        xticks=[18, 20, 22, 24],
        xlim=(18, 24),
        ylim=(-0.15, 4.8),
    )
    for ax in (air, ozone, light):
        ax.set(xticks=[0, 6, 12, 18, 24], xlim=(0, 24))
    for ax in (ozone, light, night):
        ax.set_ylabel("NO (ppb)")
    for ax in (ozone, light):
        ax.set_ylim(-1, 18)
    for ax in axes.flat:
        ax.set_xlabel("Local hour")
        ax.legend(
            loc="upper center",
            ncol=len(ax.lines),
            fontsize=9,
            columnspacing=0.8,
        )
    plotting.fit(fig)


if __name__ == "__main__":
    plot_results(simulate())
    plt.show()

# %% [markdown]
# ## What survives sunset?
#
# At noon the reference has 8.66 ppb NO, 11.34 ppb NO₂ and 48.66 ppb
# ozone. The ozone gain matches the NO₂ loss. The box keeps 60 ppb of
# odd oxygen throughout. By midnight titration has reversed almost all
# of the change despite about 3456 ppb of gross photolysis.
#
# | Change from reference | Noon NO (ppb) | Why it shifts |
# | --- | ---: | --- |
# | 1 km · 89,880 Pa and 281.7 K | 7.67 | Denser, warmer air speeds titration. |
# | 2 km · 79,500 Pa and 275.2 K | 8.65 | Close to the reference at 79,397 Pa and 275.154 K. |
# | 3 km · 70,120 Pa and 268.7 K | 9.71 | Fewer molecules per ppb and a smaller rate coefficient slow titration. |
# | Start without O₃ | 14.41 | Only newly made ozone can remove NO. |
# | Peak J of 0.001 instead of 0.01 s⁻¹ | 1.64 | Less NO₂ photolyzes while titration continues. |
#
# Without initial ozone, NO and O₃ remain equal. In darkness their
# product shrinks as the square of NO. Removal slows as NO falls from
# 3.83 ppb at sunset to 0.165 ppb at midnight. With 40 ppb of background ozone,
# even the last traces of NO have plenty of O₃ to react with.
#
# ## When would this explanation fail?
#
# The [independent SUN calculation](https://github.com/uncscode/particula/blob/main/studies/sunlight/high_altitude/results/matrix.csv)
# uses a continuous half-sine and a different solver. Its central prompt
# runs agree to within 0.001 ppb at noon for NO in these six cases.
# That agreement checks the calculation. It cannot establish how often
# oxygen atoms actually form ozone.
#
# In the [competing reaction study](https://github.com/uncscode/particula/blob/main/studies/sunlight/high_altitude/comparison.md),
# resolving oxygen atoms and allowing competing losses with terminal
# NO₃ storage reduced final ozone by 0.301 ppb relative to prompt in
# the strong reference case. Small diversions accumulate over many
# cycles. That difference depends on rate choices and the fate of NO₃.
# It gives no confidence interval for a real site.
#
# To explore another box, change the initial ozone in `day` and predict
# the dark tail before running it. To investigate an actual mountain
# day, first constrain the [light history](../../../guide/processes/gas-chemistry.md#calculate-a-synthetic-branch-frequency)
# and consider transport, emissions, deposition and radical chemistry.
# None of those processes appear in this closed cycle.
