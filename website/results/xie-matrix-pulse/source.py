# %% [markdown]
# # Start sampling before the vapor pulse
#
# Can a vapor pulse appear to favor particles even when the two phases
# have equal capacity? In this dry chamber, tracer starts entirely in the
# gas. The walls remove vapor as particles take it up. A late sample can
# catch the particles returning tracer to a depleted gas phase.
#
# We compare the mean particle and gas concentrations over two windows.
# Each is a fraction of the initial vapor dose. The
# [matrix study](index.md) explains why the window starting at injection
# tests the equilibrium capacity even before the two phases equilibrate.
# This CPU example uses Particula with NumPy, SciPy and Matplotlib.

# %% [markdown]
# ## Count collisions with the host
#
# At 298 K, 11 µg/m³ of dry organic material forms 200 nm spheres. The
# tracer has the molar mass of levoglucosan. Set its gas diffusivity to
# 10⁻⁵ m²/s and the accommodation coefficient to one. Multiply the
# [single-particle coefficient](../../../theory/dynamics/condensation-equations.md#first-order-condensation-coefficient)
# by number per air volume to get an uptake rate in inverse seconds.

# %%
import matplotlib.pyplot as plt
import numpy as np
import particula as par
from scipy.constants import Avogadro
from scipy.linalg import expm


def uptake_rate(mass):
    radius = 100e-9
    number = mass * 1e-9 / (1300 * (4 * np.pi / 3) * radius**3)
    diffusion = 1e-5
    speed = par.particles.get_mean_thermal_speed(
        particle_mass=0.16214 / Avogadro, temperature=298.0
    )
    correction = par.particles.get_vapor_transition_correction(
        knudsen_number=3 * diffusion / (speed * radius),
        mass_accommodation=1.0,
    )
    return number * par.dynamics.get_first_order_mass_transport_k(
        particle_radius=radius,
        vapor_transition=correction,
        diffusion_coefficient=diffusion,
    )


# %% [markdown]
# ## Compare a complete collection with a late start
#
# Fix the effective saturation concentration and host mass concentration
# at the same value, 11 µg/m³. At equilibrium without losses, both phases
# would contain equal amounts. The first two rows below exchange tracer
# between particles and gas. Only gas has a wall sink, with a 600 s
# lifetime. The last two rows integrate particle and gas exposure. The
# matrix exponential advances all four quantities together.
#
# Collect for 20 minutes or skip the first minute and collect for 19.
# A complete record must conserve the initial tracer when we add back
# the wall loss, which equals the gas exposure divided by 600 s.


# %%
def simulate():
    mass = 11.0
    k = uptake_rate(mass)
    loss = 1 / 600
    rates = np.array(
        [[-k, k, 0, 0], [k, -k - loss, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]]
    )
    times = np.arange(0, 1201, 5)
    states = np.array([expm(t * rates)[:, 1] for t in times])
    np.testing.assert_allclose(
        states[:, 0] + states[:, 1] + loss * states[:, 3],
        1,
        atol=1e-12,
        rtol=0,
    )
    means = []
    for start in (0, 60):
        first = states[times == start, 2:][0]
        means.append((states[-1, 2:] - first) / (1200 - start))
    assert means[0][0] < means[0][1]
    assert means[1][0] > means[1][1]
    return {
        "minutes": (times / 60).tolist(),
        "particle": states[:, 0].tolist(),
        "gas": states[:, 1].tolist(),
        "means": np.array(means).tolist(),
    }


# %% [markdown]
# The gray strip marks the omitted minute. Look for when the gas curve
# falls below the particle curve. Then compare the bars, which average
# each curve over the same interval for both phases.


# %%
def plot_results(report):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(8, 3.4), layout="constrained"
    )
    left.axvspan(0, 1, color="#dadbdd")
    labels = ["Full record", "Start at 1 min"]
    for i, (key, color, line) in enumerate(
        [("gas", "#aa4627", "--"), ("particle", "#006b64", "-")]
    ):
        left.plot(
            report["minutes"],
            report[key],
            line,
            color=color,
            linewidth=2.2,
            label=key.capitalize(),
        )
        values = np.array(report["means"])[:, 1 - i]
        bars = right.bar(
            np.arange(2) + (i - 0.5) * 0.38,
            values,
            width=0.36,
            color=color,
            hatch="//" if i == 0 else None,
            edgecolor="white",
        )
        right.bar_label(bars, fmt="%.3f", padding=3)
    left.set(
        xlabel="Minutes since injection",
        ylabel="Fraction of dose",
        xlim=(0, 20),
        ylim=(0, 1.02),
        title="A vapor pulse",
    )
    right.set(
        xticks=[0, 1],
        xticklabels=labels,
        title="Mean fraction of dose",
        ylim=(0, 0.40),
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    left.legend(frameon=False)
    plt.show()


def run_example():
    report = simulate()
    plot_results(report)
    return report


if __name__ == "__main__":
    report = run_example()

# %% [markdown]
# ## What a late collection loses
#
# The particles hold more tracer on average only when sampling misses
# the initial vapor excess. The difference changes sign even with perfect
# instruments and a constant host. Start both samplers before dosing,
# measure a blank and check that the port sees the same gas history as
# the aerosol. To see how long the bias persists, change the wall
# lifetime and compare the integrals again. The sign checks encode the
# original 600 s case and may fail after that change.
