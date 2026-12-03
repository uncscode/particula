# %% [markdown]
# # Compare Brownian collection distances and replay same-bin sampling
#
# Compare the collection distance used in Particula with an extra square root
# of two on each individual distance. Then replace the kernel with a constant
# to test whether the CPU sampler draws the one distinct pair in a two-slot bin.
# The [validation report](index.md) interprets the two checks and records
# the historical replay. All lengths supplied to the functions are in metres.
#
# ## Integrate the single-particle overshoot
#
# Gauss–Legendre quadrature averages the geometric overshoot over the outward
# hemisphere. Flux matching then gives the collision coefficient using the
# assembled relative speed, diffusivity and matching distance.

# %%
"""Compare Brownian collection distances and replay same-bin sampling."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose
from particula import gas, particles
from particula.dynamics.coagulation import brownian_kernel
from particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method import (
    get_particle_resolved_coagulation_step,
)
from particula.util.constants import BOLTZMANN_CONSTANT

ROOT_TWO = np.sqrt(2)
NODES, WEIGHTS = np.polynomial.legendre.leggauss(48)


def collection_distance(radius, jump):
    """Mean radial overshoot for uniformly distributed outward directions."""
    diameter = 2 * radius
    ratio = np.asarray(jump / diameter)[..., None]
    term = ratio**2 + ratio * (1 + NODES)
    return diameter * ((term / (np.sqrt(1 + term) + 1)) @ (WEIGHTS / 2))


def kernel(contact, diffusivity, speed, shell):
    """Match the outer diffusive and inner ballistic fluxes at unit sticking."""
    return 1 / (
        1 / (4 * np.pi * diffusivity * (contact + shell))
        + 1 / (np.pi * contact**2 * speed)
    )


# %% [markdown]
# ## Reconstruct the published equal-particle rates
#
# The printed radii, continuum coefficients and corrected coefficients are
# from [Fuchs's Table 27](https://djvu.online/jpg2/q/K/2/qK2qDndiAAjHI/136.webp).
# The jumps are from [Table 13](https://djvu.online/jpg2/q/K/2/qK2qDndiAAjHI/87.webp).
# The table reports the monodisperse number-loss coefficient. Its unit here
# is 10⁻¹⁶ m³/s, and its value is half the pair kernel.


# %%
def historical():
    radius_nm = np.array(
        [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    )
    continuum = np.array(
        [
            323,
            162,
            65.8,
            34.0,
            18.0,
            8.57,
            5.56,
            4.18,
            3.44,
            3.19,
            3.06,
            2.99,
            2.98,
        ]
    )
    reported = np.array(
        [4.5, 6.0, 9.0, 12.0, 11.0, 7.2, 5.2, 4.0, 3.37, 3.14, 3.04, 2.97, 2.97]
    )
    radius = radius_nm * 1e-9
    diffusivity = continuum * 1e-16 / (8 * np.pi * radius)
    temperature = 296.15
    mass = 1000 * 4 * np.pi * radius**3 / 3
    speed = np.sqrt(8 * BOLTZMANN_CONSTANT * temperature / (np.pi * mass))
    jump = 8 * diffusivity / (np.pi * speed)
    distance = collection_distance(radius, jump)
    # Independent cross-check with D inferred from K0 and a modern thermal speed.
    inferred_current = 0.5e16 * kernel(
        2 * radius, 2 * diffusivity, ROOT_TWO * speed, ROOT_TWO * distance
    )
    inferred_extra = 0.5e16 * kernel(
        2 * radius, 2 * diffusivity, ROOT_TWO * speed, 2 * distance
    )

    # Fuchs says to use the jump lengths in Table 13. K0 is already the
    # monodisperse coefficient, half the pair kernel.
    table_jump = (
        np.array(
            [
                6.59,
                4.68,
                3.0,
                2.20,
                1.64,
                1.24,
                1.13,
                1.21,
                1.53,
                2.06,
                2.80,
                4.32,
                6.08,
            ]
        )
        * 1e-8
    )
    table_distance = collection_distance(radius, table_jump)
    ballistic_resistance = np.pi * table_jump / (2 * ROOT_TWO * radius)
    current = continuum / (
        1 / (1 + ROOT_TWO * table_distance / (2 * radius))
        + ballistic_resistance
    )
    extra = continuum / (
        1 / (1 + 2 * table_distance / (2 * radius)) + ballistic_resistance
    )
    for label, values in (
        ("Particula", current),
        ("extra root two", extra),
        ("Particula using inferred diffusivity", inferred_current),
        ("extra root two using inferred diffusivity", inferred_extra),
    ):
        mape = np.mean(np.abs(values / reported - 1)) * 100
        print(
            f"Fuchs Table 27 mean absolute percent error, {label}: {mape:.4f}%"
        )
    return {
        "radius_nm": radius_nm.tolist(),
        "reported": reported.tolist(),
        "particula": current.tolist(),
        "extra_root_two": extra.tolist(),
        "continuum": continuum.tolist(),
        "jump_m": table_jump.tolist(),
        "particula_inferred_diffusivity": inferred_current.tolist(),
        "extra_root_two_inferred_diffusivity": inferred_extra.tolist(),
    }


# %% [markdown]
# ## Isolate the transition-regime response
#
# Keep transport, temperature, density and sticking fixed between models at
# each pressure. Check Particula against the independent quadrature and record
# how much the extra distance changes the kernel. The companion calculation
# uses diffusive Knudsen number to compare with a published hard-sphere fit.


# %%
def modern():
    radius_nm = np.unique(np.r_[np.geomspace(1, 1000, 300), 2, 10, 20, 50, 100])
    radius = radius_nm * 1e-9
    mass = 1600 * 4 * np.pi * radius**3 / 3
    temperature = 220.0
    pressures_hpa = [20, 50, 100]
    curves = []
    for pressure_hpa in pressures_hpa:
        pressure = 100 * pressure_hpa
        mu = gas.get_dynamic_viscosity(temperature)
        mfp = gas.get_molecule_mean_free_path(
            temperature=temperature, pressure=pressure, dynamic_viscosity=mu
        )
        slip = particles.get_cunningham_slip_correction(mfp / radius)
        diffusivity = (
            BOLTZMANN_CONSTANT * temperature * slip / (6 * np.pi * mu * radius)
        )
        speed = np.sqrt(8 * BOLTZMANN_CONSTANT * temperature / (np.pi * mass))
        jump = 8 * diffusivity / (np.pi * speed)
        distance = collection_distance(radius, jump)
        contact = radius[:, None] + radius
        pair_diffusivity = diffusivity[:, None] + diffusivity
        relative_speed = np.hypot(speed[:, None], speed)
        shell = np.hypot(distance[:, None], distance)

        analytical = kernel(contact, pair_diffusivity, relative_speed, shell)
        current = brownian_kernel.get_brownian_kernel_via_system_state(
            radius, mass, temperature, pressure
        )
        assert_allclose(current, analytical, rtol=2e-11, atol=0)
        extra = kernel(
            contact, pair_diffusivity, relative_speed, ROOT_TWO * shell
        )
        trial = brownian_kernel.get_brownian_kernel(
            radius, diffusivity, ROOT_TWO * distance, speed
        )
        assert_allclose(trial, extra, rtol=2e-11, atol=0)
        change = 100 * (extra / current - 1)
        assert np.all(change > 0)
        equal_change = change.diagonal()
        max_equal = np.argmax(equal_change)
        max_pair = np.unravel_index(np.argmax(change), change.shape)
        samples = [
            equal_change[np.searchsorted(radius_nm, size)]
            for size in (10, 20, 50, 100)
        ]
        print(
            f"{pressure_hpa:3} hPa, max equal {equal_change[max_equal]:.4f}% at "
            f"{radius_nm[max_equal]:.3f} nm, max all {change[max_pair]:.4f}% at "
            f"{radius_nm[max_pair[0]]:.3f}/{radius_nm[max_pair[1]]:.3f} nm, "
            f"10/20/50/100 nm changes {np.round(samples, 4)}%"
        )
        curves.append(
            {
                "pressure_hpa": pressure_hpa,
                "equal_radius_increase_pct": equal_change.tolist(),
                "maximum_pair_increase_pct": float(change[max_pair]),
                "maximum_pair_radii_nm": radius_nm[list(max_pair)].tolist(),
            }
        )
    return {"radius_nm": radius_nm.tolist(), "curves": curves}


def first_passage():
    # Gopalakrishnan and Hogan (2011), table 1, neutral hard spheres.
    x = np.geomspace(0.05, 2, 1000)
    fitted = (
        4 * np.pi * x**2 + 25.836 * x**3 + np.sqrt(8 * np.pi) * 11.211 * x**4
    ) / (1 + 3.502 * x + 7.211 * x**2 + 11.211 * x**3)
    distance = collection_distance(0.5, 2 * x / np.sqrt(np.pi))
    residuals = {}
    for label, shell in (
        ("Particula", ROOT_TWO * distance),
        ("extra root two", 2 * distance),
        (
            "Fuchs as recast in 2011 Table 1",
            2 * collection_distance(0.5, x / 2),
        ),
    ):
        result = 4 * np.pi * x**2 / (1 / (1 + shell) + np.sqrt(2 * np.pi) * x)
        residual = 100 * (result / fitted - 1)
        rms = float(np.sqrt(np.mean(residual**2)))
        print(f"First-passage fit, {label}: RMS relative difference {rms:.4f}%")
        residuals[label] = rms
    return residuals


# %% [markdown]
# ## Replay the distinct-pair check
#
# Give two active slots in the same bin a constant kernel. The controlled
# step has a 0.2 probability of accepting their one physical pair. Count
# distinct proposals and self-pairs separately. The optional historical mode
# also feeds the first detected self-pair into that revision's merge routine
# and measures mass weighted by represented count.


# %%
def replay_sampler(historical_revision=False):
    """Check the current sampler or reproduce aliasing on the historical pin."""
    trials = 4000
    radius = np.array([1.5e-9, 1.6e-9])
    grid = np.array([1e-9, 3e-9])
    constant = np.full((2, 2), 2e-15)
    volume = 1e-15
    time_step = 0.1
    expected = constant[0, 1] * time_step / volume
    rng = np.random.default_rng(873)
    self_count = distinct_count = 0
    first_self_pair = None
    for _ in range(trials):
        pairs = get_particle_resolved_coagulation_step(
            radius, constant, grid, volume, time_step, rng
        )
        self_mask = pairs[:, 0] == pairs[:, 1]
        self_count += np.count_nonzero(self_mask)
        distinct_count += np.count_nonzero(~self_mask)
        if first_self_pair is None and np.any(self_mask):
            first_self_pair = pairs[self_mask]

    report = {
        "trials": trials,
        "distinct_pairs": int(distinct_count),
        "self_pairs": int(self_count),
    }
    print(
        f"{trials} trials, {distinct_count} distinct pairs, {self_count} self-pairs"
    )

    if historical_revision:
        if first_self_pair is None:
            raise AssertionError(
                "Use the historical Particula revision for this replay."
            )
        from particula.particles.distribution_strategies.particle_resolved_speciated_mass import (
            ParticleResolvedSpeciatedMass,
        )

        density = np.array([1600.0])
        masses = density * (4 / 3) * np.pi * radius**3
        population = np.ones(2)
        before = np.dot(masses, population)
        masses, population, _ = ParticleResolvedSpeciatedMass().collide_pairs(
            masses, population, density, first_self_pair
        )
        after = np.dot(masses, population)
        assert after < before
        print(f"Represented mass {before:.8e} to {after:.8e} kg")
    else:
        sigma = np.sqrt(expected * (1 - expected) / trials)
        assert self_count == 0
        assert abs(distinct_count / trials - expected) < 5 * sigma
    return report


# %% [markdown]
# ## Read the comparison panels
#
# The left panel shows relative differences from the rounded historical
# coefficients. The right panel shows the sensitivity for equal radii
# across pressures. A falling pressure moves the peak to a larger radius,
# where the jump distance is again comparable to the contact distance.


# %%
def simulate():
    return {
        "historical": historical(),
        "sensitivity": modern(),
        "first_passage_rms_pct": first_passage(),
        "sampler": replay_sampler(),
    }


def plot_results(report):
    historical_data = report["historical"]
    historical_radii = historical_data["radius_nm"]
    reported = np.asarray(historical_data["reported"])
    current = np.asarray(historical_data["particula"])
    extra = np.asarray(historical_data["extra_root_two"])
    modern_data = report["sensitivity"]
    radii = modern_data["radius_nm"]
    plt.rcParams.update(
        {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.2, 4.6), layout="constrained"
    )
    left.set_title(
        "Reconstruction of Fuchs’s Table 27", loc="left", fontweight="bold"
    )
    left.semilogx(
        historical_radii,
        100 * (current / reported - 1),
        "o-",
        label="Particula",
        color="#1b657f",
    )
    left.semilogx(
        historical_radii,
        100 * (extra / reported - 1),
        "s--",
        label="Extra √2 on each distance",
        color="#b45d27",
    )
    left.axhline(0, color="0.55", linewidth=0.8)
    left.set(xlabel="Particle radius (nm)", ylabel="Difference from table (%)")
    left.legend(frameon=False, loc="upper right")
    right.set_title(
        "Effect of the extra √2 at 220 K", loc="left", fontweight="bold"
    )
    for curve, color, style in zip(
        modern_data["curves"],
        ["#1b657f", "#6b4797", "#b45d27"],
        ["-", "--", "-."],
        strict=True,
    ):
        right.semilogx(
            radii,
            curve["equal_radius_increase_pct"],
            label=f"{curve['pressure_hpa']} hPa",
            color=color,
            linestyle=style,
            linewidth=2,
        )
    right.set(
        xlabel="Radius of both particles (nm)",
        ylabel="Increase in pair kernel (%)",
        ylim=(0, None),
    )
    right.legend(frameon=False, title="Pressure")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-sampler", action="store_true")
    parser.add_argument(
        "--figure", type=Path, help="Save the comparison to this path"
    )
    args = parser.parse_args()
    if args.historical_sampler:
        replay_sampler(historical_revision=True)
        return
    fig = plot_results(simulate())
    if args.figure:
        fig.savefig(args.figure, dpi=300)
    else:
        plt.show()


if __name__ == "__main__":
    main()


# %% [markdown]
# The extra factor raises the pair kernel while leaving the limiting regimes
# intact. The replay checks a different part of the calculation. A constant
# kernel still gives a biased genuine-pair rate if the sampler selects its own
# slot. The [validation report](index.md) records the sampled maxima and the
# historical inventory loss, along with the limits of these CPU fixtures.
