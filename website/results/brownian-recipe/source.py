# %% [markdown]
# # Replay Brownian coagulation at two air volumes
#
# Double the sampled air and the bin counts together. The number and mass
# densities should follow the same trajectory. After ten seconds both boxes
# lose about 70 parts per million of their initial number. The much smaller
# mass change measures numerical drift in the discrete calculation.
#
# Run this file with a Particula installation that includes
# [simulation recipes](../../../guide/getting-started/simulation-recipes.md).
# The calculation uses only base dependencies. Matplotlib adds the plot.
# Temporary files disappear after the run. To keep the files, call
# `simulate(Path("my-existing-directory"), 0.25)` in a fresh directory.

# %%
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import particula as par
from particula.recipes import resolve_simulation, run_simulation, save_aerosol

# %% [markdown]
# ## Hold the size distribution fixed
#
# Start from the [discrete population tutorial](coagulation_1_pmf_pattern.py).
# The lognormal function gives bin densities in m⁻³. Multiply each by the
# sampled air volume in m³ to store counts. The carrier supplies one gas
# lane at 298.15 K and 101325 Pa. It exchanges no mass with the particles.


# %%
def initial_state(volume):
    """Build one box at the specified air volume in cubic metres."""
    radii = np.logspace(-8, -5, 150)
    density = par.particles.get_lognormal_pmf_distribution(
        x_values=radii,
        mode=np.array([80e-9]),
        geometric_standard_deviation=np.array([1.5]),
        number_of_particles=np.array([1e10]),
    )
    return par.Aerosol(
        particles=par.particles.create_particle_data_from_radii(
            radii=radii,
            population=density * volume,
            volume=volume,
            distribution_type="discrete",
            density=1000.0,
        ),
        gas=par.gas.GasData(
            name=["carrier"],
            molar_mass=np.array([0.02897]),
            partitioning=np.array([False]),
            concentration=np.zeros((1, 1)),
        ),
        environment=par.gas.EnvironmentData([298.15], [101325.0], [[0.0]]),
    )


# %% [markdown]
# ## Define a reproducible experiment
#
# Choose the [Brownian kernel](../../../theory/dynamics/brownian-coagulation.md#matching-diffusion-to-ballistic-motion)
# and keep the step fixed at 0.1 s. Each second retain both bin counts and
# per-particle masses so we can reconstruct the densities independently.

# %%
RECIPE = """{
  "schema_version": "1",
  "kind": "simulation",
  "initial_state": "aerosol",
  "execution_mode": "cpu_native",
  "processes": [
    {
      "operation": "coagulation.brownian",
      "version": "1",
      "parameters": {"distribution_type": "discrete"},
      "algorithm_mode": "optimized",
      "sub_steps": 1
    }
  ],
  "integration": {"time_step_s": 0.1, "steps": 100, "root_seed": null},
  "observations": {
    "every_steps": 10,
    "fields": [
      "number_density", "particle_mass_density", "volume",
      "particle_population", "particle_masses"
    ]
  }
}
"""


# %% [markdown]
# Resolve the files before stepping. The 11 rows require 26,752 bytes of
# numeric history. The run returns the reopened analysis, including its
# input identities. Check the sums over bins against both recorded totals.


# %%
def simulate(directory, volume):
    """Write a recipe, aerosol and analysis into an existing directory."""
    path = directory / "simulation.json"
    path.write_text(RECIPE, encoding="utf-8")
    binding = directory / "initial.aerosol"
    save_aerosol(initial_state(volume), binding)
    source = path.read_bytes()
    plan = resolve_simulation(source, aerosol=binding)
    assert plan.output_bytes == 26752
    result = run_simulation(
        source, aerosol=binding, output=directory / "history.analysis"
    )
    assert (
        result.metadata["source_identity"]["simulation_sha256"] == plan.sha256
    )
    data = result.arrays
    np.testing.assert_array_equal(data["time"], np.arange(11))
    counts = data["particle_population"][:, 0, :]
    masses = data["particle_masses"][:, 0, :, 0]
    number = counts.sum(axis=1) / data["volume"][:, 0]
    mass = (counts * masses).sum(axis=1) / data["volume"][:, 0]
    np.testing.assert_allclose(number, data["number_density"][:, 0], rtol=1e-14)
    np.testing.assert_allclose(
        mass, data["particle_mass_density"][:, 0, 0], rtol=1e-14
    )
    return {
        "time": data["time"].tolist(),
        "number": number.tolist(),
        "mass": mass.tolist(),
    }


# %% [markdown]
# ## Compare the changes at each second
#
# The two volumes give coincident curves. Open circles show the larger
# sample. Read the panels on separate scales to see how small the mass
# drift is compared with the physical decrease in number.


# %%
def plot_results(report):
    """Compare fractional changes from the initial density in each box."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for axis, field, title in zip(
        axes,
        ("number", "mass"),
        ("Number density", "Mass density"),
        strict=True,
    ):
        for label, style, color in (
            ("0.25", "-", "#155e75"),
            ("0.50", "o", "#b45309"),
        ):
            rows = report[label]
            density = np.array(rows[field])
            axis.plot(
                rows["time"],
                1e6 * (density / density[0] - 1),
                style,
                color=color,
                fillstyle="none",
                label=f"{label} m³",
            )
        axis.set(
            title=title, xlabel="Time (s)", ylabel="Change from start (ppm)"
        )
        axis.grid(alpha=0.22)
        axis.legend()
    plt.show()


# %% [markdown]
# Run each volume in a separate directory. Compare all times before
# inspecting the final differences from the starting densities.


# %%
def run_example():
    """Verify that scaling extensive counts preserves both trajectories."""
    report = {}
    for label in ("0.25", "0.50"):
        with TemporaryDirectory() as directory:
            report[label] = simulate(Path(directory), float(label))
    for field in ("number", "mass"):
        values = report["0.25"][field]
        np.testing.assert_array_equal(values, report["0.50"][field])
        print(f"Relative {field} change = {values[-1] / values[0] - 1:.6g}")
    if find_spec("matplotlib") is not None:
        plot_results(report)
    return report


if __name__ == "__main__":
    report = run_example()

# %% [markdown]
# ## What the agreement establishes
#
# Scaling counts and volume together preserves the collision rates per unit
# air volume. This checks the stored population convention. A collision
# should conserve mass, so the relative loss of about 4.98 × 10⁻⁸ is a
# numerical error. In the [refinement checks](../../../guide/getting-started/simulation-recipes.md#how-accurate-is-this-case),
# halving the log spacing cuts it by a factor of about four. For a different
# starting mode, repeat the grid and upper-tail checks before using that error bound.
