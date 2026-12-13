# %% [markdown]
# # Track statistical particles between two boxes
#
# Can the particle concentration rise while clean air flushes a chamber?
# In this simulation the receiving box gains 14% in the first 20 seconds.
# Inflow from a second box initially outpaces dilution. As the donor empties,
# the receiver loses particles faster than they arrive.
#
# We'll compress two synthetic particle populations, follow particle number
# and dry composition, then check an exact restart halfway through the run.
# An inert gas tracer shows what dilution alone would do. This example
# uses Particula and NumPy on the CPU. Install `particula[plot]` for the plot.
#
# ## Keep physical identities with the fit
#
# Each box starts with 32 resolved slots. Within a slot, 1,000 neutral, dry
# particles share a mass and composition. Both boxes span the same
# mass range, but organic material accounts for 12.5% of dry mass in the
# receiver and 87.5% in the donor. These fractions are exactly representable
# in the fit’s single-precision composition storage, which lets us check
# transfer to tight tolerances. The receiver holds twice as much air,
# so it starts at half the donor's number concentration.
#
# The [fit](../../../guide/data-model/construction.md#statistical-particle-storage)
# groups 32 equal-weight slots into at most four core rows per box.
# Each row represents a distribution of masses. Eight extra rows are
# available during exchange. We keep counts and kilograms of each species as
# an independent reference. A row can hold many particles and can change
# during exchange. Use box IDs and material IDs to identify the two axes
# of a mass inventory. Here box 72 is the donor, stored second, and material
# 31 is organic, also stored second.

# %%
"""Track dilution and particle transfer with a statistical CPU simulation."""

from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import particula as par
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.recording import Recorder
from particula.execution.statistical_coupling import StatisticalCoupling
from particula.particles.statistical_exchange import StatisticalExchange

RECEIVER, DONOR = 15, 72
SULFATE, ORGANIC = 24, 31


def build_case():
    """Return the fitted aerosol and resolved counts and dry masses (kg)."""
    dry = np.linspace(0.9e-18, 1.1e-18, 32)
    fractions = np.array([[0.875, 0.125], [0.125, 0.875]])
    masses = dry[None, :, None] * fractions[:, None, :]
    counts = np.full((2, 32), 1000.0)
    resolved = par.particles.create_resolved_particle_data(
        masses=masses,
        density=[1770.0, 1400.0],  # kg/m³ of material
        population=counts,
        volume=[3.2e-5, 1.6e-5],  # m³ of air
    )
    fit = par.particles.StatisticalParticleData.from_resolved(
        resolved,
        species=("sulfate", "organic"),
        registry=(SULFATE, ORGANIC),
        capacity=4,
        buffer_capacity=8,
    )
    particles = replace(fit, box_ids=(RECEIVER, DONOR))
    gas = par.gas.GasData(
        name=["tracer"],
        molar_mass=np.array([0.044]),  # kg/mol
        concentration=np.array([[1e-9], [3e-9]]),  # kg/m³
        partitioning=np.array([False]),
    )
    environment = par.gas.EnvironmentData(
        temperature=[298.15, 298.15],
        pressure=[101325.0, 101325.0],
        saturation_ratio=[[0.0], [0.0]],
    )
    aerosol = par.Aerosol(particles=particles, gas=gas, environment=environment)
    reference = np.column_stack(
        (counts.sum(axis=1), (counts[:, :, None] * masses).sum(axis=1))
    )
    return aerosol, reference


# %% [markdown]
# ## Check the budgets before and after transfer
#
# Each 10 s cycle begins with
# [dilution](../../../guide/processes/dilution.md#dilution-of-a-statistical-parcel)
# at a 60 s half-life. We use expected survival, so counts can be fractional.
# A [particle transfer](../../../guide/gpu/support.md#closed-statistical-exchange)
# rate of 0.025 s⁻¹ then moves a quarter of the donor's
# survivors into the receiver. Gas and air volume stay local during transfer.
# This prescribed transfer isolates particle transport from air mixing.
#
# After $k$ cycles, dilution leaves a fraction $2^{-k/6}$ of each initial
# inventory across both boxes. The donor retains $0.75^k$ of its own surviving
# inventory. The rest goes to the receiver. Apply this calculation separately
# to particle count, sulfate and organic mass, starting at $k=0$ to check
# compression itself. Multiply each recorded concentration by its own air
# volume before comparing inventories.


# %%
def check_budgets(data, reference, aerosol):
    """Test every observed inventory against the resolved inputs."""
    np.testing.assert_array_equal(data["time"], np.arange(0, 61, 10))
    for cycle, time in enumerate(data["time"]):
        survival = 2 ** (-time / 60)
        retained = 0.75**cycle
        receiver, donor = reference
        expected = survival * np.stack(
            [receiver + (1 - retained) * donor, retained * donor]
        )
        volume = data["volume"][cycle]
        np.testing.assert_array_equal(volume, aerosol.particles.volume)
        observed = np.column_stack(
            (
                data["number_density"][cycle],
                data["particle_mass_density"][cycle],
            )
        )
        np.testing.assert_allclose(
            observed * volume[:, None], expected, rtol=1e-12, atol=0
        )
        np.testing.assert_allclose(
            data["gas_concentration"][cycle],
            survival * aerosol.gas.concentration,
            rtol=1e-12,
            atol=0,
        )


# %% [markdown]
# ## Resume the coupled run at 30 seconds
#
# The [CPU simulation](../../../guide/getting-started/recording-restart.md#statistical-cpu-cycles)
# takes a transfer as a triple of donor ID, receiver ID and rate.
# Each call to `step` takes an absolute time bound in seconds. We record
# accepted snapshots, write a checkpoint after three cycles and resume
# from disk with the same dilution process. The checkpoint restores the
# transfer configuration and both populations together.
#
# Advance both runs on the same schedule and compare complete checkpoints
# at 60 s. This checks future state, including the fitted rows and clocks.
# Keep the same Particula and NumPy versions when restarting. The recorder
# holds diagnostics for the figure. Its totals alone cannot recover the
# fitted population.


# %%
def simulate():
    """Return the checked history and its physical identifiers."""
    aerosol, reference = build_case()
    dilution = par.dynamics.Dilution(
        par.dynamics.DilutionStrategy(coefficient=np.log(2) / 60)
    )
    exchange = StatisticalExchange(((DONOR, RECEIVER, 0.025),))
    run = CPUSimulation(
        aerosol,
        dilution,
        time_step=10.0,
        statistical_coupling=StatisticalCoupling(exchange=exchange),
    )
    history = Recorder(
        ("number_density", "particle_mass_density", "gas_concentration")
    )
    history.record(run.time, run.snapshot())
    for bound in (10, 20, 30):
        run.step(bound)
        history.record(run.time, run.snapshot())

    with TemporaryDirectory() as directory:
        path = Path(directory) / "boxes.restart"
        save_cpu_checkpoint(run.checkpoint(), path)
        resumed = CPUSimulation.resume(load_cpu_checkpoint(path), dilution)
    for bound in (40, 50, 60):
        run.step(bound)
        resumed.step(bound)
        history.record(resumed.time, resumed.snapshot())
    np.testing.assert_equal(
        asdict(run.checkpoint()), asdict(resumed.checkpoint())
    )

    data = history.arrays()
    check_budgets(data, reference, aerosol)
    receiver = history.metadata["box_ids"].index(RECEIVER)
    organic = history.metadata["material_registry"].index(ORGANIC)
    mass = data["particle_mass_density"][:, receiver]
    share = mass[:, organic] / mass.sum(axis=1)
    print(f"Organic mass fraction rises from {share[0]:.1%} to {share[-1]:.1%}")
    print("All inventory checks and the 60 s restart comparison passed.")
    return {
        "receiver_id": RECEIVER,
        "donor_id": DONOR,
        "time_s": data["time"].tolist(),
        "box_ids": history.metadata["box_ids"],
        "number_m3": data["number_density"].tolist(),
        "tracer_kg_m3": data["gas_concentration"][:, receiver, 0].tolist(),
        "organic_fraction": share.tolist(),
    }


# %% [markdown]
# ## Inflow briefly outweighs dilution
#
# Compare each concentration with its own starting value. The receiver
# reaches 114% at 20 s while its gas tracer has fallen to 79%. The donor
# supplies fewer particles at each step, so the receiver falls below its
# starting concentration by 50 s. Symbols mark accepted steps.


# %%
def plot_results(report):
    """Plot the change in concentration relative to each initial value."""
    import matplotlib.pyplot as plt
    from particula import plotting

    number = np.asarray(report["number_m3"])
    gas = np.asarray(report["tracer_kg_m3"])
    with plt.style.context("particula.default"):
        fig, ax = plotting.subplots(size="wide")
        for box, label, marker in (
            (report["receiver_id"], "Receiver particles", "o"),
            (report["donor_id"], "Donor particles", "s"),
        ):
            values = number[:, report["box_ids"].index(box)]
            ax.plot(
                report["time_s"],
                100 * values / values[0],
                marker=marker,
                label=label,
            )
        ax.plot(
            report["time_s"],
            100 * gas / gas[0],
            marker="^",
            label="Receiver gas",
        )
        ax.set(
            xlabel="Time (s)",
            ylabel="Concentration (% of initial)",
            ylim=(0, 125),
        )
        plotting.legend(ax, placement="right")
        plotting.fit(fig)
    return fig


if __name__ == "__main__":
    report = simulate()
    if find_spec("matplotlib") is not None:
        import matplotlib.pyplot as plt

        figure = plot_results(report)
        plt.show()


# %% [markdown]
# ## What the receiver retained
#
# At 60 s, the receiver holds 91% of its initial particle count, but its
# organic share of dry mass has risen from 12.5% to 46.3%. Counting particles
# alone would miss the change in composition. The receiver gained organic
# material from the donor without any gas uptake or chemical reaction.
#
# These budget checks test bulk transfer. They leave open how well four
# rows preserve the original size distribution. To investigate that next,
# compare the fitted and resolved cumulative counts below several dry
# diameters, then repeat the fit with eight rows. Keep the original resolved
# population if you need to trace individual particles.
