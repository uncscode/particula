# %% [markdown]
# # Can growth from one organic vapor change the light driving chemistry?
#
# Follow CAS3 from the [gas yield boxes](../../custom-processes/soap_yields.py)
# into AAS3 on a dry seed. First compare the long-time gas and particle
# masses with an isolated PMCAMx-SR call. Then use a synthetic gas reaction
# to ask whether updating the light changes how much material condenses.
# Only the first comparison has a host reference. See the
# [source audit](../../../validation/condensation/gas-chemistry.md#follow-cas3-into-aas3)
# for the switches and property tables.
#
# Run the ZIP from its extracted directory with the development version of
# Particula, NumPy, SciPy and Matplotlib on CPU. All inputs are local.
#
# From the checkout root, follow the
# [offline replay](../../../../guide/processes/gas-chemistry.md#inspect-organic-gas-production).
# Compare the two 20 µg/m³ controls before interpreting the smaller
# CAS3 import. The dry seed has one size section. The lamp uses invented
# properties and cannot supply atmospheric NO₂ photolysis frequencies.
#
# ## Bring in just one gas
#
# Supply a synthetic post-CB05 cell at 300 K and 1013.25 mb. Set PAR to
# 1 ppm, OH to 10⁻⁷ ppm, ten rates to 1 ppm/h each and the interval to
# 1 h. Seed CAS4 to exercise aging into CAS3. Include COO1 and COOB1
# to expose the two unmatched losses. All three bins start at 0.001 ppm.
# All remaining gases and bins start at zero.
# Record the terms separately. Only the final CAS3 enters the new box,
# once, converted with the aerosol module's gas constant and pressure.
# No additional PAR or OH is removed. To audit all five populated bins,
# use the AER mass table for a conditional balance. Its COOB1 mass differs
# from the alternative SOAP value. Keep both sinks outside the new box.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import style as mplstyle
from particula import Aerosol, plotting
from particula.dynamics import CondensationIsothermal, MassCondensation
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.catalog import soap
from particula.dynamics.chemistry.process import ChemistrySolver, GasChemistry
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.gas import EnvironmentData, GasData
from particula.gas.vapor_pressure_strategies import (
    ConstantVaporPressureStrategy,
)
from particula.optics import OpticalConfig, population_optics
from particula.optics.column import SpectralColumn
from particula.optics.radiative_transfer import solve_shortwave
from particula.optics.solar import SolarInput
from particula.optics.surface import lambertian_surface
from particula.particles import ParticleData
from particula.particles.activity_strategies import ActivityIdealMolar
from particula.particles.surface_strategies import SurfaceStrategyMass
from particula.util.constants import GAS_CONSTANT
from scipy.constants import c, h

MASS = 0.150  # kg/mol
NUMBER = 2e9  # particles/m³ air
SEED = 10e-9  # kg POC/m³ air
PRESSURE = 101325.0  # Pa
TEMPERATURE = 300.0  # K


def source(scheme):
    return soap.diagnose_soap(
        soap.soap_selection(Path("chemistry_catalog"), scheme),
        scheme=scheme,
        temperature=TEMPERATURE,
        pressure=PRESSURE / 100,
        duration=1,
        gas=dict.fromkeys(soap.GASES, 0) | {"PAR": 1},
        oxidants=dict(O=0, OH=1e-7, O3=0, NO3=0),
        bins=dict.fromkeys(soap.BINS, 0)
        | dict(CAS4=0.001, COO1=0.001, COOB1=0.001),
        fluxes=dict.fromkeys(soap.FLUXES, 1),
        units=dict(
            temperature="K",
            pressure="mb",
            duration="h",
            mixing_ratio="ppm",
            flux="ppm/h",
        ),
    )


def imported_mass(call, species):
    """Return CAS3 terms in kg/m³ air on the EQPARTO convention."""
    if species != "CAS3":
        raise ValueError("Only CAS3 has a qualified transfer here")
    factor = 1e-6 * PRESSURE * MASS / (8.3144 * TEMPERATURE)
    row = call["bins_ppm"][species]
    return {
        key: row[key] * factor
        for key in (
            "initial",
            "production",
            "aging_gain",
            "aging_loss",
            "final",
        )
    }


def external_terms(call, volume):
    """Track this fixture's open gas terms in kg per box using AER masses."""
    bins = call["bins_ppm"]
    masses = {
        "CAS2": MASS,
        "CAS3": MASS,
        "CAS4": MASS,
        "COO1": 0.250,
        "COOB1": 0.250,
    }
    if any(
        row["initial"] or row["production"] or row["final"]
        for name, row in bins.items()
        if name not in masses
    ):
        raise ValueError("Missing mass evidence for additional bins")
    scale = volume * 1e-6 * PRESSURE / (8.3144 * TEMPERATURE)
    totals = {
        key: scale
        * sum(mass * bins[name][key] for name, mass in masses.items())
        for key in ("initial", "production", "final")
    }
    totals["excess"] = scale * MASS * call["aging_excess_ppm"]
    for name in ("COO1", "COOB1"):
        totals[name] = -scale * masses[name] * bins[name]["unpaired_loss"]
    np.testing.assert_allclose(
        totals["final"] - totals["initial"],
        totals["production"]
        + totals["excess"]
        + totals["COO1"]
        + totals["COOB1"],
        rtol=1e-12,
        atol=0,
    )
    return totals


# %% [markdown]
# ## Partition the vapor
#
# One resolved slot represents 2 × 10⁹ identical particles per m³ of air.
# Its count scales with volume. Divide each bulk mass by number density
# to get kg per particle. The seed is 10 µg/m³ of nonvolatile POC.
# Material order is AAS3 (1500 kg/m³) then POC (1000 kg/m³).
# In the gas row only CAS3 partitions.
# X is initially absent in the host comparison.
#
# Use the [isothermal flux law](../../../../theory/dynamics/condensation-equations.md#condensation-isothermal)
# with mole fraction activity and C* = 10 µg/m³ at 300 K. The saturation
# pressure is C* RT/M in Pa. Use 0.1 accommodation and 1.18 × 10⁻⁵ m²/s
# diffusivity as a kinetic sensitivity. The tiny positive surface tension
# (10⁻¹⁰ N/m) approximates the flat interface in SOAP. It is a numerical
# control. The host sets a bulk equilibrium without this kinetic clock.
# Keep both TEMPERATURE and the box at 300 K. The example holds vapor
# pressure and diffusivity fixed and rejects other temperatures.


# %%
def chamber(volume, vapor, *, coating=0.0, precursor=0.0, empty=False):
    """Make a dry box from m³ air and component densities in kg/m³ air."""
    volume = np.float64(volume)
    masses = np.array([coating, SEED]) / NUMBER
    return Aerosol(
        particles=ParticleData(
            masses=np.zeros((1, 1, 2)) if empty else masses[None, None, :],
            population=np.array([[0.0 if empty else NUMBER * volume]]),
            density=np.array([1500.0, 1000.0]),
            charge=np.zeros((1, 1)),
            volume=np.array([volume]),
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            ["X", "CAS3"],
            np.array([MASS, MASS]),
            np.array([[precursor, vapor]], dtype=np.float64),
            np.array([False, True]),
        ),
        environment=EnvironmentData(
            temperature=np.array([TEMPERATURE]),
            pressure=np.array([PRESSURE]),
            saturation_ratio=np.zeros((1, 2)),
        ),
    )


def exchange(state, *, enabled=True):
    """Check the configured and current box temperatures before setup."""
    if TEMPERATURE != 300.0 or not np.array_equal(
        state.environment.temperature, [300.0]
    ):
        raise ValueError("Recompute saturation and transport away from 300 K")
    pairs = ((1, 0),) if enabled else ()
    return MassCondensation(
        CondensationIsothermal(
            molar_mass=np.array([MASS, MASS]),
            diffusion_coefficient=1.18e-5,
            accommodation_coefficient=0.1,
            activity_strategy=ActivityIdealMolar(np.array([MASS, 0.220])),
            surface_strategy=SurfaceStrategyMass(
                surface_tension=1e-10, density=1500.0
            ),
            vapor_pressure_strategy=ConstantVaporPressureStrategy(
                10e-9 * GAS_CONSTANT * TEMPERATURE / MASS
            ),
            species_map=CondensationSpeciesMap(("X", "CAS3"), pairs),
        ),
        algorithm_mode="reference",
    )


# %% [markdown]
# ## Check growth and composition
#
# Follow a 20 µg/m³ inventory toward the isolated equilibrium from either
# phase. Sample the radius and AAS3 mass fraction of the mixed particle.
# The dry volume adds the separate mass/density contributions. Use a 0.25 m³
# sample and 10 s steps for 10,800 s. With the vapor path 3D/c̄, one hour
# leaves a measurable difference between the two starting conditions.
# Compare the three-hour split with the archived routines before remapping.


# %%
def observe(state):
    particles = state.particles
    coating, seed = particles.species_mass_density[0]
    total = coating + seed
    x, vapor = state.gas.concentration[0]
    return dict(
        x=x,
        vapor=vapor,
        coating=coating,
        radius_nm=particles.radii[0, 0] * 1e9,
        fraction=coating / total if total else 0.0,
    )


def equilibration(total, coating):
    state = chamber(0.25, total - coating, coating=coating)
    owner = CPUSimulation(state, exchange(state), time_step=10)
    while owner.time < 10800:
        owner.step(10800)
    return observe(owner.snapshot())


# %% [markdown]
# ## Let the new particles change the next reaction rate
#
# Imagine a collimated lamp behind a 1 km optical path filled with the
# current aerosol. Only the direct beam reaches the reaction cell through
# an ideal angular filter. Compute homogeneous sphere optics with synthetic
# AAS3 and POC indices in air. Use a vertical beam, no incident diffuse
# light and a black lower boundary. The two 10 nm bands are centered at
# 350 and 400 nm. The incident densities are 1 and 0.8 W/m²/nm.
#
# For this beam alone the local spectral actinic energy flux
# equals the transmitted direct-normal irradiance. Convert to photons
# with λ/(hc). Multiply by the cross section in m²/molecule, branch yield
# and bandwidth in m. Sum to obtain J in s⁻¹. Neither diffuse nor reflected
# light passes the filter. This geometry cannot stand in for ambient sky.


# %%
def frequency(particles, *, depth_scale=1.0):
    wave = np.array([350e-9, 400e-9])
    config = OpticalConfig(
        wave, species_index=[[1.55 + 0.04j, 1.45 + 0.01j]] * 2
    )
    optical = population_optics(particles, config)
    column = SpectralColumn.from_population(
        wave, [1000.0, 0.0], optical
    ).scaled(depth_scale)
    sun = SolarInput(wave, 1.0, [1e9, 0.8e9], 0.0)
    light = solve_shortwave(column, sun, lambertian_surface(wave, 0.0))
    photons = light.direct_down[-1] * wave / (h * c)
    cross_section = np.array([2e-22, 1e-22])
    yield_fraction = np.array([0.5, 0.25])
    return float(np.sum(photons * cross_section * yield_fraction * 10e-9))


# %% [markdown]
# ## Combine the three calculations
#
# In a fresh 2 m³ sample add 20 µg/m³ of manufactured gas X. Its conversion
# yields one equal-mass vapor surrogate per molecule in the CAS3 lane.
# Give both gases one conserved label Q for the native gas budget. Q is
# a bookkeeping unit with no elemental interpretation. The ordinary
# first-order reaction takes the supplied beam J for one optical interval.
# This invented route is separate from the earlier PAR and OH calculation.
#
# At each optical boundary take the accepted state and start a fresh
# interval budget for the new rate. Each native CPU cycle advances gas
# chemistry then reversible transfer. Compare the signed contribution of
# the other writer to the measured coating gain before changing rates.


# %%
def reaction(state, rate):
    mechanism = ReactionMechanism.from_dict(
        {
            "version": 1,
            "basis": "mol/m^3-air",
            "species": {
                name: {"elements": {"Q": 1}} for name in ("gas:X", "gas:CAS3")
            },
            "reactions": [
                dict(
                    id="lamp",
                    reactants={"gas:X": 1},
                    products={"gas:CAS3": 1},
                    rate=dict(type="constant", k=rate, units="1/s"),
                )
            ],
        }
    )
    return GasChemistry(
        mechanism.bind(state.gas),
        ChemistrySolver(method="rk23", rtol=1e-9, atol=1e-20),
        track_budget=True,
    )


def interval(state, start, stop, step, rate, *, enabled=True):
    transfer = exchange(state, enabled=enabled)
    gas = reaction(state, rate)
    segment = Aerosol(
        particles=state.particles, gas=state.gas, environment=state.environment
    )
    gas.initialize_budget(segment, time=start)
    owner = CPUSimulation(segment, gas | transfer, time=start, time_step=step)
    while owner.time < stop:
        owner.step(stop)
    end = owner.snapshot()
    ledger = gas.report(end)
    gained = (
        end.particles.species_mass_inventory
        - state.particles.species_mass_inventory
    )[0, 0]
    np.testing.assert_allclose(
        gained,
        -ledger["species"]["CAS3"]["other_processes"]["kg"],
        rtol=1e-10,
        atol=1e-23,
    )
    return end, ledger


def experiment(vapor, *, optical=30, step=5, frozen=False, depth_scale=1.0):
    state = chamber(2.0, vapor, precursor=20e-9)
    trace = []
    if optical <= 0 or 600 % optical:
        raise ValueError("Optical interval must divide 600 s")
    for time in range(0, 601, optical):
        rate = (
            trace[0]["j"]
            if frozen and trace
            else frequency(state.particles, depth_scale=depth_scale)
        )
        trace.append(dict(time=time, j=rate, **observe(state)))
        if time < 600:
            state, _ = interval(state, time, time + optical, step, rate)
    return trace


# %% [markdown]
# ## Compare the outcomes
#
# Check both sources independently. The alternative changes biomass
# burning, so we expect the same CAS3 here. Before turning on X, compare
# the equilibrated phases with the isolated host, first for the large
# challenge and then for the smaller import. Use the same import in all
# four 600 s experiments. Change only the optical depth or freeze J at
# the initial seeded value. The left panel shows the driving frequency.
# The right panel shows the mass that reaches the particles.


# %%
def calculate():
    imports = []
    for scheme in ("pmcamx-soap", "pmcamx-soap-alt"):
        call = source(scheme)
        terms = imported_mass(call, "CAS3")
        print(scheme, "CAS3 (µg/m³)")
        for key, value in terms.items():
            print(f"  {key} {value * 1e9:.7f}")
        print(f"Aging excess {call['aging_excess_ppm']:.7g} ppm")
        print(f"Unpaired losses {call['unpaired_loss_ppm']:.7g} ppm")
        print("Conditional AER budget (kg in 2 m³)")
        for key, value in external_terms(call, 2.0).items():
            print(f"  {key} {value:.7g}")
        imports.append(terms["final"])
    vapor = imports[0]
    np.testing.assert_equal(vapor, imports[1])
    for total, initial, host in (
        (20e-9, 0.0, [6.623734474, 13.376265526]),
        (20e-9, 20e-9, [6.623734474, 13.376265526]),
        (vapor, 0.0, [0.448885441, 0.320442171]),
    ):
        end = equilibration(total, initial)
        phases = np.array([end["vapor"], end["coating"]]) * 1e9
        np.testing.assert_allclose(phases, host, rtol=0, atol=2e-6)
        print(
            f"Gas and coating {phases} µg/m³, radius {end['radius_nm']:.3f} nm, "
            f"AAS3 mass fraction {end['fraction']:.5f}"
        )
    results = {
        "Clear": experiment(vapor, depth_scale=0.0),
        "Frozen": experiment(vapor, frozen=True),
        "Updated": experiment(vapor),
        "Double depth": experiment(vapor, depth_scale=2.0),
    }
    for label, trace in results.items():
        final = trace[-1]
        print(
            f"{label} at 600 s, X {final['x'] * 1e9:.4f} µg/m³, "
            f"coating {final['coating'] * 1e9:.4f} µg/m³"
        )
    return results


@mplstyle.context("particula.default")
def plot_results(report):
    fig, (left, right) = plotting.subplots(1, 2, size="wide")
    for (label, trace), style in zip(
        report.items(), ("--", ":", "-", "-."), strict=True
    ):
        time = [row["time"] for row in trace]
        left.step(
            time,
            [row["j"] * 1e3 for row in trace],
            style,
            where="post",
            label=label,
        )
        right.plot(
            time, [row["coating"] * 1e9 for row in trace], style, label=label
        )
    left.set(xlabel="Time (s)", ylabel="J (10⁻³ s⁻¹)", title="Light reaching X")
    right.set(
        xlabel="Time (s)", ylabel="Coating (µg/m³)", title="Particle growth"
    )
    plotting.legend(right)
    plotting.fit(fig)
    plt.show()


if __name__ == "__main__":
    plot_results(calculate())

# %% [markdown]
# ## What controls the response?
#
# The 20 µg/m³ cases converge to the same partition from opposite sides.
# The small CAS3 import alone adds about 0.32 µg/m³ at equilibrium.
# Much of the growth in the illuminated runs therefore requires X.
# With the direct beam updated every 30 s and chemistry followed by
# condensation every 5 s, the growing particles reduce J. More X survives
# and less material condenses than with frozen light. Doubling optical
# depth strengthens this effect.
#
# Try halving the two intervals separately. Check both phases and X
# against the [refinement results](../../../validation/condensation/gas-chemistry.md#follow-cas3-into-aas3).
# An atmospheric prediction would require the evolving angular light field,
# a measured reaction spectrum and a real route back to the gas source.
