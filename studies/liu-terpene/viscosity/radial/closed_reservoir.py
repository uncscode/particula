"""Compare moving shells and native condensation in a sealed headspace."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import radial
from particula.dynamics import CondensationIsothermal
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.gas import (
    GasData,
    get_dynamic_viscosity,
    get_molecule_mean_free_path,
)
from particula.gas.vapor_pressure_strategies import (
    ConstantVaporPressureStrategy,
)
from particula.particles import (
    ActivityIdealMass,
    ParticleData,
    SurfaceStrategyVolume,
    get_vapor_transition_correction,
)
from particula.util.constants import GAS_CONSTANT
from scipy.integrate import solve_ivp

# One initially homogeneous, 70 nm radius particle in a sealed box.
FRACTION = np.array([0.6, 0.4])
VOLUME = 1e-10  # m3 of air per particle
MASS = 4 * np.pi * radial.R0**3 * radial.RHO / 3  # kg per particle
SATURATION = np.array([1e-8, 3e-8])  # flat pure-component vapor, kg/m3
AMBIENT = np.array([3e-8, 1e-9])  # initial ambient vapor, kg/m3
PRESSURE = 101325.0  # Pa
SECONDS = np.array([0, 1, 5, 20, 60, 180])
# Preserve the historical shell model's viscosity path on both sides.
VISCOSITY = get_dynamic_viscosity(radial.T)
MEAN_FREE_PATH = get_molecule_mean_free_path(
    temperature=radial.T,
    pressure=PRESSURE,
    molar_mass=radial.MW,
    dynamic_viscosity=VISCOSITY,
)


def transport_speed(radius):
    """Return gas conductance per unit area at the current radius, in m/s."""
    beta = get_vapor_transition_correction(
        MEAN_FREE_PATH / radius, radial.ALPHA
    )
    return radial.DG * beta / radius


def outward(radius):
    """Return pure-component evaporation speeds at radius (m), in m/s."""
    return (
        transport_speed(radius)
        * np.exp(radial.KR / radius)
        * SATURATION
        / radial.RHO
    )


def inward(radius, escaped):
    """Return inward speeds in m/s from the evolving vapor concentration."""
    concentration = AMBIENT + escaped * MASS / VOLUME
    return transport_speed(radius) * concentration / radial.RHO


def native_reference():
    """Integrate native well-mixed rates and return signed gas gains.

    Rows follow the two material lanes and columns follow SECONDS. Each gain
    is normalized by initial total particle mass. The gas concentration and
    particle radius both evolve as the species inventories change.
    """
    names = ("A", "B")
    particle = ParticleData(
        masses=(FRACTION * MASS).reshape(1, 1, 2),
        population=np.ones((1, 1)),
        charge=np.zeros((1, 1)),
        density=np.full(2, radial.RHO),
        volume=np.array([VOLUME]),
        distribution_type="particle_resolved",
    )
    gas = GasData(
        name=list(names),
        molar_mass=np.full(2, radial.MW),
        concentration=AMBIENT[None, :].copy(),
        partitioning=np.ones(2, dtype=bool),
    )
    strategy = CondensationIsothermal(
        molar_mass=gas.molar_mass,
        diffusion_coefficient=radial.DG,
        accommodation_coefficient=radial.ALPHA,
        activity_strategy=ActivityIdealMass(),
        surface_strategy=SurfaceStrategyVolume(
            surface_tension=radial.SIGMA, density=radial.RHO
        ),
        vapor_pressure_strategy=[
            ConstantVaporPressureStrategy(
                c * GAS_CONSTANT * radial.T / radial.MW
            )
            for c in SATURATION
        ],
        species_map=CondensationSpeciesMap(names, ((0, 0), (1, 1))),
    )

    def rhs(_, escaped):
        particle.masses[0, 0] = (FRACTION - escaped) * MASS
        gas.concentration[0] = AMBIENT + escaped * MASS / VOLUME
        return (
            -strategy.mass_transfer_rate(
                particle, gas, radial.T, PRESSURE, dynamic_viscosity=VISCOSITY
            )[0]
            / MASS
        )

    sol = solve_ivp(
        rhs,
        (0, SECONDS[-1]),
        np.zeros(2),
        method="DOP853",
        t_eval=SECONDS,
        atol=1e-13,
        rtol=1e-11,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y


def closed_run(diffusivity, max_step, shells=16):
    """Return particle, gas and signed gas gains by species and sample time.

    Masses are normalized by the initial particle mass. Diffusivity is in
    m²/s and max_step is the maximum internal BDF step in seconds.
    """
    _, _, escaped, checks = radial.solve_evaporation(
        FRACTION,
        SECONDS / 60,
        diffusivity,
        shells,
        gas_rates=outward,
        incoming_rates=inward,
        max_step=max_step,
    )
    gas = AMBIENT[:, None] * VOLUME / MASS + escaped
    particle = checks["particle_species"]
    initial = FRACTION + AMBIENT * VOLUME / MASS
    np.testing.assert_allclose(
        (particle + gas) - initial[:, None], 0, rtol=0, atol=1e-9
    )
    if np.min(gas) < 0 or checks["min_mass_fraction"] < 0:
        raise AssertionError("Negative physical inventory")
    if not (np.all(escaped[0, 1:] < 0) and np.all(escaped[1, 1:] > 0)):
        raise AssertionError("Expected A uptake and B evaporation")
    return particle, gas, escaped


def qualify(out):
    """Write transient inventories and check mixing and time resolution."""
    reference = native_reference()
    rows = []
    errors = []
    for d in (1e-18, 1e-16, 1e-14):
        particle, gas, escaped = closed_run(d, 0.5)
        errors.append(np.max(np.abs(escaped - reference)))
        # Positive interval flux adds mass to the gas, negative flux is uptake.
        flux = np.diff(escaped, axis=1) * MASS / np.diff(SECONDS)
        for i, species in enumerate(("A", "B")):
            for j, seconds in enumerate(SECONDS):
                rows.append(
                    dict(
                        diffusivity_m2_s=d,
                        time_s=seconds,
                        species=species,
                        particle=particle[i, j],
                        gas=gas[i, j],
                        gas_gain=escaped[i, j],
                        native_gas_gain=reference[i, j],
                        mean_outward_kg_s=flux[i, j - 1] if j else None,
                    )
                )
    if not (errors[0] > errors[1] > errors[2] and errors[2] < 5e-4):
        raise AssertionError(f"Rapid-mixing limit: {errors}")

    # Hold the radial grid, diffusivity, sample times and BDF tolerances fixed.
    fine = closed_run(1e-18, 0.125)[2]
    steps = []
    for cap in (8, 2, 0.5):
        escaped = closed_run(1e-18, cap)[2]
        steps.append(
            dict(max_step_s=cap, max_difference=np.max(abs(escaped - fine)))
        )
    differences = [row["max_difference"] for row in steps]
    if not (
        differences[0] > differences[1] > differences[2]
        and differences[2] < 1e-6
    ):
        raise AssertionError(f"Time refinement: {steps}")

    out.mkdir(parents=True, exist_ok=True)
    radial.write(out / "closed-reservoir.csv", rows)
    radial.write(out / "time-refinement.csv", steps)
    print(
        "Maximum absolute native differences:",
        [float(error) for error in errors],
    )
    print("Time refinement:", steps)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    qualify(parser.parse_args().out)
