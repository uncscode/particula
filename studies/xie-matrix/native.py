"""Independent finite-dose check with the native Particula condensation step."""

import numpy as np
import particula as par
from exposure import integrated
from matrix import Host
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from scipy.constants import R


def chamber(
    k=10**0.68,
    dose_ng=50.0,
    sigma=0.03,
    dt=2.0,
    duration=1200.0,
    loss_time=600.0,
    mass=10.0,
    diameter=200.0,
    alpha=1.0,
    molar=0.16214,
    closure="kinetic",
    solvent=None,
):
    """A tracer condenses into a nonvolatile host. Radius and activity evolve."""
    t = 298.0
    pressure = 101300.0
    density = 1300.0
    radius = diameter * 0.5e-9
    particle_mass = density * 4 * np.pi * radius**3 / 3
    host_mass = mass * 1e-9
    dose = dose_ng * 1e-12
    number = host_mass / particle_mass
    # For the Raoult check the organic host and its fixed water are represented
    # by one inert species preserving both total volume and mole count.
    activity = par.particles.ActivityIdealMass()
    host_molar = 0.2
    host_density = density
    if solvent is not None:
        host_molar, water_ratio = solvent
        host_density = (1 + water_ratio) / (1 / density + water_ratio / 1000.0)
        particle_mass *= 1 + water_ratio
        radius *= (1 + 1.3 * water_ratio) ** (1 / 3)
        activity = par.particles.ActivityIdealMolar(
            molar_mass=np.array([molar, host_molar])
        )
    densities = np.array([density, host_density])
    particles = par.particles.ParticleData(
        masses=np.array([[[0.0, particle_mass]]]),
        density=densities,
        population=np.array([[number]]),
        charge=np.zeros((1, 1)),
        volume=np.ones(1),
        distribution_type="discrete",
    )
    gas = (
        par.gas.GasDataBuilder()
        .set_names(["label", "host"])
        .set_molar_mass(np.array([molar, host_molar]), "kg/mol")
        .set_concentration(np.array([dose, 0.0]), "kg/m^3")
        .set_partitioning([True, False])
        .build()
    )
    surface = (
        par.particles.SurfaceStrategyVolumeBuilder()
        .set_density(densities, "kg/m^3")
        .set_surface_tension(np.array([sigma, sigma]), "N/m")
        .build()
    )
    vp = par.gas.VaporPressureFactory().get_strategy(
        "constant",
        {
            "vapor_pressure": k * 1e-9 * R * t / molar,
            "vapor_pressure_units": "Pa",
        },
    )
    model = par.dynamics.CondensationIsothermal(
        molar_mass=gas.molar_mass,
        diffusion_coefficient=1e-5,
        accommodation_coefficient=alpha,
        activity_strategy=activity,
        surface_strategy=surface,
        vapor_pressure_strategy=[vp, vp],
        species_map=CondensationSpeciesMap(tuple(gas.name), ((0, 0),)),
    )
    mfp = par.gas.get_molecule_mean_free_path(
        molar_mass=molar, temperature=t, pressure=pressure
    )
    speed = par.particles.get_mean_thermal_speed(
        particle_mass=molar / 6.02214076e23, temperature=t
    )
    choices = {"default": mfp, "bertrand": 68e-9, "kinetic": 3e-5 / speed}
    # The native API derives path from viscosity. Use its linear dependence
    # as a numerical adapter, not a measurement of the viscosity of air.
    viscosity = (
        par.gas.get_dynamic_viscosity(temperature=t) * choices[closure] / mfp
    )
    mfp = par.gas.get_molecule_mean_free_path(
        molar_mass=molar,
        temperature=t,
        pressure=pressure,
        dynamic_viscosity=viscosity,
    )
    assert np.isclose(mfp, choices[closure], atol=1e-16)
    ref = par.particles.get_mean_thermal_speed(
        particle_mass=0.16214 / 6.02214076e23, temperature=t
    )
    k0 = par.particles.get_vapor_transition_correction(mfp / radius, alpha)
    k1 = par.particles.get_vapor_transition_correction(
        3e-5 / ref / radius, alpha
    )
    equivalent = Host(
        k if solvent is None else k * host_molar / (molar * (1 + water_ratio)),
        alpha=alpha,
    )
    # Match particle number and the wet collision radius at fixed dry mass.
    rate_ratio = (k0 / k1) * (radius / (diameter * 0.5e-9)) ** 3
    # Scale time and wall lifetime equally to swap the gas conductance only.
    p0, g0, _ = integrated(
        equivalent,
        duration * rate_ratio,
        mass=mass,
        diameter=diameter if solvent is None else radius * 2e9,
        loss_min=loss_time * rate_ratio / 60.0,
    )
    sink = -np.expm1(-dt / 2 / loss_time)
    output = [(0.0, 1.0)]
    lost = 0.0
    steps = round(duration / dt)
    assert steps * dt == duration
    for _ in range(steps):
        left = gas.concentration[0, 0] * sink
        gas.concentration[0, 0] -= left
        particles, gas = model.step(
            particle=particles,
            gas_species=gas,
            temperature=t,
            pressure=pressure,
            time_step=dt,
            dynamic_viscosity=viscosity,
        )
        right = gas.concentration[0, 0] * sink
        gas.concentration[0, 0] -= right
        lost += left + right
        p = particles.masses[0, 0, 0] * number / dose
        g = gas.concentration[0, 0] / dose
        assert min(p, g) >= 0 and abs(p + g + lost / dose - 1) < 1e-9
        assert particles.masses[0, 0, 1] == particle_mass
        output.append((p, g))
    pm, gm = np.trapezoid(np.array(output), axis=0) / steps
    return dict(
        closure=closure,
        collision_ratio=4e-5 * k0 / (alpha * speed * radius),
        k=k,
        dose_ng=dose_ng,
        sigma=sigma,
        dt=dt,
        loss_s=loss_time,
        mfp_nm=mfp * 1e9,
        rate_ratio=rate_ratio,
        alpha=alpha,
        molar=molar,
        p=pm,
        g=gm,
        score=pm - gm,
        linear_score=p0 - g0,
        budget_error=p + g + lost / dose - 1,
    )


def native_checks():
    """Check explicit time resolution, trace limit, curvature and conventions."""
    import polars as pl

    rows = []
    for config in (
        {"sigma": 1e-8, "dose_ng": 0.05},
        {},
        {"closure": "default"},
        {"closure": "bertrand"},
        {"molar": 0.16814},
        {"k": 11.0},
        {"k": 10**0.72},
    ):
        for dt in (
            (4.0, 2.0, 1.0, 0.5)
            if config in ({}, {"sigma": 1e-8, "dose_ng": 0.05})
            else (1.0,)
        ):
            rows.append(chamber(**config, dt=dt))
    for k in (10**0.68, 10**0.72):
        for dt in (0.5, 0.25):
            rows.append(chamber(k=k, dt=dt, molar=0.16814))
    assert abs(rows[3]["score"] - rows[3]["linear_score"]) < 0.001
    assert abs(rows[6]["score"] - rows[7]["score"]) < 0.001
    return pl.DataFrame(rows)


if __name__ == "__main__":
    print(native_checks().write_csv())
