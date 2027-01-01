"""Numerical collision matrix. Run explicitly with pytest -m slow."""

import math
from dataclasses import replace

import numpy as np
import pytest
from particula import dynamics as dyn
from particula.dynamics.coagulation.statistical_kernel import (
    get_statistical_kernel,
)
from particula.dynamics.coagulation.tests.cpu_algorithm_mode_test import (
    _independent_pair_oracle,
)
from particula.execution.prepared_processes import _plan_coagulation_mechanisms
from particula.gas import get_dynamic_viscosity, get_molecule_mean_free_path
from particula.particles import ParticleData, get_cunningham_slip_correction
from particula.particles.tests.statistical_particle_data_test import (
    _build_test_aerosol,
    _fit_test_population,
    _make_singleton_fixture,
)
from particula.util.constants import BOLTZMANN_CONSTANT, STANDARD_GRAVITY
from scripts.coagulation_validation.kernel_matrix import (
    AIR_DENSITY,
    DISSIPATION,
    FITS,
    Route,
    gpu,
    routes,
    strategy,
)

pytestmark = pytest.mark.slow
T, P = 290.0, 1e5
NATIVE = [r for r in routes() if r.name != "radius table"]


def _parents(count=(12, 8)):
    source = _make_singleton_fixture()
    source.population[0, :2] = count
    source.volume[0] = 2e-14
    # Keep dispersion daughters within the material fit domain.
    source.charge[0, 1] = 0
    return source


def _rates(row, source, mode):
    return get_statistical_kernel(
        strategy(row),
        source.masses[0, :2],
        source.density,
        source.charge[0, :2],
        T,
        P,
        algorithm_mode=mode,
    )


def _inventory(before, after):
    assert np.all(after.population >= 0)
    for name in (
        "species_mass_inventory",
        "water_mass_inventory",
        "charge_inventory",
    ):
        np.testing.assert_allclose(
            getattr(after, name), getattr(before, name), rtol=1e-13, atol=0
        )


def _hazard(kernel, volume):
    # Two integer cohorts, 12 and 8 members. All three transfers are four.
    return (66 * kernel[0, 0] + 96 * kernel[0, 1] + 28 * kernel[1, 1]) / (
        4 * volume
    )


@pytest.mark.warp
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]
)
@pytest.mark.parametrize("mode", gpu.COAGULATION_ALGORITHM_MODES)
@pytest.mark.parametrize(
    "attractive", [False, True], ids=["zero_product", "attractive"]
)
def test_grouped_warp_matrix(device, mode, attractive):
    """Compare every deployed mask and fit with a separate NumPy sum."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    from particula.execution.prepared_processes import (
        _get_coagulation_mechanism,
    )
    from particula.gpu.statistical_coagulation import WarpStatisticalCoagulation

    source = _parents()
    if attractive:
        source.charge[0, 1] = -2
    fit = _fit_test_population(source, capacity=2, buffer_capacity=1)
    owner = WarpStatisticalCoagulation(
        fit,
        device=device,
        algorithm_mode=mode,
        max_batch_size=4,
        max_pair_evaluations=512,
    )
    for row in NATIVE:
        if row.mask is None or (attractive and not row.mask & 2):
            continue
        plan = _plan_coagulation_mechanisms(strategy(row), algorithm_mode=mode)
        config = _get_coagulation_mechanism(plan)
        resolved = gpu.resolve_coagulation_mechanism_config(config)
        assert (resolved.mask, resolved.charged_model) == (
            row.mask,
            list(FITS).index(row.fit),
        )
        options = dict(
            mechanism_config=config,
            fluid_density=AIR_DENSITY,
            turbulent_dissipation=DISSIPATION,
            settling_density="mean",
        )
        kernel = sum(
            _rates(Route((term,), fit=row.fit), source, "reference")
            for term in row.terms
        )
        expected = _hazard(kernel, source.volume[0])
        trial = owner.copy()
        np.testing.assert_allclose(
            trial.total_propensity(T, P, **options),
            [expected, 0.0],
            rtol=5e-10,
            atol=0,
            err_msg=row.name,
        )
        if attractive and row.fit != "hard_sphere":
            # Negative control: change only the dispatched fit. The same
            # absolute hazard comparison must now reject this configuration.
            wrong = dict(
                options,
                mechanism_config=replace(config, charged_model="hard_sphere"),
            )
            substituted = trial.total_propensity(T, P, **wrong)[0]
            assert np.isfinite(substituted)
            assert not np.isclose(substituted, expected, rtol=5e-10, atol=0), (
                row.name
            )
        trial.step(T, P, 3 / expected, **options)
        wp.synchronize_device(device)
        after = trial.to_cpu()
        assert trial.last_events[0] > 0, row.name
        assert fit.population.sum() - after.population.sum() >= 4
        _inventory(fit, after)


def _scalar_terms(source):
    """Calculate cross rates (m³/s) independently of the matrix builders."""
    radius = source.radii[0, :2]
    mass = source.masses[0, :2].sum(axis=1)
    viscosity = get_dynamic_viscosity(T)
    path = get_molecule_mean_free_path(
        temperature=T, pressure=P, dynamic_viscosity=viscosity
    )
    slip = get_cunningham_slip_correction(path / radius)
    distance = radius.sum()
    density = np.mean(mass / (4 * np.pi / 3 * radius**3))
    velocity = (
        2 * STANDARD_GRAVITY * density * radius**2 * slip / (9 * viscosity)
    )
    diffusion = BOLTZMANN_CONSTANT * T * slip / (6 * np.pi * viscosity * radius)
    speed = np.sqrt(8 * BOLTZMANN_CONSTANT * T / (np.pi * mass))
    length = 8 * diffusion / (np.pi * speed)
    diameter = 2 * radius
    jump = ((diameter + length) ** 3 - np.hypot(diameter, length) ** 3) / (
        3 * diameter * length
    ) - diameter
    resistance = 1 / (
        4 * np.pi * diffusion.sum() * (distance + np.linalg.norm(jump))
    ) + 1 / (np.pi * distance**2 * np.linalg.norm(speed))
    return {
        "Brownian": 1 / resistance,
        "Stokes": np.pi * distance**2 * abs(velocity[1] - velocity[0]),
        "shear": math.sqrt(
            8 * np.pi / 15 * DISSIPATION * AIR_DENSITY / viscosity
        )
        * distance**3,
        **{
            fit: _independent_pair_oracle(
                fit, *radius, *mass, *source.charge[0, :2], T, P
            )
            for fit in FITS
        },
    }


@pytest.mark.parametrize("mode", gpu.COAGULATION_ALGORITHM_MODES)
def test_rates_and_evolving_members(mode):
    """Check initial and daughter pairs, including the zero and repulsive limits."""
    source = _parents()
    source.charge[0, 1] = -2
    for charge in (1, 0, 80):
        source.charge[0, 0] = charge
        expected = _scalar_terms(source)
        for row in NATIVE:
            if "van der Waals" in row.terms or row.name in (
                "drag",
                "DNS",
                "custom",
            ):
                continue
            # Gatti and Chahl evaluate unused branches for extreme repulsion.
            with (
                np.errstate(divide="ignore", invalid="ignore")
                if charge == 80
                and mode == "reference"
                and row.fit in ("gatti2008", "chahl2019")
                else np.errstate()
            ):
                actual = _rates(row, source, mode)
            assert np.all(np.isfinite(actual)) and np.all(actual >= 0)
            target = sum(
                expected[row.fit if term == "charged" else term]
                for term in row.terms
            )
            np.testing.assert_allclose(
                actual[0, 1], target, rtol=1e-11, atol=1e-30, err_msg=row.name
            )
        # Form a daughter with a different radius and material inventory.
        source.masses[0, 0] += source.masses[0, 1]


@pytest.mark.parametrize("row", NATIVE, ids=lambda row: row.name)
def test_native_grouping_and_loss_moments(row):
    """Compare wet pair sums, grouped collisions and deterministic removal."""
    source = _parents()
    reference = sum(
        _rates(Route((term,), fit=row.fit), source, "reference")
        for term in row.terms
    )
    assert np.all(np.isfinite(reference)) and np.all(reference >= 0)
    np.testing.assert_allclose(reference, reference.T, rtol=2e-12, atol=0)
    fit = _fit_test_population(source, capacity=2, buffer_capacity=1)
    for mode in gpu.COAGULATION_ALGORITHM_MODES:
        np.testing.assert_allclose(
            _rates(row, source, mode), reference, rtol=1e-11, atol=0
        )
        aerosol = _build_test_aerosol(fit.copy())
        process = dyn.Coagulation(
            strategy(row), algorithm_mode=mode, statistical_max_batch_size=4
        )
        process.execute(aerosol, 3 / _hazard(reference, source.volume[0]))
        assert fit.population.sum() - aerosol.particles.population.sum() >= 4
        _inventory(fit, aerosol.particles)
        for kind in ("discrete", "continuous_pdf"):
            order = np.argsort(source.radii[0, :2])
            radius = source.radii[0, order]
            width = np.diff(radius).item() / 2
            weights = np.array([12.0, 8.0])[order] / source.volume[0]
            scale = width if kind == "continuous_pdf" else 1.0
            data = ParticleData(
                masses=source.masses[:1, order].copy(),
                density=source.density,
                charge=source.charge[:1, order].copy(),
                population=weights[None, :] / scale,
                volume=np.ones(1),
                distribution_type=kind,
                radius_grid=radius if kind == "continuous_pdf" else None,
            )
            law = strategy(row, kind)
            matrix = law.kernel(data, T, P)
            loss = law.loss_rate(data, matrix, algorithm_mode=mode)
            # Endpoint trapezoid weights give the same two atom measures.
            for moment in (np.ones(2), radius**3):
                np.testing.assert_allclose(
                    scale * (loss @ moment),
                    (weights * moment)
                    @ reference[np.ix_(order, order)]
                    @ weights,
                    rtol=1e-11,
                    atol=0,
                )


def test_custom_charge_contrast():
    """Holding both radii fixed cannot reproduce an evolving charge law."""
    source = _parents()
    source.masses[0, 1] = source.masses[0, 0]
    row = Route(("custom",))
    first = _rates(row, source, "reference")
    source.charge[0, 1] = -2
    second = _rates(row, source, "optimized")
    assert second[0, 1] == 2 * first[0, 1] == 4 * second[0, 0]


def _ordinary():
    source = _parents((1, 1))
    # Put parents in distinct size bins, even for differential settling.
    source.masses[0, 1] *= 64
    return ParticleData(
        masses=source.masses[:1].copy(),
        density=source.density,
        charge=source.charge[:1].copy(),
        population=source.population[:1].copy(),
        volume=source.volume[:1].copy(),
        distribution_type="particle_resolved",
    )


def _merged(source, result, name):
    assert result.population.sum() == 1, name
    np.testing.assert_allclose(
        result.masses.sum(axis=1), source.masses.sum(axis=1), rtol=1e-13, atol=0
    )
    np.testing.assert_array_equal(
        result.charge.sum(axis=1), source.charge.sum(axis=1)
    )


@pytest.mark.parametrize("mode", gpu.COAGULATION_ALGORITHM_MODES)
def test_ordinary_numpy(mode):
    """Exercise actual slot merging rather than only the pair law."""
    source = _ordinary()
    for row in NATIVE:
        law = strategy(row)
        law.random_generator = np.random.default_rng(42)
        result = source.copy()
        duration = 10 * source.volume[0] / _rates(row, source, mode)[0, 1]
        law.step(result, T, P, duration, algorithm_mode=mode)
        _merged(source, result, row.name)


@pytest.mark.warp
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)]
)
@pytest.mark.parametrize("mode", gpu.COAGULATION_ALGORITHM_MODES)
def test_ordinary_warp(device, mode):
    """Check single-pair device dispatch and conservation for each fit."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("physical CUDA unavailable")
    from particula.execution.prepared_processes import (
        _get_coagulation_mechanism,
    )
    from particula.gpu.conversion import (
        from_warp_particle_data,
        to_warp_particle_data,
    )
    from particula.gpu.kernels.tests.coagulation_test import (
        _admitted_identity_step,
    )

    source = _ordinary()
    for row in NATIVE:
        if not row.mask:
            continue
        plan = _plan_coagulation_mechanisms(strategy(row), algorithm_mode=mode)
        config = _get_coagulation_mechanism(plan)
        source.charge[0, 1] = -2 if row.mask & 2 else 0
        state = to_warp_particle_data(source.copy(), device=device)
        duration = 10 * source.volume[0] / _rates(row, source, mode)[0, 1]
        _admitted_identity_step(
            state,
            temperature=T,
            pressure=P,
            time_step=duration,
            max_collisions=1,
            rng_seed=42,
            mechanism_config=config,
            turbulent_dissipation=DISSIPATION,
            fluid_density=AIR_DENSITY,
        )
        _merged(source, from_warp_particle_data(state, sync=True), row.name)


def test_standalone_table():
    """An off-grid affine rate gives exactly two collections per product."""
    from particula.dynamics.coagulation.particle_resolved_step.super_droplet_method import (
        get_super_droplet_coagulation_step,
    )

    radii = np.array([3.5, 1.5]) * 1e-6
    nodes = np.array([1.0, 2.0, 4.0]) * 1e-6
    counts = np.array([2.0, 8.0])
    volume = 2e-14
    for factor in (0.0, 1e-9, 1e-3):
        kernel = factor * np.add.outer(nodes, nodes)
        duration = 2 * volume / (8 * factor * radii.sum()) if factor else 1.0
        size, weight = get_super_droplet_coagulation_step(
            radii.copy(),
            counts.copy(),
            kernel,
            nodes,
            volume,
            duration,
            np.random.default_rng(17),
            multiple_collection=True,
        )
        np.testing.assert_array_equal(weight, [2, 4] if factor else counts)
        np.testing.assert_allclose(
            weight @ size**3, counts @ radii**3, rtol=3e-15, atol=0
        )


def test_seeded_first_jump_ensemble():
    """Check the grouped waiting law independently of later daughter hazards."""
    source = _parents()
    fit = _fit_test_population(source, capacity=2, buffer_capacity=1)
    for row in NATIVE:
        if len(row.terms) > 1:
            continue
        process = dyn.Coagulation(strategy(row), statistical_max_batch_size=4)
        hazard = _hazard(_rates(row, source, "reference"), source.volume[0])
        hits = 0
        for seed in range(512):
            aerosol = _build_test_aerosol(fit.copy())
            aerosol.particles.boxes[0].rng[0] = seed
            process.execute(aerosol, math.log(2) / hazard)
            hits += int(aerosol.particles.population.sum() < 20)
            if seed + 1 in (32, 128, 512):
                n = seed + 1
                assert abs(hits / n - 0.5) <= 4 * math.sqrt(0.25 / n), row.name
                print(row.name, n, hits)


def test_dispersion_and_drag_limits():
    """Check adaptive capture and low-Reynolds-number buoyant settling."""
    from particula.util.constants import GAS_CONSTANT, MOLECULAR_WEIGHT_AIR
    from scripts.coagulation_validation.profiles import potential_profile
    from scripts.coagulation_validation.reference import reference_capture

    source = _parents()
    source.charge[:] = 0
    radius = source.radii[0, :2]
    mass = source.masses[0, :2].sum(axis=1)
    density = np.mean(mass / (4 * np.pi / 3 * radius**3))
    air = P * MOLECULAR_WEIGHT_AIR / (GAS_CONSTANT * T)
    stokes = _scalar_terms(source)["Stokes"]
    drag = _rates(Route(("drag",)), source, "reference")
    np.testing.assert_allclose(
        drag[0, 1], stokes * (1 - air / density), rtol=1e-11, atol=0
    )
    np.testing.assert_array_equal(np.diag(drag), 0)

    contact = radius.sum()
    energy = BOLTZMANN_CONSTANT * T
    _, potential = potential_profile(
        min(radius) / contact, (0, 0), 7e-21 / energy, 0.0, 1.0
    )
    continuum, ballistic = reference_capture(potential)
    viscosity = get_dynamic_viscosity(T)
    path = get_molecule_mean_free_path(
        temperature=T, pressure=P, dynamic_viscosity=viscosity
    )
    friction = (
        6
        * np.pi
        * viscosity
        * radius
        / get_cunningham_slip_correction(path / radius)
    )
    reduced_mass = 1 / (1 / mass).sum()
    reduced_drag = 1 / (1 / friction).sum()
    kn = (
        math.sqrt(energy * reduced_mass)
        * continuum
        / (reduced_drag * contact * ballistic)
    )
    h = (
        4 * np.pi * kn**2
        + 25.836 * kn**3
        + math.sqrt(8 * np.pi) * 11.211 * kn**4
    ) / (1 + 3.502 * kn + 7.211 * kn**2 + 11.211 * kn**3)
    target = (
        reduced_drag * contact**3 / reduced_mass * ballistic**2 / continuum * h
    )
    observed = _rates(Route(("van der Waals",)), source, "reference")
    np.testing.assert_allclose(observed[0, 1], target, rtol=0.01, atol=0)


@pytest.mark.parametrize("mode", gpu.COAGULATION_ALGORITHM_MODES)
def test_ordinary_radius_table(mode):
    """Use each mode of the ordinary sampler with a supplied table."""
    from particula.dynamics.coagulation.particle_resolved_step.particle_resolved_method import (
        get_particle_resolved_coagulation_step,
    )

    pairs = get_particle_resolved_coagulation_step(
        np.array([1.5, 3.5]) * 1e-6,
        np.full((3, 3), 1e-15),
        np.array([1.0, 2.0, 4.0]) * 1e-6,
        1e-15,
        1.0,
        np.random.default_rng(17),
        algorithm_mode=mode,
    )
    np.testing.assert_array_equal(pairs, [[0, 1]])


def test_dns_tracer_limit():
    """Equal response times remove settling contrast as St tends to zero."""
    from particula.dynamics.coagulation.turbulent_dns_kernel.turbulent_dns_kernel_ao2008 import (
        get_turbulent_dns_kernel_ao2008,
    )

    radius = np.array([1e-8, 1e-8])
    dispersion = 0.02
    kernel = get_turbulent_dns_kernel_ao2008(
        particle_radius=radius,
        velocity_dispersion=dispersion,
        particle_inertia_time=np.full(2, 1e-18),
        stokes_number=np.full(2, 1e-16),
        kolmogorov_length_scale=1e-3,
        reynolds_lambda=23.0,
        normalized_accel_variance=2.0,
        kolmogorov_velocity=0.1,
        kolmogorov_time=0.01,
    )
    # Unit radial distribution and the folded-normal mean radial speed.
    target = 2 * np.pi * radius.sum() ** 2 * math.sqrt(2 / np.pi) * dispersion
    np.testing.assert_allclose(kernel, target, rtol=1e-11, atol=0)
