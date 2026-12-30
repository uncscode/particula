"""Distinguish direct particle calculations from supplied properties."""

import numpy as np
import pytest
from particula import citations, gas, particles
from particula.particles.properties import ccn, diffusion_coefficient
from particula.particles.properties.tests.ccn_test import seed_boxes


def _uses(run):
    (snapshot,) = run.cite().snapshots()
    return set(snapshot.data()["observed"])


def test_supplied_inertia_and_air_settling():
    """Match the no-buoyancy limit without crediting a supplied time."""
    r, rho, t, p = 0.5e-6, 1000.0, 298.15, 101325.0
    nu = gas.get_dynamic_viscosity(t) / 1.184
    path = gas.get_molecule_mean_free_path(temperature=t, pressure=p)
    slip = particles.get_cunningham_slip_correction(path / r)
    tau = particles.get_particle_inertia_time(r, rho, 1.184, nu)

    def settle(time):
        return particles.get_particle_settling_velocity_via_inertia(
            time, r, 1e-4, slip, 9.80665, nu
        )

    with citations.collect() as supplied:
        speed = settle(tau)
    with citations.collect() as computed:
        assert (
            settle(particles.get_particle_inertia_time(r, rho, 1.184, nu))
            == speed
        )
    with citations.collect() as air:
        stokes = particles.get_particle_settling_velocity_via_system_state(
            r, rho, t, p
        )
    correction = 1 + 0.15 * (2 * r * 1e-4 / nu) ** 0.687
    assert speed * correction == pytest.approx(stokes, rel=2e-15, abs=0)
    assert _uses(supplied) == {
        "particle.transport.supplied_inertia",
        "particle.transport.reynolds",
        "particle.transport.schiller_naumann",
    }
    assert _uses(computed) == _uses(supplied) | {"particle.transport.inertia"}
    assert _uses(air) == {
        "gas.viscosity.sutherland.numpy",
        "gas.viscosity.air_constant",
        "gas.viscosity.reference_temperature",
        "gas.viscosity.reference_viscosity",
        "gas.mean_free_path.numpy",
        "gas.mean_free_path.air_molar_mass",
        "particle.transport.knudsen.numpy",
        "particle.transport.slip.numpy",
        "particle.transport.stokes",
    }


@pytest.mark.parametrize(
    ("radius", "branch"),
    [
        (1e-6, None),
        (20e-6, "creeping_drag"),
        (30e-6, "drag_transition"),
        (50e-6, "schiller_naumann"),
        (2e-3, "drag_plateau"),
    ],
)
def test_standard_drag_selects_returned_regime(radius, branch):
    """The Stokes estimate and discarded trials cannot select extra fits."""
    args = radius, 1000.0, 1.2, 1.8e-5, 1.0
    solve = particles.get_particle_settling_velocity_with_drag
    expected = solve(*args)
    with citations.collect() as run:
        assert solve(*args) == expected
    uses = {
        "gas.viscosity.kinematic",
        "particle.transport.stokes",
        "particle.transport.reynolds",
    }
    if branch:
        uses.update(
            ("particle.transport.drag_balance", "particle.transport." + branch)
        )
    assert _uses(run) == uses


def test_dense_branch_and_rejected_vector():
    """A later invalid bin rejects the entire provisional chain."""
    solve = particles.get_particle_settling_velocity_with_drag
    with citations.collect() as run:
        solve(
            1e-6,
            1000.0,
            1.2,
            1.8e-5,
            1.0,
            shape_factor=1.1,
            drag_model="schiller_naumann_dense",
        )
    assert _uses(run) == {
        "gas.viscosity.kinematic",
        "particle.transport.stokes",
        "particle.transport.reynolds",
        "particle.transport.shape",
        "particle.transport.schiller_naumann",
        "particle.transport.dense",
    }
    with (
        citations.collect() as rejected,
        pytest.raises(ValueError, match="denser"),
    ):
        solve(
            1e-6,
            np.array([1000.0, 1.0]),
            1.2,
            1.8e-5,
            1.0,
            drag_model="schiller_naumann_dense",
        )
    assert not rejected.cite().snapshots()


def test_supplied_mobility_and_size_factors():
    """Same units and factors need not imply the same calculations."""
    with citations.collect() as mobility:
        particles.get_diffusion_coefficient(300.0, 1e11)
    assert _uses(mobility) == {"particle.transport.diffusion"}
    with citations.collect() as size:
        particles.get_aerodynamic_length(1e-7, 1.4, 1.3, 1500.0)
    assert _uses(size) == {"particle.transport.aerodynamic_length"}
    with citations.collect() as shaped:
        particles.get_aerodynamic_length(
            1e-7, 1.4, 1.3, 1500.0, aerodynamic_shape_factor=1.1
        )
    assert _uses(shaped) == _uses(size) | {"particle.transport.shape"}
    with citations.collect() as collision:
        particles.get_collision_radius_wq2022_rg(10e-9, 1e-9)
    assert _uses(collision) == {"particle.collision.wq2022_rg"}
    assert set(collision.cite().data()["works"]) == {"Particula"}


def test_zero_limits_preserve_the_evaluated_method():
    """Zero is an allowed input for these direct calculations."""
    with citations.collect() as run:
        assert (
            particles.get_particle_inertia_time(0.0, 1000.0, 1.2, 1.5e-5) == 0
        )
        assert particles.get_diffusion_coefficient(298.0, 0.0) == 0
        assert particles.get_aerodynamic_length(0.0, 1.0, 1.0, 1500.0) == 0
        assert particles.get_collision_radius_mg1988(0.0) == 0
    assert _uses(run) == {
        "particle.transport.inertia",
        "particle.transport.diffusion",
        "particle.transport.aerodynamic_length",
        "particle.collision.mg1988",
    }


def test_large_aggregate_fit_requires_representable_radii():
    """Withhold the whole array if one calculated radius underflows."""
    radius = particles.get_collision_radius_mzg2002
    with citations.collect() as valid:
        radius(48e-9, 1.3)
    assert _uses(valid) == {"particle.collision.mzg2002"}
    with citations.collect() as invalid:
        radii = radius(np.array([48e-9, 5e-324]), np.array([1.3, 1e-6]))
    assert radii[0] > 0 and radii[1] == 0
    assert not invalid.cite().snapshots()


def test_pair_radius_credit_requires_a_positive_result():
    """Preserve extrapolated radii without credit for a negative size."""
    radius = particles.get_collision_radius_tt2012
    args = (16, 48e-9, 12e-9)
    expected = radius(0.3, *args)
    assert expected < 0
    with citations.collect() as invalid:
        assert radius(0.3, *args) == expected
        # A cubic exponent and negative prefactor can hide a negative
        # individual Smoluchowski radius behind a positive pair result.
        dimension = 0.3497 / (3 - 0.8806)
        assert radius(dimension, 0.1, 48e-9, 12e-9) > 0
    assert not invalid.cite().snapshots()
    # Positive extrapolation still uses the published coefficients.
    for dimension in (1.4, 1.8):
        with citations.collect() as run:
            assert radius(dimension, *args) > 0
        assert _uses(run) == {"particle.collision.tt2012"}


def test_failed_opaque_and_replaced_calculations(monkeypatch):
    """A callback or a self-restoring substitute supplies no native chain."""
    module = diffusion_coefficient
    original = module._unobserved_mobility

    def substitute(**kwargs):
        monkeypatch.setattr(module, "_unobserved_mobility", original)
        particles.get_particle_inertia_time(1e-6, 1000.0, 1.2, 1.5e-5)
        return 1e11

    class Override(float):
        def __rmul__(self, other):
            particles.get_particle_reynolds_number(1e-6, 1.0, 1.5e-5)
            return 1.0

    with citations.collect() as run:
        with pytest.raises(ValueError):
            particles.get_particle_settling_velocity_via_system_state(
                1e-6, 1000.0, 298.0, 101325.0, shape_factor=0.5
            )
        particles.get_diffusion_coefficient(300.0, np.array([]))
        particles.get_diffusion_coefficient(300.0, Override(1.0))
        monkeypatch.setattr(module, "_unobserved_mobility", substitute)
        particles.get_diffusion_coefficient_via_system_state(
            1e-6, 298.0, 101325.0
        )
    assert not run.cite().snapshots()


def test_direct_transport_physical_domain():
    """Exclude invalid constants but allow buoyancy to reverse the speed."""
    stokes = particles.get_particle_settling_velocity
    args = (1e-6, 1000.0, 1.0, 1.8e-5)
    with citations.collect() as invalid:
        assert particles.get_diffusion_coefficient(300.0, 1e11, -1.0) < 0
        assert stokes(*args, gravitational_acceleration=0.0) == 0
        assert stokes(*args, fluid_density=-1.0) > 0
    assert not invalid.cite().snapshots()
    with citations.collect() as buoyant:
        assert stokes(*args, fluid_density=1100.0, shape_factor=1.1) < 0
    assert _uses(buoyant) == {
        "particle.transport.stokes",
        "particle.transport.shape",
    }


def test_sedimentation_does_not_claim_a_direct_settling_query():
    """A nested estimate cannot establish direct property evidence."""
    from particula.dynamics.coagulation.sedimentation_kernel import (
        get_sedimentation_kernel_sp2016_via_system_state,
    )

    with citations.collect() as run:
        for model in ("stokes", "drag"):
            get_sedimentation_kernel_sp2016_via_system_state(
                np.array([1e-7, 2e-7]),
                1000.0,
                298.15,
                101325.0,
                calculate_collision_efficiency=False,
                settling_model=model,
            )
    assert not run.cite().snapshots()


@pytest.mark.parametrize(
    "binding", ["_scale_stokes", "_bin_factor", "_shape_factor"]
)
def test_replaced_scale_disqualifies_nested_settling(monkeypatch, binding):
    """Direct and composed queries must use the native Stokes scaling."""
    from particula.dynamics.properties import wall_loss_coefficient as wall
    from particula.particles.properties import settling_velocity as settling

    monkeypatch.setattr(settling, binding, lambda *args, **kwargs: 1.0)
    with citations.collect() as run:
        settling.get_particle_settling_velocity(
            1e-6, 1000.0, 1.0, 1.8e-5, shape_factor=1.5
        )
        settling.get_particle_settling_velocity_via_system_state(
            1e-6, 1000.0, 298.15, 101325.0, shape_factor=1.5
        )
        settling.get_particle_settling_velocity_with_drag(
            1e-6, 1000.0, 1.2, 1.8e-5, 1.0, shape_factor=1.5
        )
        wall.get_spherical_wall_loss_coefficient_via_system_state(
            0.1, 1e-6, 1000.0, 298.15, 101325.0, 0.5, shape_factor=1.5
        )
    assert not run.cite().snapshots()


def test_replaced_stokes_dispatch_is_not_observed(monkeypatch):
    """Replacing the entire Stokes call also bypasses shape scaling."""
    from particula.particles.properties import settling_velocity as settling

    monkeypatch.setattr(settling, "_stokes_method", lambda: lambda **kw: 1e-4)
    with citations.collect() as run:
        settling.get_particle_settling_velocity_via_system_state(
            1e-6, 1000.0, 298.15, 101325.0
        )
        settling.get_particle_settling_velocity_with_drag(
            1e-6, 1000.0, 1.2, 1.8e-5, 1.0
        )
    assert not run.cite().snapshots()


def test_out_of_domain_transport_is_not_observed():
    """Pending fits also require a physical radius."""
    with citations.collect() as run:
        assert (
            particles.get_collision_radius_wq2022_rg_df_k0(
                1.8, 0.01, 1e-11, 1e-8
            )
            < 0
        )
        assert (
            particles.get_collision_radius_wq2022_rg_df_k0_a13(
                1.8, 1.0, 100.0, 10e-9, 10e-9
            )
            < 0
        )
        assert (
            particles.get_particle_reynolds_number(1e-200, 1e-200, 1.5e-5) == 0
        )
        particles.get_particle_settling_velocity_with_drag(
            50e-6, 1000.0, 1.2, 1.8e-5, 1.0, tol=0.0
        )
        for controls in (
            {"tol": np.array([1e-6, 1e-6])},
            {"tol": np.array(True)},
            {"max_iter": np.array([100])},
            {"re_threshold": np.array([0.1])},
            {"re_threshold": np.array(False)},
            {"re_threshold": [], "drag_model": "schiller_naumann_dense"},
        ):
            particles.get_particle_settling_velocity_with_drag(
                1e-6, 1000.0, 1.2, 1.8e-5, 1.0, **controls
            )
    assert not run.cite().snapshots()


def test_exhausted_standard_drag_search_preserves_warning_and_speed():
    """An exhausted search returns the same estimate without attribution."""
    from scipy.optimize import OptimizeWarning

    solve = particles.get_particle_settling_velocity_with_drag
    args = (50e-6, 1000.0, 1.2, 1.8e-5, 1.0)
    with pytest.warns(OptimizeWarning):
        expected = solve(*args, max_iter=1)
    with citations.collect() as run, pytest.warns(OptimizeWarning):
        assert solve(*args, max_iter=1) == expected
    assert not run.cite().snapshots()


def test_cyclic_kappa_keeps_the_original_validation_error():
    """Let the numerical validator reject self-referential input."""
    cyclic = []
    cyclic.append(cyclic)
    with citations.collect() as run, pytest.raises(ValueError):
        particles.get_kappa_kohler_critical_saturation_ratio(cyclic, 1e-7, 2e-9)
    assert not run.cite().snapshots()


def test_invalid_volumes_preserve_results_without_growth_credit():
    """A single negative volume disqualifies the whole broadcast result."""
    with citations.collect() as run:
        water = particles.get_water_volume_from_kappa(
            np.array([1.0, -1.0]), 0.3, 0.5
        )
        np.testing.assert_array_equal(water, [0.3, -0.3])
        assert particles.get_solute_volume_from_kappa(-1.0, 1.0, 0.5) == -0.5
        assert particles.get_kappa_from_volumes(1.0, -1.0, 0.5) == -1.0
        assert particles.get_kappa_from_volumes(-1.0, 1.0, 0.5) == -1.0
    assert not run.cite().snapshots()


def test_volume_caps_and_floor():
    """Resolve the activity cap even for extended precision input."""
    activity = np.longdouble(1) - np.longdouble("1e-17")
    with citations.collect() as capped:
        particles.get_water_volume_from_kappa(1.0, 0.3, activity)
        particles.get_kappa_from_volumes(1.0, 0.5, activity)
        particles.get_solute_volume_from_kappa(1.0, 0.0, 0.5)
    assert _uses(capped) == {"particle.activation.volume_limits"}
    with citations.collect() as both:
        particles.get_kappa_from_volumes(1.0, 0.5, np.array([0.5, 1.0]))
    assert _uses(both) == {
        "particle.activation.volume_limits",
        "particle.activation.volumes",
    }


def test_volume_limits_and_activation():
    """Dry guards, interior volume and the insoluble limit are distinct."""
    with citations.collect() as dry:
        assert particles.get_water_volume_from_kappa(1.0, 0.3, 0.0) == 0
    assert _uses(dry) == {"particle.activation.volume_limits"}
    with citations.collect() as interior:
        assert particles.get_water_volume_from_kappa(1.0, 0.3, 0.5) == 0.3
    assert _uses(interior) == {"particle.activation.volumes"}
    with citations.collect() as insoluble:
        particles.get_kappa_kohler_critical_dry_diameter(0.0, 1.001, 2e-9)
    assert _uses(insoluble) == {"particle.activation.kelvin_limit"}
    with citations.collect() as peaks:
        particles.get_kappa_kohler_critical_saturation_ratio(
            [[0.0, 0.3]], 1e-7, 2e-9
        )
    assert _uses(peaks) == _uses(insoluble) | {"particle.activation.kohler"}


def test_ccn_selects_material_mixing_and_computed_kelvin_length():
    """Empty padding and a supplied Kelvin length earn no extra work."""
    state = seed_boxes("discrete")
    common = ccn.CCNConfig(
        saturation_ratios=[1.002],
        water_index=0,
        kappa=0.3,
        kelvin_diameter=2e-9,
    )
    mixed = ccn.CCNConfig(
        saturation_ratios=[1.002], water_index=0, material_kappa=[0, 0.2, 0.4]
    )
    with citations.collect() as supplied:
        ccn.evaluate_ccn(state, common)
    with citations.collect() as computed:
        ccn.evaluate_ccn(state, mixed)
    assert _uses(supplied) == {
        "particle.activation.ccn",
        "particle.activation.kohler",
    }
    assert _uses(computed) == _uses(supplied) | {
        "particle.activation.kelvin_length",
        "particle.activation.mixing",
    }
    state.particles.masses[..., 1:] = 0
    with citations.collect() as empty:
        ccn.evaluate_ccn(state, mixed)
    assert not empty.cite().snapshots()
    with citations.collect() as threshold_only:
        ccn.evaluate_ccn(state, common)
    assert _uses(threshold_only) == {"particle.activation.kohler"}


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_ccn_count_overflow_preserves_legacy_output(dtype):
    """A valid per-slot count can still overflow a sum of activated slots."""
    from types import SimpleNamespace

    config = ccn.CCNConfig(
        saturation_ratios=[1.002],
        kappa=0.3,
        water_index=0,
        kelvin_diameter=2e-9,
    )
    data = SimpleNamespace(
        arrays={
            "particle_concentration": np.full((1, 1, 5), 2**62, dtype=dtype),
            "particle_masses": np.tile([0.0, 1e-15], (1, 1, 5, 1)),
            "volume": np.ones((1, 1), dtype=dtype),
        },
        metadata={
            "science": {
                "distribution_type": "discrete",
                "material_density_kg_m3": [1000.0, 1500.0],
            }
        },
    )
    expected = ccn.evaluate_ccn_history(data, config)
    with citations.collect() as wrapped:
        actual = ccn.evaluate_ccn_history(data, config)
    np.testing.assert_array_equal(
        actual.equilibrium_ccn_number_concentration,
        expected.equilibrium_ccn_number_concentration,
    )
    assert not wrapped.cite().snapshots()
    data.arrays["particle_concentration"][..., 1:] = 0
    with citations.collect() as single:
        ccn.evaluate_ccn_history(data, config)
    assert "particle.activation.ccn" in _uses(single)
    data.arrays["volume"] = 10**30
    with citations.collect() as invalid, pytest.raises(TypeError):
        ccn.evaluate_ccn_history(data, config)
    assert not invalid.cite().snapshots()


def test_ccn_history_stages_all_rows():
    """Only successful re-evaluation selects the equilibrium methods."""
    from types import SimpleNamespace

    state = seed_boxes("discrete")
    config = ccn.CCNConfig(
        saturation_ratios=[1.002],
        kappa=0.3,
        water_index=0,
        kelvin_diameter=2e-9,
    )
    p = state.particles
    data = SimpleNamespace(
        arrays={
            name: np.stack([v, v])
            for name, v in (
                ("particle_population", p.population),
                ("particle_masses", p.masses),
                ("volume", p.volume),
            )
        },
        metadata={
            "science": {
                "distribution_type": "discrete",
                "material_density_kg_m3": p.density,
            }
        },
    )
    with citations.collect() as run:
        ccn.evaluate_ccn_history(data, config)
    assert _uses(run) == {
        "particle.activation.ccn",
        "particle.activation.kohler",
    }
    # An invalid second sample must discard the first sample's evidence.
    for name, bad in (
        ("volume", -1.0),
        ("particle_masses", np.nan),
        ("particle_population", -1.0),
    ):
        row = data.arrays[name][1]
        initial = row.flat[0]
        row.flat[0] = bad
        expected = ccn.evaluate_ccn_history(data, config)
        with citations.collect() as rejected:
            actual = ccn.evaluate_ccn_history(data, config)
        np.testing.assert_array_equal(
            actual.equilibrium_ccn_number_concentration,
            expected.equilibrium_ccn_number_concentration,
        )
        assert not rejected.cite().snapshots()
        row.flat[0] = initial

    data.arrays["particle_concentration"] = (
        data.arrays.pop("particle_population")
        / data.arrays["volume"][..., None]
    )
    with citations.collect() as legacy:
        ccn.evaluate_ccn_history(data, config)
    assert _uses(legacy) == _uses(run)
    # Indexing a list can yield native rows from an opaque history.
    for distribution in ("particle_resolved", "statistical_particle"):
        data.metadata["science"]["distribution_type"] = distribution
        with citations.collect() as native_rows:
            ccn.evaluate_ccn_history(data, config)
        assert _uses(native_rows) == _uses(run)
        for name in ("particle_concentration", "particle_masses", "volume"):
            original = data.arrays[name]
            data.arrays[name] = list(original)
            expected = ccn.evaluate_ccn_history(data, config)
            with citations.collect() as opaque_rows:
                actual = ccn.evaluate_ccn_history(data, config)
            np.testing.assert_array_equal(
                actual.equilibrium_ccn_number_concentration,
                expected.equilibrium_ccn_number_concentration,
            )
            assert not opaque_rows.cite().snapshots()
            data.arrays[name] = original
    data.metadata["science"]["distribution_type"] = "discrete"
    volumes = data.arrays["volume"]
    for concentration, multiplier in ((-(2**62), 3), (2**62, 5)):
        data.arrays["volume"] = np.full_like(
            volumes, multiplier, dtype=np.int64
        )
        data.arrays["particle_concentration"] = np.full_like(
            data.arrays["particle_concentration"], concentration, dtype=np.int64
        )
        expected = ccn.evaluate_ccn_history(data, config)
        with citations.collect() as wrapped:
            actual = ccn.evaluate_ccn_history(data, config)
        np.testing.assert_array_equal(
            actual.equilibrium_ccn_number_concentration,
            expected.equilibrium_ccn_number_concentration,
        )
        assert not wrapped.cite().snapshots()
    data.arrays["volume"] = volumes
    data.arrays["particle_concentration"] = np.ones_like(
        data.arrays["particle_concentration"]
    )
    with citations.collect() as opaque:
        data.arrays["particle_concentration"] = data.arrays[
            "particle_concentration"
        ].tolist()
        ccn.evaluate_ccn_history(data, config)
    assert not opaque.cite().snapshots()
    data.arrays["particle_population"] = np.stack([p.population, p.population])
    data.arrays["volume"] = data.arrays["volume"][:1]
    with citations.collect() as failed, pytest.raises(IndexError):
        ccn.evaluate_ccn_history(data, config)
    assert not failed.cite().snapshots()


def test_shape_lookup_requires_the_tabulated_value(monkeypatch):
    """A caller-defined drag factor is not a published cylinder entry."""
    from particula.particles.properties.aerodynamic_size import (
        AERODYNAMIC_SHAPE_FACTOR_DICT,
        get_aerodynamic_shape_factor,
    )

    key = "cylinder_avg_aspect_10"
    with citations.collect() as tabulated:
        assert get_aerodynamic_shape_factor(key) == 1.43
    assert _uses(tabulated) == {"particle.transport.shape_lookup"}
    monkeypatch.setitem(AERODYNAMIC_SHAPE_FACTOR_DICT, key, 1.68)
    with citations.collect() as changed:
        assert get_aerodynamic_shape_factor(key) == 1.68
    assert not changed.cite().snapshots()
