"""Selection controls for accepted CPU optics calculations."""

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from particula import citations, optics
from particula.optics import retrieval, solar
from particula.optics.humidity import subsaturated_growth
from particula.optics.retrieval import EffectiveIndexModel, fit_optical
from particula.optics.tests.retrieval_test import _grid, _observations
from particula.optics.tests.shortwave_test import BLACK, SUN, WAVE, layer
from particula.optics.tests.statistical_optics_test import CONFIG, _sphere


def _uses(run):
    return {
        key
        for snapshot in run.cite().snapshots()
        for key in snapshot.data()["observed"]
        if key.startswith("optics.")
    }


def test_homogeneous_and_reused_outputs():
    """The supplied efficiencies do not reveal how they were obtained."""
    with citations.collect() as single:
        q = optics.get_mie_efficiencies(100e-9, 550e-9, 1.5 + 0.02j)
    assert _uses(single) == {"optics.homogeneous", "optics.efficiencies"}
    with citations.collect() as areas:
        cross = optics.get_cross_sections(q, 100e-9)
    assert _uses(areas) == {"optics.area"}
    with citations.collect() as bulk:
        optics.get_population_optics(cross, q.asymmetry, [1e8])
    assert _uses(bulk) == {"optics.population"}
    with citations.collect() as skipped:
        optics.get_mie_efficiencies([0, 100e-9], 550e-9, [1.5, 1])
    assert not _uses(skipped)


@pytest.mark.parametrize("fraction", [0.0, 0.3, 1.0])
def test_coated_sphere_limits(fraction):
    """Disappearing interfaces dispatch to the homogeneous solver."""
    particles = _sphere(2, fraction)
    expected = optics.population_optics(particles, CONFIG, core_material=0)
    with citations.collect() as run:
        result = optics.population_optics(particles, CONFIG, core_material=0)
    for left, right in zip(result, expected, strict=True):
        np.testing.assert_array_equal(left, right, strict=True)
    coated = fraction == 0.3
    assert _uses(run) == {
        "optics.coated" if coated else "optics.homogeneous",
        "optics.efficiencies",
        "optics.area",
        "optics.population",
    }
    assert ("AdenKerker1951" in run.cite().data()["works"]) == coated


def test_mixed_batch_and_failed_tile():
    """Select both interfaces only if both calculations contribute."""
    with citations.collect() as mixed:
        optics.population_optics(
            _sphere(2, 0.3),
            optics.OpticalConfig(
                [450e-9, 650e-9], species_index=[[1.5] * 3, [1.7, 1.5, 1.5]]
            ),
            core_material=0,
        )
    assert {"optics.homogeneous", "optics.coated"} <= _uses(mixed)
    with citations.collect() as failed:
        with pytest.raises(ValueError, match="core-shell"):
            optics.population_optics(_sphere(100, 0.3), CONFIG, core_material=0)
    assert not _uses(failed)


def test_angular_and_humidity():
    """Supplied multipoles and humidity have independent source scopes."""
    coeff = optics.get_mie_coefficients(1.5, 2.0)
    with citations.collect() as run:
        amplitudes = optics.get_scattering_amplitudes(coeff, [0, 1])
        optics.get_mueller_matrix(*amplitudes)
        optics.get_differential_cross_sections(*amplitudes, 500e-9)
    assert _uses(run) == {
        "optics.angular",
        "optics.mueller",
        "optics.differential",
    }
    with citations.collect() as wet:
        subsaturated_growth(100e-9, 0.5, 0.2, 1e-9)
    assert _uses(wet) == {"optics.growth"}


def test_retrieval_trials_and_unconverged_fit():
    """Only successful optimization selects the fitting implementation."""
    model = EffectiveIndexModel(_grid(550e-9))
    with citations.collect() as forward:
        truth = model.predictions([1.55, 0.04])
    assert _uses(forward) == {
        "optics.homogeneous",
        "optics.efficiencies",
        "optics.population",
    }
    observed = _observations(truth, [(0, 0), (0, 2)])
    for limit, success in ((1, False), (100, True)):
        with citations.collect() as fitting:
            fit = fit_optical(
                model,
                observed,
                bounds=([1.3, 0.005], [1.85, 0.12]),
                starts=[[1.4, 0.012]],
                method="finite_difference",
                max_nfev=limit,
            )
        assert bool(fit.success) == success
        expected = _uses(forward) | {"optics.fit"} if success else set()
        assert _uses(fitting) == expected


def test_supplied_column_and_phase_truncation():
    """Require the extra phase moment before crediting delta-M scaling."""
    with citations.collect() as path:
        optics.get_column_optics([0.01], [100])
    assert _uses(path) == {"optics.beer"}
    for moments, delta in [(1, True), (5, False), (5, True)]:
        with citations.collect() as run:
            optics.solve_shortwave(
                layer(0.3, 0.8, moment_count=moments, g=0.6),
                SUN,
                BLACK,
                streams=2,
                delta_m=delta,
            )
        expected = {"optics.shortwave"}
        if delta and moments == 5:
            expected.add("optics.delta_m")
        assert _uses(run) == expected


DAY = datetime(2024, 6, 21, 12, tzinfo=timezone.utc)


@pytest.mark.parametrize("grid", ["reduced", "full"])
def test_reference_grid_and_spectral_overrides(grid):
    """A user grid retains the full table bounds after profile overrides."""
    with citations.collect() as run:
        solar.earth_reference(0, 0, DAY, [1000, 0], grid=grid)
    assert _uses(run) == {
        f"optics.grid.{grid}",
        "optics.pressure",
        "optics.absorption",
        "optics.tsis",
        "optics.rayleigh",
    }
    with citations.collect() as supplied:
        solar.earth_reference(
            0,
            0,
            DAY,
            [1000, 0],
            WAVE,
            grid=grid,
            pressure_pa=[90000, 101325],
            gas_optical_depth=np.zeros((1, 3)),
        )
    assert _uses(supplied) == {
        "optics.grid.full",
        "optics.tsis",
        "optics.rayleigh",
    }


def test_night_and_cache():
    """Custom gas transmission uses solar weights even at night."""
    night = DAY.replace(hour=0)
    for wave, expected in [(None, False), (WAVE, True)]:
        with citations.collect() as run:
            solar.earth_reference(0, 0, night, [1000, 0], wave)
        assert ("optics.tsis" in _uses(run)) == expected
    with citations.collect() as dark:
        solar.earth_reference(
            0, 0, night, [1000, 0], WAVE, gas_optical_depth=np.zeros((1, 3))
        )
    assert "optics.tsis" not in _uses(dark)
    with citations.collect() as sampled:
        solar.solar_irradiance(WAVE)
    assert _uses(sampled) == {"optics.tsis"}


def test_substituted_tables_and_rejection(monkeypatch):
    """Changing cached fields invalidates only their respective credits."""
    nm, flux = solar._extraterrestrial()
    monkeypatch.setattr(solar, "_extraterrestrial", lambda: (nm, flux * 2))
    data = solar._gas_reference("reduced").copy()
    data["absorption_tau"] = 0.5 * data["absorption_tau"]
    monkeypatch.setattr(solar, "_gas_reference", lambda grid: data)
    with citations.collect() as altered:
        solar.earth_reference(0, 0, DAY, [1000, 0])
    assert _uses(altered) == {
        "optics.grid.reduced",
        "optics.pressure",
        "optics.rayleigh",
    }
    with citations.collect() as failed:
        with pytest.raises(ValueError, match="pressure"):
            solar.earth_reference(0, 0, DAY, [1000, 0], pressure_pa=[1, 0])
    assert not _uses(failed)


def test_independent_layer_and_polarized_methods():
    """A layer closure is separate from propagation and range gating."""
    bulk = optics.population_optics(_sphere(2, 0.3), CONFIG)
    with citations.collect() as layer_run:
        optics.SpectralColumn.from_population(
            CONFIG.wavelength, [1000, 0], bulk
        )
    assert _uses(layer_run) == {"optics.hg"}
    with citations.collect() as polarized:
        optics.solve_polarized_rayleigh(0.2, 30)
    assert _uses(polarized) == {"optics.polarized"}
    with citations.collect() as lidar:
        optics.get_lidar_gate_integral([0.1], [0.01], [0, 10], [[0, 5]])
    assert _uses(lidar) == {"optics.lidar"}


def test_rejection_after_the_first_sphere(monkeypatch):
    """A later failed reduction discards completed sphere calculations."""
    from particula.optics import state

    def reject(*args):
        raise ValueError("failed reduction")

    monkeypatch.setattr(state, "get_population_optics", reject)
    with citations.collect() as run:
        with pytest.raises(ValueError, match="failed reduction"):
            optics.population_optics(_sphere(2, 0.3), CONFIG)
    assert not _uses(run)


def test_below_sea_level_pressure_contributes_to_absorption():
    """Pressure overrides do not replace the gas extrapolation slope."""
    for bottom in [0, -100]:
        with citations.collect() as run:
            solar.earth_reference(
                0, 0, DAY, [1000, bottom], pressure_pa=[90000, 101325]
            )
        assert ("optics.pressure" in _uses(run)) == (bottom < 0)


@pytest.mark.parametrize("matched", [True, False])
def test_fit_retains_only_cached_best_forward(monkeypatch, matched):
    """Trial and selected solutions take different sphere branches."""
    model = EffectiveIndexModel(_grid(550e-9))
    contrast, clear = np.array([1.5, 0.01]), np.array([1.0, 0.0])
    initial, best = (contrast, clear) if matched else (clear, contrast)
    observed = _observations(model.predictions(contrast), [(0, 0), (0, 2)])

    def optimize(residual, start, **kwargs):
        residual(start)
        residual(best)
        return SimpleNamespace(
            x=best, success=True, cost=0, jac=np.eye(2), active_mask=np.zeros(2)
        )

    monkeypatch.setattr(retrieval, "least_squares", optimize)
    with citations.collect() as run:
        fit = fit_optical(
            model,
            observed,
            bounds=([1.0, 0.0], [1.85, 0.12]),
            starts=[initial],
            method="finite_difference",
        )
    assert fit.forward_evaluations == 2
    expected = {"optics.fit", "optics.population"}
    if not matched:
        expected.update(("optics.homogeneous", "optics.efficiencies"))
    assert _uses(run) == expected


def test_custom_grid_keeps_bounds_after_weight_change(monkeypatch):
    """The reported band edges are independent of the gas weights."""
    wave = [940e-9]
    args = (0, 0, DAY, [120000, 0], wave)
    reference = solar.earth_reference(*args)
    data = solar._gas_reference("full").copy()
    same_band = np.all(data["band_bounds_m"] == reference.band_bounds_m, axis=1)
    data["weight_m"] = data["weight_m"].copy()
    data["weight_m"][np.flatnonzero(same_band)[0]] *= 2
    monkeypatch.setattr(solar, "_gas_reference", lambda grid: data)
    with citations.collect() as run:
        changed = solar.earth_reference(*args)
    np.testing.assert_array_equal(
        changed.band_bounds_m, reference.band_bounds_m
    )
    assert not np.allclose(
        changed.column.optical_depth, reference.column.optical_depth
    )
    assert "optics.grid.full" in _uses(run)
    assert "optics.absorption" not in _uses(run)


def test_dark_single_node_band():
    """Normalizing one weight cancels solar irradiance at night."""
    for hour, wave, credit in [
        (0, [550e-9], False),
        (0, [550e-9, 940e-9], True),
        (12, [550e-9], True),
    ]:
        with citations.collect() as run:
            solar.earth_reference(0, 0, DAY.replace(hour=hour), [1000, 0], wave)
        assert ("optics.tsis" in _uses(run)) == credit


def test_empty_reductions():
    """Removing an empty axis produces zeros without a particle sum."""
    from particula.particles.tests.statistical_particle_data_test import (
        _make_resolved_population,
    )

    empty = _make_resolved_population(np.empty((1, 0, 3)), [[]], [[]], [1.0])
    for core in (None, 0):
        with citations.collect() as run:
            bulk = optics.population_optics(empty, CONFIG, core_material=core)
        np.testing.assert_array_equal(bulk.extinction, np.zeros((1, 2)))
        assert not _uses(run)
    zero = np.empty((0, 2))
    with citations.collect() as direct:
        optics.get_population_optics(
            optics.OpticalCrossSections(*([zero] * 5)),
            zero,
            zero,
            particle_axis=0,
        )
    assert not _uses(direct)


def test_zero_multipoles():
    """Exclude a skipped series, including a fully padded input."""
    for coeff in (
        optics.get_mie_coefficients(1.0, 2.0),
        optics.get_mie_coefficients(1.5, 0.0),
        optics.MieCoefficients(np.zeros(2), np.zeros(2), np.array(0)),
    ):
        with citations.collect() as run:
            optics.get_scattering_amplitudes(coeff, [0, 1])
        assert not _uses(run)


def test_nonfinite_forward():
    """Overflow preserves the original diagnostic without method credit."""
    model = EffectiveIndexModel(retrieval.OpticalGrid([1.0], [1e308], [1.0]))
    with np.errstate(over="ignore"), citations.collect() as run:
        result = model.predictions([1.5, 0.02])
    assert np.isinf(result).all()
    assert not _uses(run)


def test_prescribed_growth_and_rejected_mixture():
    """A measured diameter ratio bypasses the equilibrium growth model."""
    grid = _grid(550e-9)
    for option in ({"kappa": 0.2}, {"growth_factor": 1.1}):
        model = EffectiveIndexModel(grid, relative_humidity=0.5, **option)
        with citations.collect() as run:
            model.predictions([1.5, 0.02])
        assert ("optics.growth" in _uses(run)) == ("kappa" in option)
    with citations.collect() as failed:
        with pytest.raises(ValueError, match="split occupied bins"):
            retrieval.MixingStateModel(
                grid,
                volume_fractions=[0.5, 0.5],
                species_index=[1.4, 1.6],
                species_kappa=[0.2, 0.5],
                relative_humidity=0.5,
                dry_boundary=1.0,
            )
    assert not _uses(failed)


@pytest.mark.parametrize("free", [False, True])
def test_profile_forward_methods(free):
    """Only a profile with nuisance parameters invokes the optimizer."""
    grid = _grid(550e-9)
    if free:
        model = EffectiveIndexModel(grid)
        point = [1.55, 0.04]
        bounds = ([1.3, 0.005], [1.85, 0.12])
        coordinates = [0.01, 0.04, 0.08]
    else:
        model = retrieval.MixingStateModel(
            grid,
            volume_fractions=[0.5, 0.5],
            species_index=[1.4, 1.6],
            species_kappa=[0.2, 0.5],
            relative_humidity=0.5,
        )
        point = [0.5]
        bounds = ([0.0], [1.0])
        coordinates = [0.2, 0.5, 0.8]
    with citations.collect() as forward:
        truth = model.predictions(point)
    observed = _observations(truth, [(0, 0), (0, 2)])
    fit = fit_optical(
        model,
        observed,
        bounds=bounds,
        starts=[point],
        method="finite_difference",
    )
    with citations.collect() as run:
        _, costs, _ = retrieval.profile_optical(
            model,
            observed,
            fit,
            model.parameters[-1],
            coordinates,
            bounds=bounds,
            method="finite_difference",
        )
    assert costs[1] == pytest.approx(0)
    assert _uses(run) == _uses(forward) | ({"optics.fit"} if free else set())


def test_profile_excludes_final_jacobian_probe(monkeypatch):
    """At zero humidity every selected index matches the medium."""
    model = EffectiveIndexModel(_grid(550e-9), relative_humidity=0.0)
    fit = SimpleNamespace(parameters=np.array([1.5, 0.0, 0.2]), chi_square=0)
    observed = _observations(np.zeros((1, 3)), [(0, 0)])

    def optimize(residual, start, **kwargs):
        best = np.array([1.0, 0.0])
        assert residual(start)[0] > 0
        assert residual(best)[0] == 0
        assert residual(best + [1e-5, 0.0])[0] > 0
        return SimpleNamespace(x=best, success=True, cost=0)

    monkeypatch.setattr(retrieval, "least_squares", optimize)
    with citations.collect() as run:
        retrieval.profile_optical(
            model,
            observed,
            fit,
            "kappa",
            [0.1, 0.3],
            bounds=([1.0, 0.0, 0.0], [1.8, 0.1, 1.0]),
            method="finite_difference",
        )
    assert _uses(run) == {"optics.fit", "optics.growth", "optics.population"}


def test_profile_rolls_back_earlier_optima(monkeypatch):
    """A later failed solve rejects all earlier grid points."""
    model = EffectiveIndexModel(_grid(550e-9))
    point = np.array([1.55, 0.04])
    observed = _observations(model.predictions(point), [(0, 0), (0, 2)])
    success = iter([True, False])

    def optimize(residual, start, **kwargs):
        residual(start)
        return SimpleNamespace(x=start, success=next(success), cost=0)

    monkeypatch.setattr(retrieval, "least_squares", optimize)
    with citations.collect() as run:
        with pytest.raises(RuntimeError, match="nuisance optimization failed"):
            retrieval.profile_optical(
                model,
                observed,
                SimpleNamespace(parameters=point),
                "k",
                [0.01, 0.04],
                bounds=([1.3, 0.005], [1.85, 0.12]),
                method="finite_difference",
            )
    assert not _uses(run)


@pytest.mark.parametrize(
    "group, channel, loss, uses_mie",
    [
        (0, 0, 0.0, False),
        (1, 0, 0.0, True),
        (1, 1, 0.0, True),
        (1, 2, 0.0, False),
        (1, 2, 0.01, True),
    ],
)
def test_retrieval_observed_groups(group, channel, loss, uses_mie):
    """Exclude matched groups and exact zeros for lossless absorption."""
    model = retrieval.MixingStateModel(
        _grid([450e-9, 550e-9]),
        volume_fractions=[0.5, 0.5],
        species_index=[[1.0, 1.0], [1.4 + 1j * loss, 1.6]],
        species_kappa=[0.2, 0.5],
        relative_humidity=0.0,
    )
    with citations.collect() as direct:
        bulk = model.predictions([0.5])
    mie = {"optics.homogeneous", "optics.efficiencies"}
    assert _uses(direct) == {"optics.population"} | mie
    observed = _observations(bulk, [(group, channel)])
    bounds = ([0.0], [1.0])
    with citations.collect() as fitting:
        fit = fit_optical(
            model,
            observed,
            bounds=bounds,
            starts=[[0.5]],
            method="finite_difference",
        )
    assert fit.success
    np.testing.assert_array_equal(fit.predictions, observed.values)
    with citations.collect() as profile:
        _, costs, _ = retrieval.profile_optical(
            model,
            observed,
            fit,
            "internal_fraction",
            [0.2, 0.5, 0.8],
            bounds=bounds,
            method="finite_difference",
        )
    if not uses_mie:
        np.testing.assert_array_equal(fit.predictions, [0.0])
        np.testing.assert_array_equal(fit.sensitivity, [[0.0]])
        np.testing.assert_array_equal(costs, np.zeros(3))
    expected = {"optics.population"} | (mie if uses_mie else set())
    assert _uses(fitting) == expected | {"optics.fit"}
    assert _uses(profile) == expected


def test_zero_density_prediction():
    """Zero-weight populations do not use particle growth or scattering."""
    grid = retrieval.OpticalGrid([100e-9], [0.0], [550e-9])
    model = EffectiveIndexModel(grid, relative_humidity=0.5, kappa=0.2)
    with citations.collect() as run:
        bulk = model.predictions([1.5, 0.02])
    np.testing.assert_array_equal(bulk, np.zeros((1, 3)))
    assert _uses(run) == {"optics.population"}


@pytest.mark.parametrize("density", [0.0, 1e9])
def test_mixing_growth_at_construction(density):
    """Only occupied grids need the precomputed wet endpoints."""
    grid = retrieval.OpticalGrid([100e-9], [density], [550e-9])
    with citations.collect() as setup:
        model = retrieval.MixingStateModel(
            grid,
            volume_fractions=[0.5, 0.5],
            species_index=[1.4, 1.6],
            species_kappa=[0.2, 0.5],
            relative_humidity=0.5,
        )
    assert _uses(setup) == ({"optics.growth"} if density else set())
    with citations.collect() as run:
        model.predictions([0.5])
    assert "optics.growth" not in _uses(run)


def test_unobserved_growth_in_retrieval():
    """The detector ignores the only group containing wet particles."""
    grid = retrieval.OpticalGrid([100e-9], [[0.0], [1e9]], [450e-9, 550e-9])
    model = EffectiveIndexModel(grid, relative_humidity=0.5, kappa=0.2)
    with citations.collect() as direct:
        bulk = model.predictions([1.5, 0.02])
    assert "optics.growth" in _uses(direct)
    observed = _observations(bulk, [(0, 0)])
    bounds = ([1.3, 0.005], [1.85, 0.12])
    with citations.collect() as run:
        fit = fit_optical(
            model,
            observed,
            bounds=bounds,
            starts=[[1.5, 0.02]],
            method="finite_difference",
        )
        assert fit.success
        retrieval.profile_optical(
            model,
            observed,
            fit,
            "k",
            [0.01, 0.02, 0.03],
            bounds=bounds,
            method="finite_difference",
        )
    assert _uses(run) == {"optics.fit", "optics.population"}
