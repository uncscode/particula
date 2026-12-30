"""Selection controls for particle distributions and statistical populations."""

import numpy as np
import pytest
from particula import citations, particles
from particula.particles.properties import number_spectrum
from particula.particles.statistical_archive import (
    _pack_statistical_state,
    load_statistical_particles,
    save_statistical_particles,
)
from particula.particles.statistical_exchange import StatisticalExchange
from particula.particles.tests.statistical_particle_data_test import (
    _fit_test_population,
    _make_mixture_fixture,
    _make_singleton_fixture,
)


def _observed(run):
    """Read the directly selected leaves, independent of bibliography edits."""
    return set(run.cite().snapshots()[0].data()["observed"])


def test_fit_restore_and_redraw(tmp_path):
    """Only compression ranks masses. Restore never replays the fit."""
    source = _make_mixture_fixture()
    reference = _fit_test_population(source, capacity=8, attempts=0)
    with citations.collect() as fit:
        population = _fit_test_population(source, capacity=8, attempts=0)
    assert _observed(fit) == {"particle.statistical.fit.compressed"}
    assert {"SciPyRankdata", "RiemerWest2013Mixing"} <= set(
        fit.cite().data()["works"]
    )

    with citations.collect() as read:
        path = tmp_path / "population.npz"
        save_statistical_particles(path, population)
        restored = load_statistical_particles(path)
        restored.get_distributions(0, [0, 1], [0, 1])
    assert read.cite().snapshots() == ()
    header, arrays = _pack_statistical_state(reference)
    for data in (population, restored):
        saved_header, saved = _pack_statistical_state(data)
        assert saved_header == header
        assert saved.keys() == arrays.keys()
        for key, values in saved.items():
            np.testing.assert_array_equal(values, arrays[key], strict=True)

    with citations.collect() as draw:
        sample = restored.materialize(0, seed=23)
    np.testing.assert_array_equal(
        sample.masses, reference.materialize(0, seed=23).masses
    )
    assert _observed(draw) == {"particle.statistical.redraw.balanced"}
    assert "SciPyRankdata" not in draw.cite().data()["works"]
    assert "RiemerWest2013Mixing" in draw.cite().data()["works"]


def test_late_fit_failure_discards_earlier_box():
    """A feasible first box cannot qualify a rejected two-box fit."""
    source = _make_mixture_fixture()
    for field in ("masses", "population", "volume", "charge"):
        setattr(source, field, np.repeat(getattr(source, field), 2, axis=0))
    source.population[1, 0] = 2
    with citations.collect() as failed:
        with pytest.raises(ValueError, match="equal source weights"):
            _fit_test_population(source, capacity=8, attempts=0)
    assert failed.cite().snapshots() == ()


def test_exchange_and_shape_draw_do_not_fit():
    """Preserve physical counts across unequal volumes and distinct draws."""
    exchange = StatisticalExchange(((0, 1, 0.2),))
    with citations.collect() as exact:
        data = _fit_test_population(_make_singleton_fixture(), capacity=2)
        data.materialize(0, seed=4)
        exchange.apply(data, 0)
        StatisticalExchange(((1, 0, 0.5),)).apply(data.copy(), 1)
        with pytest.raises(ValueError, match="overdraw"):
            exchange.apply(data, 6)
    assert exact.cite().snapshots() == ()
    with citations.collect() as moved:
        exchange.apply(data, 1)
    np.testing.assert_allclose(data.number_density, [3 / 0.5, 0.75 / 2])
    assert _observed(moved) == {"particle.statistical.exchange.network"}
    assert "MIT2011MarkovMatrices" in moved.cite().data()["works"]
    with citations.collect() as shape:
        data.materialize(1, seed=4)
    assert _observed(shape) == {"particle.statistical.shape_draw"}
    assert "RiemerWest2013Mixing" not in shape.cite().data()["works"]


def test_parcel_transfer_requires_motion():
    """Transporting a previous fit earns no new calibration credit."""
    parcel = _fit_test_population(
        _make_mixture_fixture(), capacity=8, attempts=0
    )
    with citations.collect() as idle:
        session = particles.StatisticalParticleTransport.from_populations(
            parcel, parcel.copy()
        )
        session.exchange(0, 0)
    assert idle.cite().snapshots() == ()
    with citations.collect() as moved:
        session.exchange(0, 0.25)
    assert _observed(moved) == {"particle.statistical.exchange.parcel"}
    assert session.get_inventory(1)["number"] == 120


@pytest.mark.parametrize(
    "kind, leaf", [("continuous_pdf", "pdf"), ("discrete", "pmf")]
)
def test_grid_and_initializer(kind, leaf):
    """Integrating or summing yields the supplied count without fitting."""
    grid = np.geomspace(1e-9, 1e-6, 51)
    mode, width, count = np.array([1e-7]), np.array([1.5]), np.array([4.0])
    generate = getattr(particles, f"get_lognormal_{leaf}_distribution")
    with citations.collect() as direct:
        result = generate(grid, mode, width, count)
    with citations.collect() as built:
        data = particles.create_lognormal_binned_particle_data(
            distribution_type=kind,
            radius_bins=grid,
            mode=mode,
            geometric_standard_deviation=width,
            number_concentration=count,
        )
    np.testing.assert_array_equal(data.population[0], result)
    assert data.number_density[0] == pytest.approx(4)
    for run in (direct, built):
        assert _observed(run) == {f"particle.distribution.lognormal.{leaf}"}
        assert "SciPyLognorm" in run.cite().data()["works"]


def test_sample_support_and_single_float_interval():
    """A deterministic fill at the only representable size skips sampling."""
    args = (np.array([1.0]), np.array([1.5]), np.array([10.0]), 10)
    with citations.collect() as free:
        particles.create_lognormal_resolved_particle_data(
            particle_resolved_count=10
        )
    with citations.collect() as bounded:
        particles.get_lognormal_sample_distribution(*args, upper_bound=1.0)
    with citations.collect() as tail:
        particles.get_lognormal_sample_distribution(
            *args, lower_bound=30, upper_bound=35
        )
    with citations.collect() as fixed:
        particles.get_lognormal_sample_distribution(
            *args, lower_bound=np.nextafter(1.0, 0), upper_bound=1.0
        )
    assert _observed(free) == {"particle.distribution.lognormal.sample"}
    assert _observed(bounded) == {"particle.distribution.lognormal.truncnorm"}
    assert "SciPyTruncnorm" in bounded.cite().data()["works"]
    assert _observed(tail) == {"particle.distribution.lognormal.bounded"}
    assert "SciPyTruncnorm" not in tail.cite().data()["works"]
    assert fixed.cite().snapshots() == ()


def test_spectrum_widths_and_failed_conversions():
    """Distinguish explicit, inferred and linear widths from redistribution."""
    edges = np.array([1.0, 2.0, 4.0, 8.0])
    counts = np.ones(3)
    with citations.collect() as explicit:
        per_decade = particles.get_number_per_decade(counts, edges)
        np.testing.assert_allclose(per_decade, 1 / np.log10(2))
        np.testing.assert_allclose(
            particles.get_bin_number_density(per_decade, edges), counts
        )
    assert _observed(explicit) == {"particle.distribution.per_decade.edges"}
    strategy = particles.get_distribution_conversion_strategy(
        "dn/dlogdp", "pdf"
    )
    with citations.collect() as inferred:
        density = strategy.convert(edges[:-1], counts)
    np.testing.assert_allclose(density, np.log10(3) / edges[:-1])
    assert _observed(inferred) == {
        "particle.distribution.per_decade.centers",
        "particle.distribution.linear_width",
    }
    with citations.collect() as rebinned:
        particles.get_rebinned_number_spectrum(counts, edges, [1, 8])
    assert _observed(rebinned) == {"particle.distribution.rebin"}
    with citations.collect() as rejected:
        with pytest.raises(ValueError, match="positive inferred"):
            strategy.convert(np.array([1.0, 3.0, 5.0]), counts, inverse=True)
    assert rejected.cite().snapshots() == ()
    with citations.collect() as internal:
        raw = number_spectrum.get_number_per_decade(counts, edges)
    np.testing.assert_array_equal(raw, per_decade)
    assert internal.cite().snapshots() == ()


def test_custom_arithmetic_cannot_supply_conversion_evidence():
    """A plain output array does not establish who computed its values."""

    class CustomConcentration:
        def __len__(self):
            return 3

        def __mul__(self, other):
            return np.ones(3)

        def __truediv__(self, other):
            return np.ones(3)

    x = np.array([1.0, 2.0, 4.0])
    custom = CustomConcentration()
    strategy = particles.get_distribution_conversion_strategy(
        "dn/dlogdp", "pdf"
    )
    with citations.collect() as run:
        direct = particles.get_distribution_in_dn(x, custom)
        linear = particles.get_pdf_distribution_in_pmf(
            x_array=x, distribution=custom
        )
        combined = strategy.convert(x, concentration=custom)
    np.testing.assert_array_equal(direct, np.ones(3))
    np.testing.assert_array_equal(linear, np.ones(3))
    np.testing.assert_array_equal(combined, 1 / x)
    assert run.cite().snapshots() == ()
