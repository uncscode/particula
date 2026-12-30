"""Check background scavenging and survival independently of nucleation rates."""

import math
from typing import Any

import numpy as np
import particula as par
import pytest
from particula import citations
from particula.dynamics import (
    get_brownian_coagulation_sink,
    get_nucleation_survival_probability,
)

_STATE = {
    "particle_density": 1500.0,
    "temperature": 298.15,
    "pressure": 101325.0,
}


def test_brownian_sink_and_survival() -> None:
    """Reproduce the five #2260 values and the Section 5.1 growth example."""
    background = np.geomspace(10e-9, 1000e-9, 401)
    spectrum = par.particles.get_lognormal_pdf_distribution(
        x_values=background,
        mode=np.array([100e-9]),
        geometric_standard_deviation=np.array([1.6]),
        number_of_particles=np.array([2000e6]),
    )
    probes = np.array([1.5, 2, 3, 6, 10]) * 1e-9
    sink = get_brownian_coagulation_sink(probes, background, spectrum, **_STATE)
    np.testing.assert_allclose(
        sink,
        [1.239e-3, 7.741e-4, 3.964e-4, 1.244e-4, 5.277e-5],
        rtol=1e-3,
        atol=0,
    )
    diameter = np.linspace(1.5e-9, 3e-9, 151)
    loss = get_brownian_coagulation_sink(
        diameter, background, spectrum, **_STATE
    )
    probability = get_nucleation_survival_probability(
        diameter, loss, 2e-9 / 3600
    )
    assert probability == pytest.approx(0.1536, abs=5e-5)


def test_survival_helpers_do_not_publish_internal_kernel_queries() -> None:
    """A sink calculation can fail after the first kernel block succeeds."""
    probes = [1.5e-9, 3e-9]
    background = np.geomspace(1e-8, 1e-6, 257)
    spectrum = np.full_like(background, 1e17)
    with citations.collect() as calls:
        sink = get_brownian_coagulation_sink(
            probes, background, spectrum, **_STATE
        )
        assert 0 < get_nucleation_survival_probability(probes, sink, 1e-9) < 1
        with pytest.raises(ValueError, match="numerical limits"):
            get_brownian_coagulation_sink(
                probes,
                np.r_[background, 1e200],
                np.r_[spectrum, 1e17],
                **_STATE,
            )
        with pytest.raises(ValueError, match="growth_rate"):
            get_nucleation_survival_probability(probes, sink, 0)
    assert not calls.cite().snapshots()


def test_only_background_contributes() -> None:
    """One populated node on a nonuniform grid has a known trapezoid weight."""
    background = np.array([10, 20, 50]) * 1e-9
    spectrum = np.array([0, 1e17, 0])
    radius = np.array([1e-9, 10e-9])
    kernel = np.asarray(
        par.dynamics.get_brownian_kernel_via_system_state(
            particle_radius=radius,
            particle_mass=1500 * 4 / 3 * np.pi * radius**3,
            temperature=298.15,
            pressure=101325.0,
        )
    )
    expected = kernel[0, 1] * 1e17 * 20e-9
    for probes in (2e-9, np.full(257, 2e-9)):
        result = get_brownian_coagulation_sink(
            probes, background, spectrum, **_STATE
        )
        assert result.shape == (np.size(probes),)
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)
    empty = get_brownian_coagulation_sink(
        [2e-9, 1e-9], background, [0, 0, 0], **_STATE
    )
    np.testing.assert_array_equal(empty, [0, 0])


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("probe_diameter", []),
        ("probe_diameter", 0),
        ("probe_diameter", [[1e-9]]),
        ("probe_diameter", np.inf),
        ("background_diameter", [1e-8]),
        ("background_diameter", [1e-8, 1e-8]),
        ("background_diameter", [2e-8, 1e-8]),
        ("number_per_diameter", [-1, 0]),
        ("number_per_diameter", [np.nan, 0]),
        ("number_per_diameter", 1),
        ("number_per_diameter", [1]),
        ("particle_density", -1),
        ("temperature", np.nan),
        ("pressure", 0),
    ],
)
def test_invalid_background_or_probe(key, invalid) -> None:
    """Reject ambiguous shapes and invalid physical inputs."""
    args: dict[str, Any] = dict(
        probe_diameter=1e-9,
        background_diameter=[1e-8, 2e-8],
        number_per_diameter=[0, 0],
        **_STATE,
    )
    args[key] = invalid
    with pytest.raises(ValueError, match=key):
        get_brownian_coagulation_sink(**args)


def test_unrepresentable_brownian_mass() -> None:
    """Reject radii whose cubed values overflow before kernel evaluation."""
    with pytest.raises(ValueError, match="numerical limits"):
        get_brownian_coagulation_sink(1e200, [1e-8, 2e-8], [1, 1], **_STATE)


@pytest.mark.parametrize("exponent", [-2, -1.644, -1, -1 + 1e-12, 0, 1.5])
def test_power_law(exponent: float) -> None:
    """Two endpoints suffice even for the logarithmic limit at m = -1."""
    diameter = np.array([1.5e-9, 6e-9])
    growth = 2e-9 / 3600
    sink = 2e-4 * (diameter / diameter[0]) ** exponent
    power = exponent + 1
    integral = math.expm1(power * math.log(4)) / power if power else math.log(4)
    expected = math.exp(-2e-4 * 1.5e-9 / growth * integral)
    probability = get_nucleation_survival_probability(diameter, sink, growth)
    assert probability == pytest.approx(expected, rel=1e-12, abs=0)


def test_variable_growth_and_zero_endpoints() -> None:
    """Combine a triangle, a constant ratio and a zero interval."""
    grid = np.array([1, 2, 4, 5, 7]) * 1e-9
    sink = np.array([0, 2, 3, 0, 0]) * 1e-3
    growth = np.array([1, 2, 3, 4, 5]) * 1e-12
    for array in (grid, sink, growth):
        array.setflags(write=False)
    probability = get_nucleation_survival_probability(grid, sink, growth)
    assert probability == pytest.approx(math.exp(-3), rel=1e-13)
    slower = get_nucleation_survival_probability(grid, sink, growth / 2)
    assert slower == pytest.approx(probability**2, rel=1e-13)
    assert get_nucleation_survival_probability(grid, 0, growth) == 1


def test_extreme_rates_and_close_limits() -> None:
    """Avoid overflow of the ratio or cancellation in the log interval."""
    survival = get_nucleation_survival_probability
    assert survival([1e-9, 2e-9], 1e300, 1e-300) == 0
    assert survival([1e-310, 2e-310], 1e160, 1e-150) == pytest.approx(
        math.exp(-1), rel=1e-12
    )
    start = 1e-9
    stop = np.nextafter(start, np.inf)
    assert survival([start, stop], 1, stop - start) == pytest.approx(
        math.exp(-1), rel=1e-13
    )


@pytest.mark.parametrize(
    ("diameter", "sink", "growth"),
    [
        ([], 0, 1),
        ([1], 0, 1),
        ([1, 1], 1, 1),
        ([2, 1], 1, 1),
        ([0, 1], 1, 1),
        ([1, np.inf], 1, 1),
        ([[1], [2]], 1, 1),
        ([1, 2], -1, 1),
        ([1, 2], np.nan, 1),
        ([1, 2], [1], 1),
        ([1, 2], [1j, 1j], 1),
        ([1, 2], 0, [1, 0]),
        ([1, 2], 1, -1),
        ([1, 2], 0, np.inf),
        ([1, 2], 1, [[1, 2]]),
        ([1, 2], 1, [1]),
    ],
)
def test_invalid_survival_inputs(diameter, sink, growth) -> None:
    """Validate even when the sink vanishes."""
    with pytest.raises(ValueError):
        get_nucleation_survival_probability(diameter, sink, growth)
