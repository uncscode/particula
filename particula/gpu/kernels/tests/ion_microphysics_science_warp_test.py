"""Deterministic ion transport and inventory checks on the Warp CPU device."""

from typing import no_type_check

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from particula.util.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRIC_PERMITTIVITY,
    ELEMENTARY_CHARGE_VALUE,
)

wp = pytest.importorskip("warp")

from particula.gpu.dynamics.ion_attachment import (  # noqa: E402
    classify_ion_particle_wp,
    ion_collision_rate_wp,
)
from particula.gpu.dynamics.mobility_attachment import (  # noqa: E402
    mobility_attachment_wp,
)
from particula.gpu.kernels.ion_cleanup import (  # noqa: E402
    is_neutral_ion_product,
    remove_neutral_ion_products,
)
from particula.gpu.kernels.ion_coagulation import (  # noqa: E402
    cache_attachment_rates,
    cache_mobility_rates,
    classify_ions,
)
from particula.gpu.kernels.ion_condensation import (  # noqa: E402
    exclude_ion_candidates,
)
from particula.gpu.kernels.ion_source import inject_ion_pairs  # noqa: E402


def _device_array(values, dtype=wp.float64):
    return wp.array(values, dtype=dtype, device="cpu")


def _device_zeros(shape, dtype=wp.float64):
    return wp.zeros(shape, dtype=dtype, device="cpu")


@pytest.fixture
def polarity_table():
    """Use known distinct rates in both polarity rows at charge +1."""
    tables = np.zeros((2, 201, 28))
    tables[:, :, 0] = -18
    tables[:, :, 24:] = [-8.0, 1.0, 2e-9, 2e-7]
    tables[0, 101, 0] = -11
    tables[1, 101, 0] = -13
    return _device_array(tables)


@no_type_check
@wp.kernel
def _probe_ballistic_attachment(
    charges: wp.array(dtype=wp.float64),
    radius: wp.float64,
    particle_mass: wp.float64,
    ion_mass: wp.float64,
    ion_radius: wp.float64,
    rates: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    rates[i] = mobility_attachment_wp(
        radius,
        particle_mass,
        charges[i],
        wp.float64(265.0),
        wp.float64(1e-8),
        ion_mass,
        wp.float64(1.4e-4),
        wp.float64(1.0),
        ion_radius,
    )


def test_ballistic_attachment_coulomb_factors():
    """Check geometric sweeping with attraction and a repulsive barrier."""
    radius, ion_radius, temperature = 1.5e-7, 0.25e-9, 265.0
    rates = _device_zeros(3)
    wp.launch(
        _probe_ballistic_attachment,
        dim=3,
        inputs=[
            _device_array([-1, 0, 1]),
            wp.float64(radius),
            wp.float64(1.4e-17),
            wp.float64(2e-25),
            wp.float64(ion_radius),
            rates,
        ],
        device="cpu",
    )
    # A Maxwellian incident flux gives 1+x from Coulomb focusing and
    # exp(-x) for a repulsive barrier. The reduced-mass speed uses both
    # masses. Corrections at this pressure are below 5e-8 of the limit.
    contact = radius + ion_radius
    thermal_energy = BOLTZMANN_CONSTANT * temperature
    speed = np.sqrt(8 * thermal_energy * (1 / 1.4e-17 + 1 / 2e-25) / np.pi)
    x = ELEMENTARY_CHARGE_VALUE**2 / (
        4 * np.pi * ELECTRIC_PERMITTIVITY * contact * thermal_energy
    )
    expected = np.pi * contact**2 * speed * np.array([1 + x, 1, np.exp(-x)])
    assert_allclose(rates.numpy(), expected, rtol=5e-8, atol=0)


@no_type_check
@wp.kernel
def _probe_classification(
    masses: wp.array3d(dtype=wp.float64),
    charge: wp.array2d(dtype=wp.float64),
    positive_mass: wp.float64,
    negative_mass: wp.float64,
    result: wp.array(dtype=wp.int32),
):
    slot = wp.tid()
    result[slot] = classify_ion_particle_wp(
        masses, charge, 0, slot, 2, 0, positive_mass, negative_mass
    )


def test_classification_uses_monomer_mass_charge_and_permuted_lanes():
    """A neutral ion product and a neutralized aerosol have distinct fates."""
    masses = _device_array(
        [
            [
                [1e-25, 0, 0],
                [1e-25, 0, 2e-25],
                [1e-25, 4e-26, 2e-25],
                [1e-25, 0, 2e-25],
                [2e-25, 0, 0],
                [0, 0, 2e-25],
            ]
        ]
    )
    charge = _device_array([[-1, 0, 0, -1, -1, 1]])
    result = _device_zeros(6, wp.int32)
    wp.launch(
        _probe_classification,
        dim=6,
        inputs=[masses, charge, wp.float64(2e-25), wp.float64(1e-25), result],
        device="cpu",
    )
    assert_array_equal(result.numpy(), [-1, 2, 0, 3, 3, 1])


@no_type_check
@wp.kernel
def _probe_pair_order(
    first: wp.array(dtype=wp.int32),
    second: wp.array(dtype=wp.int32),
    first_charge: wp.array(dtype=wp.float64),
    second_charge: wp.array(dtype=wp.float64),
    tables: wp.array3d(dtype=wp.float64),
    result: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    result[i] = ion_collision_rate_wp(
        first[i],
        second[i],
        wp.float64(1e-8),
        wp.float64(1e-8),
        first_charge[i],
        second_charge[i],
        wp.float64(1.7e-12),
        0,
        tables,
    )


def test_aerosol_attachment_uses_ion_polarity_in_both_pair_orders(
    polarity_table,
):
    """A positive aerosol sees different rates for positive and negative ions."""
    result = _device_zeros(4)
    wp.launch(
        _probe_pair_order,
        dim=4,
        inputs=[
            _device_array([0, -1, 0, 1], wp.int32),
            _device_array([-1, 0, 1, 0], wp.int32),
            _device_array([1, -1, 1, 1]),
            _device_array([-1, 1, 1, 1]),
            polarity_table,
            result,
        ],
        device="cpu",
    )
    assert_allclose(
        result.numpy(), [1e-11, 1e-11, 1e-13, 1e-13], rtol=1e-14, atol=0
    )


def test_box_classification_refreshes_presence_for_each_polarity():
    """Only live ions set the per-box polarity flags used in collisions."""
    masses = _device_array(
        [
            [[0, 1e-25, 0], [0, 0, 1e-22], [0, 0, 0]],
            [[2e-25, 0, 0], [2e-25, 1e-25, 0], [0, 0, 0]],
        ]
    )
    kinds = _device_zeros((2, 3), wp.int32)
    presence = _device_array([[1, 1], [1, 1]], wp.int32)
    failure = _device_zeros(1, wp.int32)
    wp.launch(
        classify_ions,
        dim=2,
        inputs=[
            masses,
            _device_array([[1, 1, 0], [1, 1, 0]]),
            _device_array([[-1, 0, 0], [1, 0, 0]]),
            _device_array([298.15, 298.15]),
            _device_array([101325, 101325]),
            0,
            1,
            wp.float64(2e-25),
            wp.float64(1e-25),
            kinds,
            presence,
            failure,
            0,
        ],
        device="cpu",
    )
    assert_array_equal(failure.numpy(), [0])
    assert_array_equal(kinds.numpy(), [[-1, 0, 2], [1, 2, 2]])
    assert_array_equal(presence.numpy(), [[1, 0], [0, 1]])


@pytest.mark.parametrize("model", [0, 1])
@pytest.mark.parametrize(
    ("counts", "status"), [([1.0, 1.0], 0), ([0.5, 1.0], 7), ([1.0, 0.25], 7)]
)
def test_attachment_rejects_fractional_ion_or_aerosol(counts, status, model):
    """Explicit attachment requires one physical particle per active slot."""
    masses = _device_array([[[0, 1e-25, 0], [0, 0, 1e-22]]])
    population = _device_array([counts])
    charges = _device_array([[-1, 2]])
    failure = _device_zeros(1, wp.int32)
    wp.launch(
        classify_ions,
        dim=1,
        inputs=[
            masses,
            population,
            charges,
            _device_array([298.15]),
            _device_array([101325]),
            0,
            1,
            wp.float64(2e-25),
            wp.float64(1e-25),
            _device_zeros((1, 2), wp.int32),
            _device_zeros((1, 2), wp.int32),
            failure,
            model,
        ],
        device="cpu",
    )
    assert_array_equal(failure.numpy(), [status])
    assert_array_equal(population.numpy(), [counts])
    assert_array_equal(charges.numpy(), [[-1, 2]])
    assert_array_equal(masses.numpy(), [[[0, 1e-25, 0], [0, 0, 1e-22]]])


def test_lf_cache_only_populates_present_polarities_for_aerosols(
    polarity_table,
):
    """An absent sign has zero propensity even with a positive table value."""
    rates = _device_array(np.full((2, 2, 2), 9e-12))
    failure = _device_zeros(1, wp.int32)
    wp.launch(
        cache_attachment_rates,
        dim=(2, 2, 2),
        inputs=[
            _device_array([[0, -1], [0, 1]], wp.int32),
            _device_array([[1, 0], [0, 1]], wp.int32),
            _device_array([[1e-8, 2.5e-10], [1e-8, 2.5e-10]]),
            _device_array([[1, -1], [1, 1]]),
            0,
            polarity_table,
            rates,
            failure,
        ],
        device="cpu",
    )
    assert_array_equal(failure.numpy(), [0])
    assert_allclose(
        rates.numpy(),
        [[[1e-11, 0], [0, 0]], [[0, 1e-13], [0, 0]]],
        rtol=1e-14,
        atol=0,
    )


def test_mobility_cache_uses_local_pressure_temperature_and_each_ion_mobility():
    """Each box has its own neutral continuum rate in m³/s."""
    radius, ion_radius = 20e-6, 0.25e-9
    pressure = np.array([1.5e6, 3e6])
    temperature = np.array([270.0, 320.0])
    mobility_at_reference = np.array([2.0e-4, 0.9e-4])
    rates = _device_zeros((2, 1, 2))
    failure = _device_zeros(1, wp.int32)
    wp.launch(
        cache_mobility_rates,
        dim=(2, 1, 2),
        inputs=[
            _device_array([[0], [0]], wp.int32),
            _device_array([[1, 1], [1, 1]], wp.int32),
            _device_array([[radius], [radius]]),
            _device_zeros((2, 1)),
            _device_array([[[0, 0, 3.35e-11]], [[0, 0, 3.35e-11]]]),
            _device_array(temperature),
            _device_array(pressure),
            wp.float64(2e-25),
            wp.float64(1e-25),
            wp.float64(mobility_at_reference[1]),
            wp.float64(mobility_at_reference[0]),
            wp.float64(ion_radius),
            rates,
            failure,
        ],
        device="cpu",
    )
    # For these large collectors Kn_D < 1e-4, and collector diffusion
    # contributes <0.002%. Use Smoluchowski's 4π(R+r)D and Einstein's
    # D=kTZ/e with Z ∝ sqrt(T)/P for each singly charged ion.
    correction = (temperature / 298.15) ** 0.5 * 101325 / pressure
    diffusion = (
        BOLTZMANN_CONSTANT
        / ELEMENTARY_CHARGE_VALUE
        * (temperature * correction)[:, None]
        * mobility_at_reference
    )
    expected = 4 * np.pi * (radius + ion_radius) * diffusion
    assert_array_equal(failure.numpy(), [0])
    assert_allclose(rates.numpy()[:, 0], expected, rtol=8e-4, atol=0)


@no_type_check
@wp.kernel
def _probe_neutral_product(
    masses: wp.array3d(dtype=wp.float64),
    counts: wp.array2d(dtype=wp.float64),
    charges: wp.array2d(dtype=wp.float64),
    result: wp.array(dtype=wp.bool),
):
    slot = wp.tid()
    result[slot] = is_neutral_ion_product(
        masses, counts, charges, 2, 0, 0, slot
    )


def test_neutral_product_requires_an_extensive_unit_count():
    """Only a single neutral two-ion product belongs in the export ledger."""
    pair = [1e-25, 0, 2e-25]
    masses = _device_array([[pair, pair, pair, [1e-25, 1e-27, 2e-25]]])
    result = _device_zeros(4, wp.bool)
    wp.launch(
        _probe_neutral_product,
        dim=4,
        inputs=[
            masses,
            _device_array([[1, 2, 1, 1]]),
            _device_array([[0, 0, 1, 0]]),
            result,
        ],
        device="cpu",
    )
    assert_array_equal(result.numpy(), [True, False, False, False])


def test_cleanup_adds_mass_and_number_to_each_box_ledger():
    """A box reaching its cleanup phase transfers both ion inventories."""
    original = np.array([[[1e-25, 0, 2e-25]], [[3e-25, 0, 5e-25]]])
    old_export = np.array([[4e-25, 0, 8e-25], [6e-25, 0, 9e-25]])
    masses = _device_array(original)
    counts = _device_array([[1], [1]])
    ledger = _device_array(old_export)
    particles = _device_array([4, 5], wp.int64)
    phase = _device_array([0, 1], wp.int64)
    failure = _device_zeros(1, wp.int32)
    wp.launch(
        remove_neutral_ion_products,
        dim=2,
        inputs=[
            masses,
            counts,
            _device_zeros((2, 1)),
            2,
            0,
            ledger,
            particles,
            failure,
            wp.int64(2),
            phase,
        ],
        device="cpu",
    )
    assert_array_equal(failure.numpy(), [0])
    assert_array_equal(phase.numpy(), [1, 0])
    assert_array_equal(particles.numpy(), [4, 6])
    assert_array_equal(counts.numpy(), [[1], [0]])
    assert_array_equal(masses.numpy()[0], original[0])
    assert_array_equal(masses.numpy()[1], 0)
    assert_allclose(
        masses.numpy().sum(axis=1) + ledger.numpy(),
        original.sum(axis=1) + old_export,
        rtol=1e-14,
        atol=0,
    )


def test_vapor_filter_preserves_signed_exchange_of_neutralized_aerosol():
    """Ion-only particles exchange no vapor, while aerosols can evaporate."""
    masses = _device_array(
        [[[1e-25, 0, 0, 2e-25], [1e-25, 0, 3e-23, 2e-25], [0, 0, 0, 0]]]
    )
    signed = np.array([[[1e-26, -3e-26], [-1e-24, 4e-24], [0.0, 0.0]]])
    candidate = _device_array(signed)
    wp.launch(
        exclude_ion_candidates,
        dim=(1, 3),
        inputs=[candidate, masses, 3, 0],
        device="cpu",
    )
    assert_array_equal(candidate.numpy()[0, 0], [0, 0])
    assert_array_equal(candidate.numpy()[0, 1], signed[0, 1])
    assert_array_equal(candidate.numpy().sum(axis=1), signed[:, 1, :])


@no_type_check
@wp.kernel
def _sample_reference_pairs(
    initial_rng: wp.array(dtype=wp.uint32),
    exposure: wp.array(dtype=wp.float32),
    pairs: wp.array(dtype=wp.int64),
):
    box = wp.tid()
    state = initial_rng[box]
    pairs[box] = wp.int64(wp.poisson(state, exposure[box]))


@pytest.mark.parametrize("rate, dt", [(0, 0.375), (1e7, 0)])
def test_zero_exposure_preserves_ion_ledger_and_streams(rate, dt):
    """A zero source cannot draw or overwrite a previously occupied slot."""
    masses = _device_array([[[0, 1e-25], [0, 0], [0, 0]]])
    counts = _device_array([[1, 0, 0]])
    charge = _device_array([[-1, 0, 0]])
    rng = _device_array([19], wp.uint32)
    ledger = _device_array([4], wp.int64)
    failure = _device_zeros(1, wp.int32)
    fields = (masses, counts, charge, rng, ledger, failure)
    before = [field.numpy().tobytes() for field in fields]
    wp.launch(
        inject_ion_pairs,
        dim=1,
        inputs=[
            masses,
            counts,
            charge,
            _device_array([2e-6]),
            wp.float64(rate),
            wp.float64(dt),
            0,
            1,
            wp.float64(2e-25),
            wp.float64(1e-25),
            rng,
            ledger,
            failure,
        ],
        device="cpu",
    )
    assert [field.numpy().tobytes() for field in fields] == before


def test_injection_uses_box_exposure_and_adds_a_charge_balanced_inventory():
    """Use a fixed random stream and analytic pair exposure in two boxes."""
    volumes = [2e-6, 4e-6]  # m³
    # 10^7 pairs m^-3 s^-1 × 0.375 s × box volume.
    expected_counts = _device_zeros(2, wp.int64)
    seed = [19, 19]
    wp.launch(
        _sample_reference_pairs,
        dim=2,
        inputs=[
            _device_array(seed, wp.uint32),
            _device_array([7.5, 15.0], wp.float32),
            expected_counts,
        ],
        device="cpu",
    )
    expected = expected_counts.numpy()
    assert expected[0] > 0 and expected[0] != expected[1]
    assert np.max(expected) < 32

    initial_masses = np.zeros((2, 65, 3))
    initial_masses[:, 0, 1] = [4e-22, 8e-22]
    initial_counts = np.zeros((2, 65))
    initial_counts[:, 0] = 1
    initial_charge = initial_counts.copy()
    masses = _device_array(initial_masses)
    counts = _device_array(initial_counts)
    charge = _device_array(initial_charge)
    ledger = _device_array([4, 9], wp.int64)
    failure = _device_zeros(1, wp.int32)
    wp.launch(
        inject_ion_pairs,
        dim=2,
        inputs=[
            masses,
            counts,
            charge,
            _device_array(volumes),
            wp.float64(1e7),
            wp.float64(0.375),
            2,
            0,
            wp.float64(2e-25),
            wp.float64(1e-25),
            _device_array(seed, wp.uint32),
            ledger,
            failure,
        ],
        device="cpu",
    )
    assert_array_equal(failure.numpy(), [0])
    assert_array_equal(ledger.numpy(), [4, 9] + expected)
    assert_array_equal(counts.numpy().sum(axis=1), 1 + 2 * expected)
    assert_array_equal(charge.numpy().sum(axis=1), [1, 1])
    assert_array_equal(masses.numpy()[:, 0], initial_masses[:, 0])
    assert_allclose(
        masses.numpy()[:, 1:].sum(axis=1),
        expected[:, None] * [1e-25, 0, 2e-25],
        rtol=1e-14,
        atol=0,
    )
