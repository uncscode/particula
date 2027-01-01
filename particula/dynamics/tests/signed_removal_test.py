"""Signed additive inventory on native and prepared dilution paths."""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from particula import Aerosol, FieldSpec, extension_fields
from particula.dynamics import Dilution, DilutionStrategy
from particula.dynamics.tests.native_dilution_test import snapshots
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData


@pytest.fixture(
    params=[
        None,
        pytest.param("cpu", marks=pytest.mark.warp),
        pytest.param("cuda:0", marks=[pytest.mark.warp, pytest.mark.cuda]),
    ],
    ids=["native", "warp-cpu", "cuda"],
)
def device(request):
    """Leave native coverage available without Warp."""
    if request.param is not None:
        wp = pytest.importorskip("warp")
        if request.param == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("CUDA unavailable")
    return request.param


def _state(counts, labels):
    """Keep the represented counts independent of the sampled air volume."""
    boxes, slots = counts.shape
    aerosol = Aerosol(
        particles=ParticleData(
            np.full((boxes, slots, 2), 1e-18),
            counts.copy(),
            np.zeros_like(counts),
            np.array([1000.0, 1200.0]),
            np.array([0.25, 4.0])[:boxes],
            distribution_type="particle_resolved",
        ),
        gas=GasData(
            ["inert"], np.array([0.1]), np.ones((boxes, 1)), np.array([False])
        ),
        environment=EnvironmentData(
            np.full(boxes, 298.15),
            np.full(boxes, 101325.0),
            np.ones((boxes, 1)),
        ),
    )
    for name, axes, values in (
        ("lab.scalar", ("box", "particle"), labels),
        (
            "lab.vector",
            ("box", "particle", "particle_species"),
            np.stack((-labels, np.abs(labels)), axis=-1),
        ),
    ):
        aerosol.fields.add(
            FieldSpec(name, axes, "1", particle_policy="additive"), values
        )
    return aerosol


def _step(aerosol, device, rate=np.log(2.0)):
    process = Dilution(DilutionStrategy(rate))
    if device is None:
        process.execute(aerosol, 1.0)
        return aerosol
    with process.prepare(aerosol, device=device, time_step=1.0) as prepared:
        prepared.step()
        return prepared.snapshot()


def _net(before, after, labels):
    """Subtract and multiply the binary inputs without float intermediates."""
    with localcontext() as context:
        context.prec = 200
        return float(
            sum(
                (Decimal(a) - Decimal(b)) * Decimal(tag)
                for a, b, tag in zip(before, after, labels, strict=True)
            )
        )


@pytest.mark.parametrize("rate", [np.log(2.0), np.log(3.0)])
@pytest.mark.parametrize(
    ("weights", "tags"),
    [
        (
            np.full((2, 3), 2.0),
            np.array(
                [
                    [2.0**54, 1.0, -(2.0**54)],
                    [2.0**54, -(2.0**54), 1.0],
                ]
            ),
        ),
        # At half-life (1 + x)(1 - x) rounds to 1, hiding -x².
        (
            np.array([[2 * (1 + 2.0**-27), 2.0, 0.5]]),
            np.array([[1 - 2.0**-27, -1.0, 0.0]]),
        ),
    ],
    ids=["permutations", "fractional"],
)
def test_signed_removal(device, rate, weights, tags):
    """Permuted slots and a rounded fractional product retain their nets."""
    aerosol = _state(weights, tags)
    initial = {name: array.copy() for name, array in aerosol.fields.items()}
    result = _step(aerosol, device, rate)
    after = result.particles.population
    np.testing.assert_allclose(after, weights * np.exp(-rate), rtol=1e-15)
    assert_array_equal(result.particles.masses, 1e-18)
    expected = [_net(*row) for row in zip(weights, after, tags, strict=True)]
    positive = np.sum((weights - after) * np.abs(tags), axis=1)
    for name, net in (
        ("lab.scalar", expected),
        (
            "lab.vector",
            np.stack((np.negative(expected), positive), axis=-1),
        ),
    ):
        assert_array_equal(result.fields[name], initial[name])
        ledger = result.fields.inventory_changes(name)
        assert_array_equal(ledger["source"], 0.0)
        np.testing.assert_allclose(ledger["removal"], net, rtol=1e-15, atol=0)


@pytest.mark.parametrize("negative", [2, 8, 9, 10])
def test_mixed_signs_avoid_slot_fractions(device, negative, monkeypatch):
    """Balanced and unbalanced channels need no per-slot rational arithmetic."""

    def unexpected(*_args):
        pytest.fail("unnecessary per-slot fractions for ordinary signed labels")

    monkeypatch.setattr(extension_fields, "_exact_inventory", unexpected)
    counts = np.ones((1, 100_000))
    labels = counts.copy()
    labels.reshape(-1, 20)[:, :negative] = -1
    result = _step(_state(counts, labels), device)
    net = 50_000 - 5_000 * negative
    assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [net]
    )
    assert_array_equal(
        result.fields.inventory_changes("lab.vector")["removal"],
        [[-net, 50_000]],
    )


@pytest.mark.parametrize("vary_labels", [False, True])
def test_nonuniform_mixed_signs_stay_vectorized(monkeypatch, vary_labels):
    """A ten-percent net needs no per-slot Python arithmetic."""

    def unexpected(*_args):
        pytest.fail("unnecessary accurate fallback for a well-resolved net")

    monkeypatch.setattr(extension_fields, "_accurate_removal", unexpected)
    rng = np.random.default_rng(2730)
    counts = rng.uniform(0.5, 1.5, (1, 100_000))
    labels = np.ones_like(counts)
    labels.reshape(-1, 20)[:, :9] = -1
    rate = np.log(2.0)
    if vary_labels:
        labels *= rng.uniform(0.5, 1.5, counts.shape)
        rate = np.log(1.5)
    result = _step(_state(counts, labels), None, rate)
    expected = _net(counts[0], result.particles.population[0], labels[0])
    np.testing.assert_allclose(
        result.fields.inventory_changes("lab.scalar")["removal"],
        [expected],
        rtol=1e-15,
        atol=0,
    )


def test_balanced_fractional_products(device, monkeypatch):
    """Nonuniform pairs cancel to the product residual of the last two slots."""

    def unexpected(*_args):
        pytest.fail("ordinary products can be split exactly")

    monkeypatch.setattr(extension_fields, "_exact_inventory", unexpected)
    rng = np.random.default_rng(2730)
    weights = rng.uniform(0.1, 10, 512)
    tags = rng.uniform(0.1, 1.0, 512)
    order = rng.permutation(1026)
    x = 2.0**-27
    counts = np.r_[weights, weights, 2 * (1 + x), 2.0][order]
    labels = np.r_[tags, -tags, 1 - x, -1.0][order]
    result = _step(_state(counts[None, :], labels[None, :]), device)
    assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [-(x * x)]
    )


@pytest.mark.parametrize("power", [-1000, -1073])
def test_small_exact_products_cancel(device, power):
    """Exact power-of-two scaling can produce normal or subnormal pairs."""
    tag = 2.0**power
    result = _step(_state(np.ones((1, 2)), np.array([[tag, -tag]])), device)
    assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [0.0]
    )
    assert_array_equal(
        result.fields.inventory_changes("lab.vector")["removal"], [[0.0, tag]]
    )


@pytest.mark.parametrize("slots", [[1, 1], [1, 1, 0], [0, 1, 0, 1]])
def test_combined_subnormal_losses(device, slots):
    """Two half-subnormal losses sum to one representable unit."""
    tag = 2.0**-1074
    counts = np.array([slots], dtype=float)
    result = _step(_state(counts, counts * tag), device)
    assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [tag]
    )
    assert_array_equal(
        result.fields.inventory_changes("lab.vector")["removal"], [[-tag, tag]]
    )


def test_opposite_tiny_products_with_unrepresentable_tails(device):
    """A shared factor cancels even when its own rounding error underflows."""
    eps = 2.0**-52
    tag = (1 - eps) * 2.0**-1000
    counts = np.full((1, 2), 2 * (1 + eps))
    result = _step(_state(counts, np.array([[tag, -tag]])), device)
    assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [0.0]
    )


def test_mixed_blocks_and_tail(device):
    """Include complete reduction blocks and an odd tail at non-dyadic loss."""
    rng = np.random.default_rng(2730)
    counts = rng.uniform(0.1, 10, (2, 103))
    labels = rng.uniform(0.1, 1.0, counts.shape)
    labels[:, 1::5] *= -1
    result = _step(_state(counts, labels), device, np.log(3.0))
    after = result.particles.population
    expected = [_net(*row) for row in zip(counts, after, labels, strict=True)]
    np.testing.assert_allclose(
        result.fields.inventory_changes("lab.scalar")["removal"],
        expected,
        rtol=1e-15,
        atol=0,
    )


def test_many_signed_pairs(device):
    """Only the unpaired slot contributes after 96 opposing pairs cancel."""
    rng = np.random.default_rng(2730)
    weights = 2.0 ** rng.uniform(-4, 15, 96)
    tags = 10.0 ** rng.uniform(-100, 100, 96)
    order = rng.permutation(193)
    counts = np.r_[weights, weights, 3.0][order]
    labels = np.r_[tags, -tags, -0.25][order]
    result = _step(_state(counts[None, :], labels[None, :]), device)
    assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [-0.375]
    )


def test_prior_cancels_exact_subnormal_group(device):
    """Two half-subnormals exactly offset a previous removal."""
    tag = 2.0**-1074
    aerosol = _state(np.full((1, 2), 2.0), np.array([[-tag, 0.0]]))
    aerosol = _step(aerosol, device)
    assert_array_equal(
        aerosol.fields.inventory_changes("lab.scalar")["removal"], [-tag]
    )
    aerosol.fields["lab.scalar"][:] = tag
    aerosol.fields["lab.vector"][:] = [-tag, tag]
    result = _step(aerosol, device)
    assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [0.0]
    )
    assert_array_equal(
        result.fields.inventory_changes("lab.vector")["removal"],
        [[0.0, 2 * tag]],
    )


@pytest.mark.parametrize(
    "counts, multiples, expected",
    [
        ([2, 2, 4], [1, 1, 0], 2),
        ([2] * 100 + [4], [1] * 100 + [0], 51),
        ([2, 2], [1, 5], 4),
        ([2], [1], 2),  # 1.5 units rounds to even.
        ([2, 2, 2], [1, 1, 1], 2),  # 2.5 units also rounds to even.
    ],
)
def test_subnormal_prior_with_fractional_losses(
    device, counts, multiples, expected
):
    """Accumulate half units before rounding the new ledger, for both signs."""
    unit = 2.0**-1074
    weights = np.array([counts], dtype=float)
    prior = np.zeros_like(weights)
    prior[0, 0] = unit
    aerosol = _step(_state(weights, prior), device)
    labels = np.array([multiples]) * unit
    aerosol.fields["lab.scalar"][:] = labels
    aerosol.fields["lab.vector"][:] = np.stack((-labels, labels), axis=-1)
    for rate, units in [(0.0, 1), (np.log(2.0), expected)]:
        aerosol = _step(aerosol, device, rate)
        net = units * unit
        assert_array_equal(
            aerosol.fields.inventory_changes("lab.scalar")["removal"], [net]
        )
        assert_array_equal(
            aerosol.fields.inventory_changes("lab.vector")["removal"],
            [[-net, net]],
        )


@pytest.mark.parametrize(
    "counts, multiples, prior",
    [
        ([1.0, 2.0**-54], [1, 1], 0),
        ([1.0, 2.0**-54], [1, -1], 1),
        ([1.0, 2.0**-54], [1, 1], 2),
        ([2.0**-51 * (1 - 3 * 2.0**-53)], [2**51 + 1], 0),
    ],
)
def test_subnormal_midpoint_direction(device, counts, multiples, prior):
    """A sum or product tail decides which side of half a unit to keep."""
    unit = 2.0**-1074
    weights = np.array([counts])
    labels = np.array([multiples]) * unit
    if prior:
        initial = np.zeros_like(labels)
        initial[0, 0] = prior * unit
        aerosol = _step(_state(2 * weights, initial), device)
        aerosol.fields["lab.scalar"][:] = labels
        aerosol.fields["lab.vector"][:] = np.stack(
            (-labels, np.abs(labels)), axis=-1
        )
    else:
        aerosol = _state(weights, labels)
    result = _step(aerosol, device)
    exact_units = prior + sum(
        Fraction(count) * multiple / 2
        for count, multiple in zip(counts, multiples, strict=True)
    )
    expected = float(exact_units * Fraction(unit))
    assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [expected]
    )
    assert_array_equal(
        result.fields.inventory_changes("lab.vector")["removal"][:, 0],
        [-expected],
    )


def test_prior_cancels_uniform_product(device):
    """The shared magnitude still needs its product tail against a prior."""
    x = 2.0**-27
    tag = 0.5 * (1 - x)
    aerosol = _state(np.full((1, 2), 4 * (1 + x)), np.array([[-tag, 0.0]]))
    aerosol = _step(aerosol, device)
    assert_array_equal(
        aerosol.fields.inventory_changes("lab.scalar")["removal"], [-1.0]
    )
    aerosol.fields["lab.scalar"][:] = tag
    result = _step(aerosol, device)
    assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [-(x * x)]
    )


def test_prior_removal_participates_in_cancellation(device):
    """A second sink can cancel a large existing ledger entry."""
    aerosol = _state(np.full((1, 2), 4.0), np.array([[2.0**53, 0.0]]))
    aerosol = _step(aerosol, device)
    aerosol.fields["lab.scalar"][:] = [[-(2.0**54), -1.0]]
    result = _step(aerosol, device)
    assert_array_equal(
        result.fields.inventory_changes("lab.scalar")["removal"], [-1]
    )


@pytest.mark.parametrize(
    "fault",
    [
        "overflow",
        "underflow",
        "scaled_underflow",
        "below_midpoint",
        "lost_tail",
    ],
)
def test_unrepresentable_signed_removal(device, fault):
    """Reject a bad ledger, preserving native inputs and faulting device work."""
    maximum = np.finfo(float).max
    if fault == "overflow":
        aerosol = _state(
            np.full((1, 3), 2.0), np.array([[maximum, -1.0, maximum]])
        )
    elif fault == "underflow":
        # Half of the smallest subnormal cannot be recorded.
        aerosol = _state(
            np.array([[2.0, 2.0, 1.0]]), np.array([[1.0, -1.0, 2.0**-1074]])
        )
    elif fault == "scaled_underflow":
        # Even after scaling the products, the final half-unit cannot fit.
        aerosol = _state(np.ones((1, 1)), np.array([[2.0**-1074]]))
    elif fault == "below_midpoint":
        unit = 2.0**-1074
        aerosol = _state(np.array([[1.0, 2.0**-54]]), np.array([[unit, -unit]]))
    else:
        # Both products are normal, but their net -2**-1104 is lost
        # even by an unscaled fused product residual.
        eps = 2.0**-52
        aerosol = _state(
            np.array([[2 * (1 + eps), 2.0]]),
            np.array([[(1 - eps) * 2.0**-1000, -(2.0**-1000)]]),
        )
    original = snapshots(aerosol)
    process = Dilution(DilutionStrategy(np.log(2.0)))
    if device is None:
        with pytest.raises(ValueError, match="ledger"):
            process.execute(aerosol, 1.0)
    else:
        with process.prepare(aerosol, device=device, time_step=1.0) as prepared:
            prepared.step()
            with pytest.raises(ValueError, match="invalid field"):
                prepared.synchronize()
            with pytest.raises(RuntimeError, match="faulted"):
                prepared.step()
    for array, values in original:
        assert_array_equal(array, values)
