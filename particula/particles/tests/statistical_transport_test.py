"""Conservation and distribution oracles for direct subgroup transport."""

from contextlib import contextmanager

import numpy as np
import pytest
from particula import citations
from particula.particles import (
    ParticleData,
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles._statistical.condensation_shape import (
    _get_shape_packet,
)
from particula.particles.statistical_particle_data import StatisticalParticleBox
from particula.particles.statistical_transport_archive import (
    load_statistical_transport,
    save_statistical_transport,
)


def _fit_parcel(
    names, ids, masses, charges, volume, core, buffer, *, weights=None
):
    """Fit a source parcel with liquid water after the dry material columns.

    Args:
        names: Local dry species names.
        ids: Stable registry IDs in local order.
        masses: Per-member material masses in kg, including water.
        charges: Signed elementary charges per member.
        volume: Air volume in cubic metres.
        core: Available core rows.
        buffer: Additional receiving row capacity.
        weights: Optional physical multiplicity by input member.

    Returns:
        Single-box native statistical population.
    """
    masses = np.asarray(masses, dtype=float)
    number = np.ones(len(masses)) if weights is None else weights
    particles = ParticleData(
        masses=masses[None],
        population=np.asarray(number, dtype=float)[None],
        charge=np.asarray(charges, dtype=float)[None],
        density=np.array(
            [1400.0 + 10 * material for material in ids] + [1000.0]
        ),
        volume=np.array([volume], dtype=float),
        distribution_type="particle_resolved",
    )
    return StatisticalParticleData.from_resolved(
        particles,
        species=names,
        registry=ids,
        water_index=len(ids),
        capacity=core,
        buffer_capacity=buffer,
        attempts=0,
    )


def _on_backend(session, backend):
    """Choose the implementation exercised by a parameterized test.

    Args:
        session: Native CPU transport session.
        backend: NumPy, Warp CPU or CUDA selection.

    Returns:
        Session on the selected backend.
    """
    if backend == "numpy":
        return session
    warp = pytest.importorskip("warp")
    if backend == "cuda:0" and not warp.is_cuda_available():
        pytest.skip("physical CUDA device unavailable")
    from particula.gpu.statistical_transport import (
        WarpStatisticalParticleTransport,
    )

    return WarpStatisticalParticleTransport(session, device=backend)


def _read_session(session):
    """Get a CPU state for inspecting the backend under test.

    Args:
        session: NumPy or Warp transport session.

    Returns:
        Native session with the current weight ledgers and row boundaries.
    """
    return (
        session
        if isinstance(session, StatisticalParticleTransport)
        else session.to_cpu()
    )


def _make_plumes():
    """Fit sulfate-rich and carbon-rich plumes with one distinct species each."""
    generator = np.random.default_rng(82)
    populations = []
    for names, registry, volume in [
        (("sulfate", "carbon"), (4, 2), 0.7),
        (("organic", "sulfate"), (7, 4), 2.1),
    ]:
        fraction = generator.uniform(0.05, 0.3, 96)
        dry = generator.uniform(0.99, 1.01, 96) * 1e-18
        masses = np.column_stack(
            (dry * (1 - fraction), dry * fraction, dry * 0.05)
        )
        populations.append(
            _fit_parcel(names, registry, masses, np.zeros(96), volume, 8, 12)
        )
    return populations


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_alternating_exchange_keeps_both_plume_spectra(backend):
    """Compare 48 half-hourly transfers with independent source-mixture CDFs."""
    plumes = _make_plumes()
    cpu = StatisticalParticleTransport.from_populations(*plumes)
    session = _on_backend(cpu, backend)
    diameter = np.geomspace(85e-9, 135e-9, 15)
    fraction = np.r_[0, np.geomspace(0.001, 1, 20)]
    originals = []
    for plume in plumes:
        curves = plume.get_distributions(0, diameter, fraction)
        for name in ("species_by_size", "species_by_fraction"):
            local = curves[name]
            curves[name] = np.zeros((3, local.shape[1]))
            for column, species in enumerate(plume.species):
                curves[name][cpu.species.index(species)] = local[column]
        originals.append(curves)
    proportions = np.eye(2)
    for step in range(48):
        donor = step % 2
        exchanged = proportions[donor] * 0.125
        proportions[1 - donor] += exchanged
        proportions[donor] -= exchanged
        session.exchange(donor, 0.125)
        if step in (0, 1, 23, 47):
            current = _read_session(session)
            for parcel in (0, 1):
                curves = current.get_distributions(parcel, diameter, fraction)
                for key, actual in curves.items():
                    expected = sum(
                        weight * original[key]
                        for weight, original in zip(
                            proportions[parcel], originals, strict=True
                        )
                    )
                    np.testing.assert_allclose(
                        actual,
                        expected,
                        rtol=1e-13,
                        atol=1e-30 if key != "number" else 1e-13,
                    )
                inventory = current.get_inventory(parcel)
                np.testing.assert_allclose(
                    inventory["species_mass"],
                    curves["species_by_fraction"][:, -1],
                    rtol=2e-7,
                    atol=0,
                )
                assert inventory["number_density"] == pytest.approx(
                    inventory["number"] / plumes[parcel].volume[0]
                )
                assert inventory["water"] == pytest.approx(
                    sum(
                        weight * plume.water_mass_inventory[0]
                        for weight, plume in zip(
                            proportions[parcel], plumes, strict=True
                        )
                    ),
                    abs=1e-31,
                )
    assert (
        max(
            len(_read_session(session).get_row_members(parcel))
            for parcel in (0, 1)
        )
        <= 20
    )


def _make_charged_pair(charges, buffer=0):
    """Create narrow interleaved charged modes at unequal parcel volumes.

    Args:
        charges: Two lists of elementary charges, one list per source.
        buffer: Additional receiving slots per parcel.

    Returns:
        Session with two independently fitted parcels.
    """
    return StatisticalParticleTransport.from_populations(
        *[
            _fit_parcel(
                ("carbon",),
                (1,),
                np.array([[1 + 0.02 * parcel, 0], [1.01 + 0.02 * parcel, 0]])
                * 1e-18,
                local,
                1 + parcel,
                2,
                buffer,
                weights=[2.0, 3.0],
            )
            for parcel, local in enumerate(charges)
        ]
    )


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_charged_admission_overflow_and_complete_transfer(backend):
    """Compatible modes fill the receiver exactly and incompatible modes roll back."""
    for charges, admissible in [
        (([1, -1], [-1, 1]), True),
        (([1, -1], [0, 2]), False),
    ]:
        original = _make_charged_pair(charges)
        session = _on_backend(original, backend)
        before = _read_session(session)
        expected_charge = before.get_inventory(0)["charge"]
        if admissible:
            original_receiver_charge = before.get_inventory(1)["charge"]
            for fraction in (0.5, 1.0):
                session.exchange(0, fraction)
            after = _read_session(session)
            assert len(after.get_row_members(1)) == 2
            assert not after.get_row_members(0)
            assert (
                after.get_inventory(1)["charge"]
                == expected_charge + original_receiver_charge
            )
        else:
            weights = before._weights.copy()
            starts = before._starts.copy()
            with pytest.raises(OverflowError, match="capacity"):
                session.exchange(0, 0.5)
            after = _read_session(session)
            np.testing.assert_array_equal(after._weights, weights)
            np.testing.assert_array_equal(after._starts, starts)
            np.testing.assert_array_equal(after._applied, before._applied)


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_regroup_threshold_and_cloud_initialization(backend):
    """Exercise equality, quarter-gap blending and disabled checks on a wet parcel."""
    wet = _fit_parcel(("carbon",), (3,), [[1e-18, 1e-11]], [0], 1, 1, 0)
    session = _on_backend(
        StatisticalParticleTransport.from_populations(wet), backend
    )
    assert session.regroup(0).gap == 0
    assert session.regroup(0, target=0, threshold=0).requested == 0
    assert session.regroup(0, target=0.001).requested == 0
    result = session.regroup(0, target=0)
    assert (result.gap, result.remaining_gap, result.requested) == (40, 30, 1)
    with pytest.raises(ValueError, match="two parcels"):
        session.exchange(0, 0.5)


def _tiny_fit(scale, *, uniform=False):
    """Set the smallest single-rank flank count in units of float64 tiny."""
    mass = np.linspace(0.9e-18, 1.1e-18, 144)
    salt = np.random.default_rng(123).permutation(np.linspace(0.01, 0.49, 144))
    if uniform:
        salt.fill(0)
    fit = _fit_parcel(
        ("soot", "salt"),
        (7, 2),
        np.column_stack((mass * (1 - salt), mass * salt, np.zeros(144))),
        np.zeros(144),
        2,
        3,
        0,
    )
    packet = fit.boxes[0].packet
    mode = packet["mode"].astype(float)
    # Each nondegenerate flank assigns 1/3 of its count to the outer end.
    minimum = np.min(packet["count"] * np.minimum(mode, 1 - mode) / 3)
    fit.boxes[0].weight[:] = scale * np.finfo(float).tiny / minimum
    fit.validate_representation()
    return fit


def test_transport_rejects_unrepresentable_initial_ranks():
    """The compact fit is valid but splitting it into nine ranks underflows."""
    fit = _tiny_fit(1.5)
    with pytest.raises(ValueError, match="endpoint"):
        StatisticalParticleTransport.from_populations(fit)


def test_restore_rejects_underflowing_rank_counts(tmp_path):
    """An older ledger may conserve subgroup counts but lose endpoints."""
    fit = _tiny_fit(19)
    session = StatisticalParticleTransport.from_populations(fit, fit.copy())
    session.exchange(0, 0.5)
    # Recreate a second half transfer accepted before the endpoint check.
    session._weights[0] *= 0.5
    session._weights[1] += session._weights[0]
    path = tmp_path / "transport.npz"
    save_statistical_transport(path, session)
    with pytest.raises(ValueError, match="ledger"):
        load_statistical_transport(path)


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_exchange_checks_rank_counts_before_commit(backend):
    """Protect both sides of a transfer without rejecting coincident ranks."""
    for scale, uniform in [(12, False), (19, False), (6, True)]:
        fit = _tiny_fit(scale, uniform=uniform)
        source = StatisticalParticleTransport.from_populations(fit, fit.copy())
        session = _on_backend(source, backend)
        weights, starts = source._weights.copy(), source._starts.copy()
        # A 50% split of 12/9 leaves 2/3 of the minimum normal count.
        # A smaller transfer can underflow just the receiver, a larger one
        # just the donor. Coincident ranks admit a split even at scale 6.
        rejected = [0.5] if scale == 12 else [0.125, 0.875]
        for fraction in rejected:
            with pytest.raises(OverflowError, match="multiplicity resolution"):
                session.exchange(0, fraction)
            after = _read_session(session)
            np.testing.assert_array_equal(after._weights, weights)
            np.testing.assert_array_equal(after._starts, starts)
            assert after._mapped == after._relabeled == [False, False]
        if scale != 12:
            session.exchange(0, 0.5)
        after = _read_session(session)
        for parcel in (0, 1):
            detached = after.to_statistical_particles(parcel)
            detached.validate_representation()
            np.testing.assert_allclose(
                detached.population.sum(),
                after.get_inventory(parcel)["number"],
                rtol=2e-14,
                atol=0,
            )


@contextmanager
def _unchanged_exchange(session, tmp_path):
    """Check the entire restart state and absence of exchange citations."""
    before, after = tmp_path / "before.npz", tmp_path / "after.npz"
    save_statistical_transport(before, _read_session(session))
    with citations.collect() as capture:
        yield
    assert capture.cite().snapshots() == ()
    save_statistical_transport(after, _read_session(session))
    with np.load(before) as original, np.load(after) as actual:
        assert actual.files == original.files
        for key in original.files:
            np.testing.assert_array_equal(actual[key], original[key])


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
@pytest.mark.parametrize("donor", [0, 1])
@pytest.mark.parametrize("count,volume", [(1.24e308, 1.0), (6.2e307, 0.5)])
def test_exchange_rejects_receiver_overflow(
    backend, donor, count, volume, tmp_path
):
    """Finite subgroups can overflow the receiver's total or its density."""
    parcels = [
        _fit_parcel(
            ("a",),
            (10,),
            [[1e-18, 0.0]],
            [0],
            1.0 if parcel == donor else volume,
            2,
            2,
            weights=[count],
        )
        for parcel in (0, 1)
    ]
    source = StatisticalParticleTransport.from_populations(*parcels)
    session = _on_backend(source, backend)
    # After a valid quarter transfer, a third of the remainder would
    # reach the same total as the first attempt without adding a subgroup.
    for fraction in (0.5, 1 / 3):
        for mode in ("ignore", "warn", "raise"):
            with _unchanged_exchange(session, tmp_path), np.errstate(over=mode):
                with pytest.raises(OverflowError):
                    session.exchange(donor, fraction)
        if fraction == 0.5:
            session.exchange(donor, 0.25)


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_exchange_checks_detached_endpoints(backend, tmp_path):
    """Scaling endpoints before addition rounds up relative to the ledger."""
    share = 0.3861310760702828
    shape = _get_shape_packet(
        np.array([10]),
        np.array([1500.0]),
        np.array([0]),
        np.array([0]),
        np.array([0]),
        np.array([[[1e-18, 0.0], [1.01e-18, 0.0]]]),
        np.array([[share, 1 - share]]),
        np.array([1]),
    )
    box = StatisticalParticleBox.from_packet(shape)
    box.weight[0] = 2.876159240814838e180
    source = _fit_parcel(
        ("a",),
        (10,),
        [[1e-18, 0.0]],
        [0],
        1.0,
        2,
        2,
        weights=[1.779554061750642e180],
    )
    volume = 2.094871587735462e-128
    for scale in (1.0, 1 + 1e-12):
        receiver = StatisticalParticleData(
            (box,), ("a",), np.array([volume * scale]), 2, 2
        )
        pair = StatisticalParticleTransport.from_populations(source, receiver)
        session = _on_backend(pair, backend)
        if scale == 1:
            with (
                _unchanged_exchange(session, tmp_path),
                pytest.raises(OverflowError),
            ):
                session.exchange(0, 0.5)
        else:
            session.exchange(0, 0.5)
            host = _read_session(session)
            assert np.isfinite(
                host.to_statistical_particles(1).number_density[0]
            )


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_exchange_reserves_roundoff_for_fitted_ranks(backend, tmp_path):
    """Twelve fitted groups expand to nine ranks with two flanks each."""
    source = _tiny_fit(19)
    source.boxes[0].weight[:] = 1
    # Half the 144 members arrive. The smaller margin covers twelve
    # subgroup sums alone, but not their reconstructed endpoint counts.
    for gap in (1e-14, 1e-12):
        receiver = _fit_parcel(
            ("soot", "salt"),
            (7, 2),
            [[0.0, 0.0, 0.0]],
            [0],
            (72 / np.finfo(float).max) * (1 + gap),
            12,
            0,
            weights=[0.0],
        )
        pair = StatisticalParticleTransport.from_populations(source, receiver)
        session = _on_backend(pair, backend)
        if gap == 1e-14:
            with (
                _unchanged_exchange(session, tmp_path),
                pytest.raises(OverflowError),
            ):
                session.exchange(0, 0.5)
        else:
            session.exchange(0, 0.5)
            out = _read_session(session).to_statistical_particles(1)
            assert np.isfinite(out.number_density[0])
            np.testing.assert_allclose(
                out.population.sum(), 72, rtol=2e-14, atol=0
            )


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_empty_donor_at_receiver_limit(backend, tmp_path):
    """A positive fraction from an empty parcel makes no admission request."""
    maximum = np.finfo(float).max
    empty = _fit_parcel(("a",), (10,), [[0, 0]], [0], 1, 1, 1, weights=[0])
    full = _fit_parcel(("a",), (10,), [[1e-18, 0.0]] * 3, [0] * 3, 1, 3, 0)
    full.boxes[0].weight[:] = [maximum / 2, maximum / 4, maximum / 4]
    session = _on_backend(
        StatisticalParticleTransport.from_populations(empty, full), backend
    )
    assert _read_session(session).get_inventory(1)["number"] == maximum
    with _unchanged_exchange(session, tmp_path):
        session.exchange(0, 0.5)
        session.exchange(0, 1.0)


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
@pytest.mark.parametrize(
    "first, weight, volume",
    [
        (np.finfo(float).max / 2, 2.0**1023 / 3, 1.0),
        (1.258385194403621e307, 5.572848718073179e307, 1.0),
        (1.0786158809173894e307, 2.696539702293474e307, 0.51),
    ],
)
def test_exchange_checks_fused_and_separate_counts(
    backend, first, weight, volume, tmp_path
):
    """Either a fused ledger or a separately rounded export can overflow."""
    receiver = _fit_parcel(
        ("a",), (10,), [[1e-18, 0.0]], [0], volume, 2, 2, weights=[first]
    )
    shape = _get_shape_packet(
        np.array([10]),
        np.array([1500.0]),
        np.array([0]),
        np.array([0]),
        np.array([0]),
        np.array([[[0.0, 0.0], [1.1e-18, 0.0]]]),
        np.array([[0.0, 3.0]]),
        np.array([1]),
    )
    box = StatisticalParticleBox.from_packet(shape)
    # The first pair overflows when 3 * weight rounds before addition.
    # The second overflows with fusion. The third overflows only after
    # dividing the fused result by the receiver volume.
    safe = np.nextafter(weight, 0.0)
    if volume < 1:
        safe = np.nextafter(safe, 0.0)
    for proposed in (weight, safe):
        box.weight[0] = proposed
        donor = StatisticalParticleData((box,), ("a",), np.ones(1), 2, 2)
        pair = StatisticalParticleTransport.from_populations(receiver, donor)
        session = _on_backend(pair, backend)
        if proposed == weight:
            with (
                _unchanged_exchange(session, tmp_path),
                pytest.raises(OverflowError),
            ):
                session.exchange(1, 1.0)
        else:
            session.exchange(1, 1.0)
            host = _read_session(session)
            expected = (first + 3 * safe) / volume
            assert np.isfinite(expected)
            assert host.get_inventory(0)["number_density"] == expected
            assert (
                host.to_statistical_particles(0).number_density[0] == expected
            )


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_exchange_checks_rounding_at_count_limit(backend):
    """A four-term sum can round down in catalog order and overflow by row."""
    maximum = np.finfo(float).max
    # Two contributions have only one addition. The exact maximum fits.
    half = _fit_parcel(
        ("a",), (10,), [[1e-18, 0.0]], [0], 1.0, 2, 2, weights=[maximum / 2]
    )
    pair = StatisticalParticleTransport.from_populations(half, half.copy())
    session = _on_backend(pair, backend)
    session.exchange(0, 1.0)
    assert _read_session(session).get_inventory(1)["number"] == maximum

    # Each parcel has two equal subgroups. Sending half from parcel 1
    # gives 3 * (maximum / 3), a tie that rounds to infinity in float64.
    count = maximum / 3
    fit = _fit_parcel(
        ("a",),
        (10,),
        [[1e-18, 0.0]] * 2,
        [0, 0],
        1.0,
        2,
        2,
        weights=[count, count],
    )
    source = StatisticalParticleTransport.from_populations(fit, fit.copy())
    session = _on_backend(source, backend)
    for fraction in (0.5, 0.5 - np.finfo(float).eps):
        with pytest.raises(OverflowError):
            session.exchange(1, fraction)
    session.exchange(1, 0.5 - 1e-14)
    host = _read_session(session)
    assert np.isfinite(host.get_inventory(0)["number"])
    assert np.isfinite(host.to_statistical_particles(0).number_density[0])


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
@pytest.mark.parametrize("donor", [0, 1])
def test_exchange_accepts_large_finite_receiver(backend, donor):
    """The combined count across parcels need not fit in float64."""
    fit = _fit_parcel(
        ("a",), (10,), [[1e-18, 0.0]], [0], 1.0, 2, 2, weights=[1e308]
    )
    source = StatisticalParticleTransport.from_populations(fit, fit.copy())
    session = _on_backend(source, backend)
    for remaining, received in [(5e307, 1.5e308), (2.5e307, 1.75e308)]:
        session.exchange(donor, 0.5)
        host = _read_session(session)
        for parcel, expected in [(donor, remaining), (1 - donor, received)]:
            inventory = host.get_inventory(parcel)
            detached = host.to_statistical_particles(parcel)
            detached.validate_representation()
            np.testing.assert_allclose(
                [
                    inventory["number"],
                    inventory["number_density"],
                    detached.number_density[0],
                ],
                expected,
                rtol=2e-14,
                atol=0,
            )
            np.testing.assert_allclose(
                detached.species_mass_inventory,
                expected * 1e-18,
                rtol=2e-14,
                atol=0,
            )


def test_archive_restores_layout_and_allocation(tmp_path):
    """Checkpoint a mixed pair, then compare subsequent transfer and regroup."""
    session = StatisticalParticleTransport.from_populations(*_make_plumes())
    session.exchange(0, 0.25)
    session.regroup(1, target=1)
    path = tmp_path / "mixed.npz"
    save_statistical_transport(path, session)
    restored = load_statistical_transport(path)
    for state in (session, restored):
        state.exchange(1, 0.37)
        state.regroup(0, target=0.5, threshold=5)
    for field in ("_weights", "_starts", "_applied", "_mapped"):
        np.testing.assert_array_equal(
            getattr(session, field), getattr(restored, field)
        )


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_repeated_direct_moves_preserve_conditional_shapes(backend):
    """A high-count fitted row splits while cheap neighbours merge at fixed capacity."""
    fit, _ = _make_plumes()
    fit.boxes[0].weight[3] *= 50
    session = StatisticalParticleTransport.from_populations(fit)
    initial = [tuple(row) for row in session.get_row_members(0)]
    driver = _on_backend(session, backend)
    diameter = np.geomspace(90e-9, 140e-9, 12)
    fraction = np.linspace(0, 1, 17)
    expected = fit.get_distributions(0, diameter, fraction)
    for field in ("species_by_size", "species_by_fraction"):
        expected[field] = expected[field][
            [fit.species.index(name) for name in session.species]
        ]
    moves = 0
    for step in range(12):
        result = driver.regroup(0, target=1 - step % 2, threshold=2)
        moves += result.moved
        assert result.remaining_gap < 2
    current = _read_session(driver)
    assert moves > 0
    assert [tuple(row) for row in current.get_row_members(0)] != initial
    assert len(current.get_row_members(0)) == fit.capacity
    for key, curve in current.get_distributions(0, diameter, fraction).items():
        np.testing.assert_allclose(curve, expected[key], rtol=1e-13, atol=1e-30)
    np.testing.assert_array_equal(fit.boxes[0].rng, [0, 0])


@pytest.mark.parametrize("backend", ["cpu", "cuda:0"])
def test_independent_schedule_matches_cpu_layout(backend):
    """Reverse independent box checks around transfers and compare every boundary."""
    source = _make_charged_pair(([1, -1], [-1, 1]), buffer=1)
    expected = _make_charged_pair(([1, -1], [-1, 1]), buffer=1)
    device = _on_backend(source, backend)
    for step in range(6):
        for session, order in [(expected, (0, 1)), (device, (1, 0))]:
            session.exchange(step % 2, 0.25)
            for parcel in order:
                session.regroup(parcel, target=(step + parcel) % 2, threshold=5)
        current = _read_session(device)
        np.testing.assert_array_equal(current._starts, expected._starts)
        np.testing.assert_array_equal(current._weights, expected._weights)
        np.testing.assert_array_equal(current._applied, expected._applied)


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_diameter_cap_admits_into_last_buffer_slot(backend):
    """A third size class occupies the final incoming row, including disjoint IDs."""
    first = _fit_parcel(
        ("carbon",), (2,), [[1e-18, 0], [1.5e-18, 0]], [0, 0], 1, 2, 0
    )
    second = _fit_parcel(("sulfate",), (7,), [[1e-18, 0]], [0], 2, 1, 2)
    driver = _on_backend(
        StatisticalParticleTransport.from_populations(first, second), backend
    )
    driver.exchange(0, 0.5)
    current = _read_session(driver)
    rows = current.get_row_inventories(1)
    np.testing.assert_array_equal(rows["role"], [0, 3, 3])
    np.testing.assert_allclose(
        rows["species_mass"].sum(axis=0), [1.25e-18, 1e-18], rtol=1e-15, atol=0
    )
    for members in current.get_row_members(1):
        diameter = current._diameter[members]
        assert diameter.max() <= 1.10 * diameter.min()
    weights = current._weights.copy()
    with pytest.raises(OverflowError, match="resolution"):
        driver.exchange(0, 1e-30)
    np.testing.assert_array_equal(_read_session(driver)._weights, weights)


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_empty_transport(backend):
    """Empty sources keep zero inventories and zero rows on every device."""
    empty = _fit_parcel(
        ("carbon",), (2,), [[0, 0]], [0], 1, 1, 1, weights=[0.0]
    )
    source = StatisticalParticleTransport.from_populations(empty, empty.copy())
    driver = _on_backend(source, backend)
    driver.exchange(0, 1)
    assert driver.regroup(1).requested == 0
    assert _read_session(driver).get_row_inventories(1)[
        "species_mass"
    ].shape == (0, 1)


@pytest.mark.parametrize("corruption", ["weight", "charge", "diameter"])
def test_checkpoint_rejects_changed_inventory_or_incompatible_rows(
    tmp_path, corruption
):
    """Reject mass creation and a class or width violation introduced on disk."""
    diameter_case = corruption == "diameter"
    if diameter_case:
        first = _fit_parcel(("carbon",), (1,), [[1e-18, 0]], [0], 1, 1, 1)
        second = _fit_parcel(("carbon",), (1,), [[1e-17, 0]], [0], 1, 1, 1)
        session = StatisticalParticleTransport.from_populations(first, second)
    else:
        session = _make_charged_pair(([1, -1], [-1, 1]))
    session.exchange(0, 0.25)
    path = tmp_path / "checkpoint.npz"
    save_statistical_transport(path, session)
    with np.load(path, allow_pickle=False) as archive:
        fields = dict(archive)
    if corruption == "weight":
        fields["weights"] *= 2
    else:
        last_row = session.get_row_members(1)[-1]
        fields["starts"][1, last_row[0]] = False
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="multiplicities|incompatible"):
        load_statistical_transport(path)
