"""Exact event budgets for synthetic resolved particles on Warp.

All material volumes are integer multiples of 2**-88 m³. Power-of-two
densities in kg/m³ keep every mass and threshold exactly representable.
Tracer fields use fg per particle. Their count weights, sums and means
are also dyadic, so exact equality is appropriate even on the device.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

wp = pytest.importorskip("warp")
pytestmark = pytest.mark.warp

_VOLUME = 2.0**-88
_DENSITY = np.array([1024.0, 2048.0, 4096.0])


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    """Run the supported resident kernels on Warp CPU and available CUDA."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _array(values, dtype=wp.float64, device="cpu"):
    return wp.array(np.asarray(values), dtype=dtype, device=device)


def _mass(volumes, device="cpu"):
    return _array(np.asarray(volumes) * _VOLUME * _DENSITY, device=device)


def _launch(kernel, dim, *inputs, device="cpu"):
    """Require a successful event before reading any scientific output."""
    failure = _array([0], wp.int32, device)
    wp.launch(kernel, dim, inputs=[*inputs, failure], device=device)
    assert_array_equal(failure.numpy(), [0])


def test_initial_markers(device):
    """Count seed-bearing particles once, irrespective of marker mass.

    Particula (2026), Original seed lineages
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L525-L533
    Synthetic unit counts. Lane 2 marks seeds, lane 0 background. A mixed
    particle belongs to both sets, while pure lane 1 belongs to neither.
    """
    from particula.gpu.kernels.cohort import initialize_cohort

    masses = _mass(
        [[[1, 0, 2], [0, 4, 1], [0, 1, 0]], [[0, 0, 0], [3, 0, 0], [0, 0, 4]]],
        device,
    )
    counts = _array([[1, 1, 1], [0, 1, 1]], device=device)
    pending = wp.zeros((2, 3), dtype=wp.int64, device=device)
    background = wp.zeros((2, 3), dtype=wp.int32, device=device)
    stats = wp.zeros((2, 4), dtype=wp.int64, device=device)
    wp.launch(
        initialize_cohort,
        2,
        inputs=[masses, counts, 2, 0, pending, background, stats],
        device=device,
    )
    assert_array_equal(pending.numpy(), [[1, 1, 0], [0, 0, 1]])
    assert_array_equal(background.numpy(), [[1, 0, 0], [0, 1, 0]])
    assert_array_equal(stats.numpy(), [[2, 0, 0, 0], [1, 0, 0, 0]])


def test_applied_lineage_mergers(device):
    """Conserve unresolved seeds and carry either parent's background flag.

    Particula (2026), Original seed lineages
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L534-L546
    Synthetic aggregates carrying two and three seeds yield one carrier of
    five. The two boxes reverse the background parent's role. The unused
    pair in box 1 must leave its two carriers separate.
    """
    from particula.gpu.kernels.cohort import merge_cohort

    pending = _array([[2, 1, 3, 0], [0, 2, 1, 3]], wp.int64, device)
    background = _array([[0, 0, 0, 1], [1, 0, 0, 0]], wp.int32, device)
    pairs = _array([[[2, 0], [1, 3]], [[0, 2], [1, 3]]], wp.int32, device)
    _launch(
        merge_cohort,
        2,
        pairs,
        _array([2, 1], wp.int32, device),
        pending,
        background,
        device=device,
    )
    assert_array_equal(pending.numpy(), [[0, 1, 5, 0], [1, 2, 0, 3]])
    assert_array_equal(background.numpy(), [[0, 1, 0, 0], [1, 0, 0, 0]])


def test_original_seed_fates(device):
    """Partition lineages at a volume cut, counting each outcome once.

    Particula (2026), Original seed lineages
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L534-L548
    Synthetic box 0 products occupy 8, 9 and 7 volume units. At a cut of 8,
    two seeds reach equality, three meet background despite exceeding
    the cut, and four remain unresolved. Retain prior successes and captures.
    In box 1 the first carrier meets background at 4 units, the second
    stays below the cut at 6 and the last reaches 9 with two seeds.
    """
    from particula.gpu.kernels.cohort import observe_cohort

    masses = _mass(
        [[[0, 5, 3], [4, 2, 3], [0, 1, 6]], [[1, 2, 1], [0, 4, 2], [0, 6, 3]]],
        device,
    )
    pending = _array([[2, 3, 4], [1, 1, 2]], wp.int64, device)
    background = _array([[0, 1, 0], [1, 0, 0]], wp.int32, device)
    stats = _array([[12, 1, 2, 9], [4, 0, 0, 4]], wp.int64, device)
    for _ in range(2):
        _launch(
            observe_cohort,
            2,
            masses,
            _array(np.ones((2, 3)), device=device),
            _array(_DENSITY, device=device),
            wp.float64(8 * _VOLUME),
            pending,
            background,
            stats,
            device=device,
        )
        assert_array_equal(stats.numpy(), [[12, 3, 5, 4], [4, 2, 1, 1]])
        assert_array_equal(pending.numpy(), [[0, 0, 4], [0, 1, 0]])
        assert_array_equal(background.numpy(), [[0, 1, 0], [1, 0, 0]])


def test_missing_seed_lineage(device):
    """Reject an unaccounted original seed even when all slots are valid.

    Particula (2026), Original seed lineages
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L542-L546
    In this deliberately inconsistent synthetic ledger, one unresolved
    seed and no recorded outcomes cannot account for two original seeds.
    """
    from particula.gpu.kernels.cohort import observe_cohort

    failure = _array([0], wp.int32, device)
    wp.launch(
        observe_cohort,
        1,
        inputs=[
            _mass([[[0, 0, 1]]], device),
            _array([[1]], device=device),
            _array(_DENSITY, device=device),
            wp.float64(8 * _VOLUME),
            _array([[1]], wp.int64, device),
            _array([[0]], wp.int32, device),
            _array([[2, 0, 0, 2]], wp.int64, device),
            failure,
        ],
        device=device,
    )
    assert_array_equal(failure.numpy(), [6])


def test_parent_volumes():
    """Recover separate material volumes even for equal total masses.

    Particula (2026), Count products reaching a diameter
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L488-L495
    The synthetic parents each have mass 8 × 2**-78 kg (density ratios
    1:2:4). Filling them with different materials gives 8, 4, 2 or
    2+1+1 volume units. Free slots have no volume. The snapshot is in m³.
    """
    from particula.gpu.kernels.crossings import save_volumes

    masses = _mass(
        [[[8, 0, 0], [0, 4, 0], [0, 0, 2]], [[2, 1, 1], [0, 0, 0], [0, 0, 0]]]
    )
    previous = _array(np.full((2, 3), -1.0))
    wp.launch(
        save_volumes,
        previous.shape,
        inputs=[masses, _array(_DENSITY), previous],
        device="cpu",
    )
    assert_array_equal(
        previous.numpy(), np.array([[8, 4, 2], [4, 0, 0]]) * _VOLUME
    )


def test_growth_substeps():
    """Advance the reference volume after each accepted growth substep.

    Particula (2026), Count products reaching a diameter
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L488-L519
    Synthetic unit-count paths 6→8→9 and 5→7→9 each cross 8 once.
    A third particle starts at 8. It contributes nothing even as it grows.
    Box 1 has two early crossings and one particle that stays below.
    The three materials contribute 1, v−3 and 2 volume units, so total
    mass divided by the middle density would overstate v by 1.5 units.
    """
    from particula.gpu.kernels.crossings import observe_growth

    previous = _array(np.array([[6, 5, 8], [4, 7, 5]]) * _VOLUME)
    counts = _array([[4, 7], [1, 3]], wp.int64)
    for volumes, events in [
        ([[8, 7, 9], [9, 8, 6]], 5),
        ([[9, 9, 10], [10, 11, 7]], 6),
    ]:
        masses = _mass([[[1, v - 3, 2] for v in row] for row in volumes])
        _launch(
            observe_growth,
            previous.shape,
            masses,
            _array(_DENSITY),
            previous,
            wp.float64(8 * _VOLUME),
            counts,
        )
        assert_array_equal(counts.numpy(), [[events, 7], [3, 3]])
        assert_array_equal(previous.numpy(), np.array(volumes) * _VOLUME)


def test_new_occupant_is_not_growth():
    """Exclude slots without a parent from the growth count.

    Particula (2026), Count products reaching a diameter
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L488-L519
    This synthetic kernel boundary is outside ordinary condensation.
    An empty slot becoming occupied has no pre-existing growing particle,
    whereas the neighboring particle grows from 7 to 9 volume units.
    """
    from particula.gpu.kernels.crossings import observe_growth

    counts = _array([[0, 0]], wp.int64)
    _launch(
        observe_growth,
        (1, 2),
        _mass([[[0, 9, 0], [0, 9, 0]]]),
        _array(_DENSITY),
        _array(np.array([[0, 7]]) * _VOLUME),
        wp.float64(8 * _VOLUME),
        counts,
    )
    assert_array_equal(counts.numpy(), [[1, 0]])


def test_mergers_across_boxes():
    """Count one product only when both parents started below the cut.

    Particula (2026), Count products reaching a diameter
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L488-L519
    At 8 volume units, synthetic pairs (3,5) and (4,5) qualify. Pairs
    (1,8) and (8,2) each have a parent at the cut and (3,4) falls
    short. Only box 1 applied its third pair. Box 0 has a stale duplicate.
    """
    from particula.gpu.kernels.crossings import observe_mergers

    previous = _array(
        np.array([[5, 3, 1, 8, 0, 0], [8, 2, 3, 4, 4, 5]]) * _VOLUME
    )
    masses = _mass(
        [
            [[0, 0, 0], [3, 0, 5], [1, 8, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
            [[8, 0, 2], [0, 0, 0], [0, 3, 4], [0, 0, 0], [0, 0, 0], [0, 4, 5]],
        ]
    )
    pairs = _array(
        [[[1, 0], [2, 3], [1, 0]], [[0, 1], [2, 3], [5, 4]]], wp.int32
    )
    counts = _array([[7, 2], [1, 4]], wp.int64)
    failure = _array([0], wp.int32)
    wp.launch(
        observe_mergers,
        (2, 3),
        inputs=[
            masses,
            _array(_DENSITY),
            previous,
            wp.float64(8 * _VOLUME),
            counts,
            failure,
            pairs,
            _array([2, 3], wp.int32),
        ],
        device="cpu",
    )
    assert_array_equal(failure.numpy(), [0])
    assert_array_equal(counts.numpy(), [[7, 3], [1, 5]])


def test_tracer_products(device):
    """Move both tracers to the actual recipient of each applied merger.

    Particula (2026), Registered particle fields
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L611-L625
    Synthetic unit-count parents carry (1,8) and (4,2) fg, making one
    (5,10) fg product. The other pair merges only in box 0. All 15 and
    27 fg must remain in each box, including the untouched parents.
    """
    from particula.execution.particle_field_kernels import merge_fields

    values = _array([[[1, 8], [3, 12], [4, 2], [7, 5]]] * 2, device=device)
    pairs = _array([[[2, 0], [1, 3]], [[0, 2], [3, 1]]], wp.int32, device)
    _launch(
        merge_fields,
        (2, 2),
        values,
        pairs,
        _array([2, 1], wp.int32, device),
        device=device,
    )
    assert_array_equal(
        values.numpy(),
        [
            [[0, 0], [10, 17], [5, 10], [0, 0]],
            [[5, 10], [3, 12], [0, 0], [7, 5]],
        ],
    )
    assert_array_equal(values.numpy().sum(axis=1), [[15, 27], [15, 27]])


def test_tracer_removals(device):
    """Keep tracer per survivor fixed and account for successive losses.

    Particula (2026), Registered particle fields
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L618-L625
    Halving synthetic counts (3,1) removes half of (20,26) fg.
    Retiring the second slot then removes its remaining (4,1) fg.
    The surviving 1.5 particles still carry (4,8) fg apiece. Box 1
    starts with (16,14) fg. It loses half, then its first slot (6,1) fg.
    """
    from particula.execution.particle_field_kernels import retire_fields

    initial = [[[4, 8], [8, 2]], [[6, 1], [1, 3]]]
    values = _array(initial, device=device)
    removed = _array([[0, 0], [0, 0]], device=device)
    before = _array([[3, 1], [2, 4]], device=device)
    for counts, loss, survivors in [
        ([[1.5, 0.5], [1, 2]], [[10, 13], [8, 7]], initial),
        (
            [[1.5, 0], [0, 2]],
            [[14, 14], [14, 8]],
            [[[4, 8], [0, 0]], [[0, 0], [1, 3]]],
        ),
    ]:
        after = _array(counts, device=device)
        _launch(
            retire_fields,
            (2, 2),
            values,
            wp.float64(0),
            before,
            after,
            removed,
            1,
            device=device,
        )
        assert_array_equal(removed.numpy(), loss)
        assert_array_equal(values.numpy(), survivors)
        before = after


@pytest.mark.parametrize(
    "count, tag", [(0.0, np.inf), (2.0, np.nan), (np.inf, 0.0)]
)
def test_invalid_signed_removal(device, count, tag):
    """A zero factor cannot mask an invalid loss before slot clearing."""
    from particula.execution.particle_field_kernels import retire_fields

    initial = [[[1.0], [-1.0], [tag]]]
    values = _array(initial, device=device)
    failure = _array([0], wp.int32, device)
    removed = _array([[0.0]], device=device)
    wp.launch(
        retire_fields,
        (1, 1),
        inputs=[
            values,
            wp.float64(0),
            _array([[2, 2, count]], device=device),
            _array([[1, 1, count]], device=device),
            removed,
            1,
            failure,
        ],
        device=device,
    )
    assert_array_equal(failure.numpy(), [90])
    assert_array_equal(values.numpy(), initial)
    assert_array_equal(removed.numpy(), [[0.0]])


def test_passive_retirement(device):
    """Clear only retired labels and reject a gain during a loss operation.

    Particula (2026), Registered particle fields and failure handling
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L599-L631
    Synthetic integer labels do not scale with count. A pure loss cannot
    turn one survivor into two. After that fault a later retirement must
    leave the surviving label untouched.
    """
    from particula.execution.particle_field_kernels import retire_fields

    labels = _array([[[7], [9]]], wp.int32, device)
    failure = _array([0], wp.int32, device)
    for before, after, status in [
        ([2, 1], [1, 0], 0),
        ([1, 0], [2, 0], 91),
        ([2, 0], [0, 0], 91),
    ]:
        wp.launch(
            retire_fields,
            (1, 1),
            inputs=[
                labels,
                wp.int32(0),
                _array([before], device=device),
                _array([after], device=device),
                None,
                0,
                failure,
            ],
            device=device,
        )
        assert_array_equal(failure.numpy(), [status])
        assert_array_equal(labels.numpy(), [[[7], [0]]])


def test_tracer_births(device):
    """Credit only activated slots, retaining the prior source inventory.

    Particula (2026), Registered particle fields
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L618-L625
    Synthetic boxes acquire two and one unit-count newborns respectively.
    Each adds 0.5 fg per channel. Existing particles, including a weighted
    survivor, contribute no new tracer. The native scalar field default
    gives both channels the same source history within a box.
    """
    from particula.execution.particle_field_kernels import birth_fields

    values = _array(
        [[[0, 0], [2, 4], [0, 0]], [[7, 1], [0, 0], [0, 0]]], device=device
    )
    source = _array([[2, 2], [3, 3]], device=device)
    _launch(
        birth_fields,
        (2, 2),
        values,
        wp.float64(0.5),
        _array([[1, 1.5, 1], [1, 1, 0]], device=device),
        _array([[2, 0], [1, 0]], wp.int32, device),
        _array([2, 1], wp.int32, device),
        source,
        1,
        device=device,
    )
    assert_array_equal(source.numpy(), [[3, 3], [3.5, 3.5]])
    assert_array_equal(
        values.numpy(),
        [
            [[0.5, 0.5], [2, 4], [0.5, 0.5]],
            [[7, 1], [0.5, 0.5], [0, 0]],
        ],
    )


def test_tracer_redistribution(device):
    """Split a donor across two equal-count replacements in nonadjacent slots.

    Particula (2026), Registered particle fields
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L618-L625
    In size order, synthetic box 0 uses slots 4, 1 and 3 with counts
    1, 5 and 2. Listing each particle separately gives ABBB and
    BBCC. Their mean tracers are (5,10) and (7,9) fg per particle.
    Total inventories are 8+5×4+2×10 and 4+5×12+2×6 fg. Halving all
    counts in box 1 halves each inventory and preserves each mean. Its
    tracer channels are reversed, and A is split across slots 2 and 3
    (0.25 each), followed in size order by B in slot 4 and C in slot 0.
    The fixture retains slots 1 and 3 in box 0 and 0 and 2 in box 1. Box 2
    has no remap. Unused overlap entries must transfer nothing.
    """
    from particula.execution.particle_field_kernels import remap_fields

    first = [[0, 0], [4, 12], [0, 0], [10, 6], [8, 4]]
    second = [[6, 10], [0, 0], [4, 8], [4, 8], [12, 4]]
    unchanged = [[2, 1], [0, 0], [3, 7], [0, 0], [0, 0]]
    original = _array([first, second, unchanged], device=device)
    values = wp.clone(original)
    _launch(
        remap_fields,
        (3, 2),
        values,
        original,
        _array([4, 5, 0], wp.int32, device),
        _array(
            [[0, 0, 1, 1, 0], [0, 0, 0, 1, 1], [0, 0, 0, 0, 0]],
            wp.int32,
            device,
        ),
        _array(
            [[4, 1, 1, 3, 1], [2, 3, 4, 4, 0], [0, 0, 0, 0, 0]],
            wp.int32,
            device,
        ),
        _array(
            [[1, 3, 2, 2, 1], [0.25, 0.25, 1.5, 1, 1], [1, 1, 1, 1, 1]],
            device=device,
        ),
        _array([[1, 3], [0, 2], [0, 2]], wp.int32, device),
        _array([[4, 4], [2, 2], [1, 1]], device=device),
        _array(
            [[0, 5, 0, 2, 1], [1, 0, 0.25, 0.25, 2.5], [1, 0, 1, 0, 0]],
            device=device,
        ),
        device=device,
    )
    tracers = values.numpy()
    assert_array_equal(
        tracers,
        [
            [[0, 0], [5, 10], [0, 0], [7, 9], [0, 0]],
            [[10, 5], [0, 0], [9, 7], [0, 0], [0, 0]],
            unchanged,
        ],
    )
    inventory = np.array([[4], [2]]) * tracers[:2].sum(axis=1)
    assert_array_equal(inventory, [[48, 76], [38, 24]])
