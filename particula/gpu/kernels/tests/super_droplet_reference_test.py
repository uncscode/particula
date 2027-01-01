"""Hand, NumPy and lifecycle checks for the resident reference sampler."""

from dataclasses import replace

import numpy as np
import pytest

from particula.dynamics.coagulation.particle_resolved_step.super_droplet_method import (
    get_super_droplet_coagulation_step,
)

wp = pytest.importorskip("warp")
from particula.gpu.kernels import super_droplet_step_gpu  # noqa: E402
from particula.gpu.kernels.super_droplet import (  # noqa: E402
    PreparedSuperDroplets,
    SuperDropletState,
)

pytestmark = pytest.mark.warp


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    """Require a real CUDA device for the second pass."""
    if request.param != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _plan(
    device, counts, rate=1.0, *, multiple=True, volume=None, dt=1.0, seed=5
):
    count = np.atleast_2d(np.asarray(counts, dtype=float))
    live = (count > 0).astype(float)
    return PreparedSuperDroplets(
        SuperDropletState(
            count, np.stack([live, 2 * live], axis=2), live, -live
        ),
        density=[1, 2, 1],
        volume=np.ones(len(count)) if volume is None else volume,
        kernel_radius=[0.1, 10],
        kernel=np.full((2, 2), rate),
        device=device,
        multiple_collection=multiple,
        time_step=dt,
        seed=seed,
    )


def _fixed(plan, draws):
    plan._buffers.tape = wp.array(draws, dtype=wp.float64, device=plan._device)
    plan._buffers.rng.zero_()


@pytest.mark.parametrize("ticket,k", [(0.24, 3), (0.25, 2)])
def test_fixed_rounding(device, ticket, k):
    """Match the standalone two-slot reference on the same pairing and ticket."""
    plan = _plan(device, [8, 2, 0], 2.25 / 8)
    _fixed(plan, [0.9, ticket])
    plan.step()
    out = plan.snapshot()
    np.testing.assert_array_equal(out.multiplicity, [[8 - 2 * k, 2, 0]])
    np.testing.assert_array_equal(out.masses[0, 1], [(1 + k), 2 * (1 + k)])
    np.testing.assert_array_equal(out.water, [[1, 1 + k, 0]])
    np.testing.assert_array_equal(out.charge, -out.water)

    class Fixed:
        def shuffle(self, pairs):
            assert pairs == [(0, 0)]

        def choice(self, n, size, replace):
            assert n == size == 2 and not replace
            return np.arange(n)

        def uniform(self, low, high, size):
            return np.full(size, ticket)

    radii, count = get_super_droplet_coagulation_step(
        np.array([1.0, 1.0, 0.0]),
        np.array([8.0, 2.0, 0.0]),
        np.full((2, 2), 2.25 / 8),
        np.array([0.1, 10]),
        1.0,
        1.0,
        Fixed(),
        multiple_collection=True,
    )
    np.testing.assert_array_equal(out.multiplicity[0], count)
    np.testing.assert_allclose(out.water[0], radii**3, rtol=1e-14)


@pytest.mark.parametrize(
    "a,b,k,expected",
    [
        (1, 1, 1, [0, 1]),
        (9, 3, 3, [1, 2]),
        (0.3, 0.1, 3, [0.05, 0.05]),
        (0.9, 0.3, 3, [0.15, 0.15]),
        (2**52 + 2, 2**51 + 0.5, 2, [1, 2**51 + 0.5]),
        (1e7, 0.3, 2, [1e7 - 0.6, 0.3]),
    ],
)
def test_exhaustion(device, a, b, k, expected):
    """Split exact products and preserve representable residuals."""
    plan = _plan(device, [a, b], volume=[a], dt=k)
    _fixed(plan, [0.9, 0.5])
    plan.step()
    out = plan.snapshot()
    np.testing.assert_array_equal(out.multiplicity, [expected])
    np.testing.assert_allclose(
        out.multiplicity[0] @ out.masses[0], [a + b, 2 * (a + b)], rtol=1e-15
    )
    assert out.water[0, 0] == (
        0 if expected[0] == 0 else (1 if a - k * b > 0.5 else k + 1)
    )


def test_resume(device):
    """Capture is inert and replay advances the same live random stream."""
    counts = np.ones((3, 301))
    plan = _plan(device, counts, 0.001)
    start = plan.checkpoint()
    if device == "cpu":
        with pytest.raises(ValueError, match="CUDA"):
            plan.capture()
    else:
        plan.capture()
    assert plan.checkpoint() == start
    plan.step()
    first = plan.checkpoint()
    assert first.rng != start.rng and first.particles != start.particles
    plan.step()
    second = plan.checkpoint()
    other = _plan(device, counts, 0.001, seed=15)
    other.restore(first)
    super_droplet_step_gpu(other, 1)
    assert other.checkpoint() == second
    plan.restore(first)
    plan.step()
    assert plan.checkpoint() == second
    for bad in (
        replace(first, rng=b""),
        _plan(device, counts, 0.002).checkpoint(),
        _plan(device, counts, 0.001, multiple=False).checkpoint(),
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            plan.restore(bad)
        assert plan.checkpoint() == second


@pytest.mark.parametrize(
    "a,b,rate,match",
    [
        (4, 2, 0.51, "capacity"),
        (2**53, 0.1, 2**-53, "transfer"),
        (4, 1, 1e308, "intensity"),
        (2**52, 2**51 + 0.5, 2**-51, "capacity"),
    ],
)
def test_reject(device, a, b, rate, match):
    """One bad box cancels writes and draws across all queued steps."""
    plan = _plan(device, [[1, 1], [a, b]], rate, volume=[rate, 1])
    before = plan.checkpoint()
    if device != "cpu":
        plan.capture()
    plan.step()
    super_droplet_step_gpu(plan, 0.01)
    with pytest.raises(ValueError, match=match):
        plan.check()
    assert plan.checkpoint() == before


def _wet(device, radii, counts, grid, table, volume, **options):
    material = (4 * np.pi / 3) * radii**3
    return PreparedSuperDroplets(
        SuperDropletState(
            counts,
            material[..., None] * 0.5,
            material * 0.5,
            np.sign(counts) * np.where(radii < 2, 1.0, -1.0),
        ),
        density=[1.0, 1.0],
        volume=volume,
        kernel_radius=grid,
        kernel=table,
        device=device,
        time_step=1,
        **options,
    )


@pytest.mark.parametrize("permutation", [[0, 1, 2], [2, 0, 1]])
def test_competing_bins(device, permutation):
    """One donor batch can feed only one of the two distinct collector bins."""
    grid = np.array([1.0, 2.0, 3.0, 5.0])
    table = np.zeros((4, 4))
    table[0, 2:] = table[2:, 0] = 1.0
    radius = np.array([[0.8, 2.8, 4.0]])[:, permutation]
    count = np.array([[100.0, 1.0, 1.0]])[:, permutation]
    plan = _wet(
        device, radius, count, grid, table, [40.0], multiple_collection=True
    )
    # Identity order of the six bin pairs. First cross intensity is 2.
    _fixed(plan, [0.99] * 5 + [0.5])
    plan.step()
    result = plan.snapshot()
    undo = np.argsort(permutation)
    np.testing.assert_array_equal(result.multiplicity[0, undo], [98, 1, 1])
    np.testing.assert_array_equal(result.charge[0, undo], [1, 1, -1])
    np.testing.assert_allclose(
        result.water[0, undo] * 2 / (4 * np.pi / 3),
        [0.8**3, 2.8**3 + 2 * 0.8**3, 4**3],
        rtol=2e-15,
    )


def test_same_bin_odd_and_single_default(device):
    """Five active slots imply ten pairs and two trials, so p=1."""
    plan = _plan(device, [1, 1, 0, 1, 1, 1], 0.2, multiple=False)
    start = plan.checkpoint()
    super_droplet_step_gpu(plan, 0)
    assert plan.checkpoint() == start
    super_droplet_step_gpu(plan, 1.1)
    with pytest.raises(ValueError, match="capacity"):
        plan.check()
    assert plan.checkpoint() == start
    plan.step()
    assert plan.snapshot().multiplicity.sum() == 3


@pytest.mark.stochastic
def test_cross_ensemble(device):
    """Compare to NumPy and an analytical mean for unequal bin sizes."""
    # Four donor slots compete for two collectors. Each cross trial has
    # intensity 4 * 8 / 16 = 2 at unit rate. Use 1.125 to exercise rounding.
    boxes = 512
    radii = np.tile([0.5] * 4 + [4.0] * 2, (boxes, 1))
    counts = np.tile([8.0] * 4 + [1.0] * 2, (boxes, 1))
    grid = np.array([1.0, 2.0, 3.0, 5.0])
    table = np.zeros((4, 4))
    table[:2, 2:] = table[2:, :2] = 1.125
    plan = _wet(
        device,
        radii,
        counts,
        grid,
        table,
        np.full(boxes, 16.0),
        multiple_collection=True,
    )
    plan.step()
    result = plan.snapshot()
    rng = np.random.default_rng(993)
    reference = np.array(
        [
            get_super_droplet_coagulation_step(
                r, c, table, grid, 16.0, 1.0, rng, multiple_collection=True
            )[1].sum()
            for r, c in zip(radii, counts, strict=True)
        ]
    )
    observed = result.multiplicity.sum(axis=1)
    for sample in (observed, reference):
        assert abs(sample.mean() - 29.5) < 6 * np.sqrt(2 * 0.25 * 0.75 / boxes)
        assert set(sample) == {28, 29, 30}
    assert abs(observed.mean() - reference.mean()) < 6 * np.sqrt(
        4 * 0.25 * 0.75 / boxes
    )
    np.testing.assert_allclose(
        (result.multiplicity * result.charge).sum(axis=1), 30.0
    )
    np.testing.assert_allclose(
        (result.multiplicity * result.water).sum(axis=1),
        (counts * radii**3).sum(axis=1) * 2 * np.pi / 3,
        rtol=1e-14,
    )


def test_validation_and_product_overflow(device):
    """Invalid free slots, shapes and unsupported laws fail before stepping."""
    radius = np.ones((1, 2))
    for table in (
        np.array([[1, 0], [1, 1]]),
        np.full((2, 2), np.nan),
        "brownian",
    ):
        with pytest.raises(ValueError):
            _wet(device, radius, radius, [1.0, 2.0], table, [1.0])
    with pytest.raises(ValueError, match="inactive"):
        _wet(
            device,
            radius,
            np.zeros_like(radius),
            [1.0, 2.0],
            np.ones((2, 2)),
            [1.0],
        )
    plan = PreparedSuperDroplets(
        SuperDropletState(
            radius, radius[..., None] * 1e308, 0 * radius, 0 * radius
        ),
        density=[1000.0, 1000.0],
        volume=[1.0],
        kernel_radius=[1.0, 2.0],
        kernel=np.ones((2, 2)),
        device=device,
        time_step=1.0,
    )
    start = plan.checkpoint()
    plan.step()
    with pytest.raises(ValueError, match="transfer"):
        plan.check()
    assert plan.checkpoint() == start


def _native_case(device, kernel, rate):
    """Two fixed tickets bracket a native pair's independently derived rate."""
    weights = np.array([[6.0, 2.0], [6.0, 2.0]])
    mass = 1000.0 * (4 * np.pi / 3) * np.tile([50e-9, 200e-9], (2, 1)) ** 3
    state = SuperDropletState(
        weights,
        (mass * 0.75)[..., None],
        mass * 0.25,
        np.tile([1.0, -1.0], (2, 1)),
    )
    # At intensity 2.5, tickets immediately below/above 0.5 resolve to
    # three/two. Alter volume slightly instead to use a common ticket.
    plan = PreparedSuperDroplets(
        state,
        density=[1000.0, 1000.0],
        volume=6 * rate / np.array([2.50001, 2.49999]),
        kernel_radius=[1e-9, 1e-6],
        kernel=kernel,
        time_step=1.0,
        device=device,
        multiple_collection=True,
    )
    _fixed(plan, [0.9, 0.5])
    plan.step()
    result = plan.snapshot()
    np.testing.assert_array_equal(result.multiplicity, [[1, 1], [2, 2]])
    np.testing.assert_array_equal(result.charge, [[2, 2], [1, 1]])
    np.testing.assert_allclose(
        (result.water * result.multiplicity).sum(1),
        (state.water * weights).sum(1),
        rtol=1e-14,
    )


def _particles():
    from particula.particles import ParticleData

    mass = 1000.0 * (4 * np.pi / 3) * np.array([50e-9, 200e-9]) ** 3
    return ParticleData(
        masses=mass[None, :, None],
        density=np.array([1000.0]),
        charge=np.array([[1.0, -1.0]]),
        population=np.array([[1.0, 1.0]]),
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )


def test_native_rates(device):
    """Native masks and fits use member physics before applying any weights."""
    from particula import dynamics as dyn
    from particula.gpu.kernels.super_droplet import SuperDropletKernel

    particle = _particles()
    kind = "particle_resolved"
    laws = {
        "brownian": dyn.BrownianCoagulationStrategy(kind),
        "sedimentation_sp2016": dyn.SedimentationCoagulationStrategy(kind),
        "turbulent_shear_st1956": dyn.TurbulentShearCoagulationStrategy(
            kind, 0.012, 1.17
        ),
        "van_der_waals": dyn.VanDerWaalsCoagulationStrategy(kind, 7e-21, 1.0),
    }
    fits = {
        "hard_sphere": dyn.HardSphereKernelStrategy,
        "dyachkov2007": dyn.CoulombDyachkov2007KernelStrategy,
        "gatti2008": dyn.CoulombGatti2008KernelStrategy,
        "gopalakrishnan2012": dyn.CoulombGopalakrishnan2012KernelStrategy,
        "chahl2019": dyn.CoulumbChahl2019KernelStrategy,
    }
    rates = {
        name: law.kernel(particle, 298.0, 101325.0)[0, 1]
        for name, law in laws.items()
    }
    for mask in (*range(1, 16), 16, 20, 24, 28):
        names = tuple(
            name
            for bit, name in [
                (1, "brownian"),
                (2, "charged_hard_sphere"),
                (4, "sedimentation_sp2016"),
                (8, "turbulent_shear_st1956"),
                (16, "van_der_waals"),
            ]
            if mask & bit
        )
        for fit in tuple(fits) if mask & 2 else ("hard_sphere",):
            if mask & 2:
                charged = dyn.ChargedCoagulationStrategy(kind, fits[fit]())
                rates["charged_hard_sphere"] = charged.kernel(
                    particle, 298.0, 101325.0
                )[0, 1]
            config = SuperDropletKernel(
                names,
                298.0,
                101325.0,
                0.012,
                1.17,
                fit,
                7e-21 if mask & 16 else None,
                1.0 if mask & 16 else None,
            )
            _native_case(device, config, sum(rates[name] for name in names))


def test_recompute_charged_after_growth(device):
    """After collection, use the product's wet radius, charge and mass."""
    from particula import dynamics as dyn
    from particula.gpu.kernels.super_droplet import SuperDropletKernel

    particle = _particles()
    law = dyn.ChargedCoagulationStrategy(
        "particle_resolved", dyn.HardSphereKernelStrategy()
    )
    initial = law.kernel(particle, 298.0, 101325.0)[0, 1]
    state = SuperDropletState(
        np.array([[10.0, 1.0]]),
        particle.masses * 0.75,
        particle.masses[:, :, 0] * 0.25,
        particle.charge,
    )
    plan = PreparedSuperDroplets(
        state,
        density=[1000.0, 1000.0],
        volume=[initial * 10 / 2.5],
        kernel_radius=[1e-9, 1e-6],
        kernel=SuperDropletKernel(
            ("charged_hard_sphere",), 298.0, 101325.0, 0.012, 1.17
        ),
        time_step=1.0,
        device=device,
        multiple_collection=True,
    )
    _fixed(plan, [0.9, 0.4, 0.9, 0.49])
    if device != "cpu":
        plan.capture()
    plan.step()
    particle.masses[0, 1] += 3 * particle.masses[0, 0]
    particle.charge[0, 1] += 3 * particle.charge[0, 0]
    revised = law.kernel(particle, 298.0, 101325.0)[0, 1]
    assert revised < initial * 0.98
    super_droplet_step_gpu(plan, initial * 10 / 2.5 * 2.48 / (7 * revised))
    result = plan.snapshot()
    np.testing.assert_array_equal(result.multiplicity, [[5, 1]])
    np.testing.assert_array_equal(result.charge, [[1, 4]])


def test_tiny_debit_and_fractional_split(device):
    """An adjacent one-collection residual survives, an odd subnormal fails."""
    a = np.nextafter(1.0, 2.0)
    plan = _plan(device, [a, 1.0], volume=[a])
    plan.step()
    np.testing.assert_array_equal(
        plan.snapshot().multiplicity, [[a - 1.0, 1.0]]
    )
    tiny = np.nextafter(0.0, 1.0)
    plan = _plan(device, [tiny, tiny], volume=[tiny])
    start = plan.checkpoint()
    plan.step()
    with pytest.raises(ValueError, match="transfer"):
        plan.check()
    assert plan.checkpoint() == start


def test_no_step_transfers(device, monkeypatch):
    """Submission never inspects host data or performs an explicit copy."""
    plan = _plan(device, [[8, 2], [6, 1]], 0.25, volume=[1.0, 2.0])
    if device != "cpu":
        plan.capture()

    def fail(*args, **kwargs):
        pytest.fail("unexpected transfer")

    with monkeypatch.context() as patch:
        patch.setattr(wp.array, "numpy", fail)
        patch.setattr(wp, "copy", fail)
        plan.step()
        super_droplet_step_gpu(plan, 0.1)
    plan.check()


def test_competition_keeps_original_trial_count(device):
    """After one success the last cross pair still represents two pairs."""
    radius = np.array([[0.5, 0.8, 2.5, 4.5, 4.75]])
    count = np.array([[8.0, 8.0, 1.0, 1.0, 1.0]])
    grid = np.arange(1.0, 6.0)
    table = np.zeros((5, 5))
    table[0, 1:] = table[1:, 0] = 1.0
    plan = _wet(
        device, radius, count, grid, table, [8.0], multiple_collection=True
    )
    # Identity permutation for all occupied bin pairs and both matchings.
    _fixed(plan, [0.99] * 20)
    plan.step()
    out = plan.snapshot()

    class Identity:
        def shuffle(self, pairs):
            assert pairs == [(0, 0), (0, 1), (0, 3), (1, 1), (1, 3), (3, 3)]

        def choice(self, n, size, replace):
            assert not replace
            return np.arange(size)

        def uniform(self, low, high, size):
            return np.full(size, 0.99)

    expected_radii, expected_counts = get_super_droplet_coagulation_step(
        radius[0],
        count[0],
        table,
        grid,
        8.0,
        1.0,
        Identity(),
        multiple_collection=True,
    )
    np.testing.assert_array_equal(expected_counts, [6, 6, 1, 1, 1])
    np.testing.assert_array_equal(out.multiplicity[0], expected_counts)
    np.testing.assert_allclose(
        out.water[0] * 2 / (4 * np.pi / 3), expected_radii**3, rtol=2e-15
    )
