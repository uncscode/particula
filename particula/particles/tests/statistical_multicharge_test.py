"""Tests for F03 multi-charge subgroup generalization beyond 4 subgroups/row."""

import numpy as np
import pytest
import warp as wp
from particula.gpu import (
    from_warp_statistical_particles,
    to_warp_statistical_particles,
)
from particula.gpu.statistical_transport import (
    WarpStatisticalParticleTransport,
)
from particula.particles import (
    ParticleData,
    StatisticalParticleData,
    StatisticalParticleTransport,
)
from particula.particles.statistical_archive import (
    load_statistical_particles,
    save_statistical_particles,
)
from particula.particles.statistical_transport_archive import (
    load_statistical_transport,
    save_statistical_transport,
)


def _make_multicharge_fixture(*, n_members=4000, max_charge=5, seed=31):
    """Build a multi-species population with size-correlated charge -k..+k."""
    rng = np.random.default_rng(seed)
    diam = rng.lognormal(np.log(140e-9), 0.35, n_members)
    vol = (np.pi / 6.0) * diam**3
    f_org = rng.beta(3.0, 2.0, n_members)
    f_so4 = 1.0 - f_org
    dry = vol * (f_org * 1400.0 + f_so4 * 1770.0)
    water = dry * 0.15
    # Size-correlated bipolar charge ladder: larger particles carry wider |q|.
    sigma_q = 0.6 + 2.2 * (diam / np.median(diam))
    raw_q = np.rint(rng.normal(0.0, sigma_q)).astype(int)
    charge = np.clip(raw_q, -max_charge, max_charge).astype(float)
    # Guarantee every charge level -max_charge..+max_charge is present.
    ladder = np.arange(-max_charge, max_charge + 1, dtype=float)
    charge[: len(ladder)] = ladder
    masses = np.column_stack([dry * f_org, dry * f_so4, water])
    return ParticleData(
        masses=masses[None],
        population=np.full((1, n_members), 1e3),
        charge=charge[None],
        density=np.array([1400.0, 1770.0, 1000.0]),
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )


def _charge_summary(fit: StatisticalParticleData) -> dict[int, float]:
    """Sum extensive represented particle count per exact integer charge."""
    box = fit.boxes[0]
    pkt = box.packet
    counts = box.weight[pkt["row"]] * pkt["count"]
    charges = pkt["charge"].astype(int)
    totals: dict[int, float] = {}
    for q, c in zip(charges, counts, strict=True):
        totals[int(q)] = totals.get(int(q), 0.0) + float(c)
    return totals


def test_neutral_and_legacy_v3_keep_four_subgroup_shares_shape(tmp_path):
    """Neutral fits keep the legacy (R, 3, S+1) shares layout unchanged."""
    rng = np.random.default_rng(7)
    n = 400
    diam = rng.lognormal(np.log(100e-9), 0.2, n)
    m = (np.pi / 6.0) * diam**3 * 1400.0
    resolved = ParticleData(
        masses=np.column_stack([m * 0.6, m * 0.4, m * 0.1])[None],
        population=np.full((1, n), 1e4),
        charge=np.zeros((1, n)),
        density=np.array([1400.0, 1770.0, 1000.0]),
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )
    fit = StatisticalParticleData.from_resolved(
        resolved, species=("organic", "sulfate"), water_index=2, capacity=16
    )
    assert fit.boxes[0].packet["shares"].shape == (16, 3, 3)
    path = tmp_path / "legacy_v3.npz"
    save_statistical_particles(path, fit)
    reloaded = load_statistical_particles(path)
    assert reloaded.boxes[0].packet["shares"].shape == (16, 3, 3)


def test_multicharge_ladder_fits_within_core_budget_and_preserves_correlation(
    tmp_path,
):
    """A -5..+5 multi-charge ladder preserves exact charge counts & correlation."""
    resolved = _make_multicharge_fixture(n_members=4000, max_charge=5)
    fit = StatisticalParticleData.from_resolved(
        resolved,
        species=("organic", "sulfate"),
        water_index=2,
        capacity=128,
        buffer_capacity=64,
        attempts=2,
    )
    box = fit.boxes[0]
    assert len(box.weight) <= 128
    by_row = np.bincount(box.packet["row"].astype(int))
    assert by_row.max() > 4
    assert box.packet["shares"].shape[1] == by_row.max() - 1

    # Exact net charge and exact count for EVERY charge state -5..+5.
    expected_net = float((resolved.population[0] * resolved.charge[0]).sum())
    assert fit.charge_inventory[0] == pytest.approx(expected_net, rel=1e-13)

    fitted_counts = _charge_summary(fit)
    for q in range(-5, 6):
        expected_q = float(
            resolved.population[0, resolved.charge[0] == q].sum()
        )
        assert fitted_counts.get(q, 0.0) == pytest.approx(expected_q, rel=1e-13)
    pos_count = sum(c for q, c in fitted_counts.items() if q > 0)
    neg_count = sum(c for q, c in fitted_counts.items() if q < 0)
    assert pos_count == pytest.approx(
        float(resolved.population[0, resolved.charge[0] > 0].sum()), rel=1e-13
    )
    assert neg_count == pytest.approx(
        float(resolved.population[0, resolved.charge[0] < 0].sum()), rel=1e-13
    )

    # Size-charge correlation: larger particles carry larger mean |q|.
    res_d = np.cbrt(
        (6.0 / np.pi)
        * (resolved.masses[0, :, :2] @ (1.0 / resolved.density[:2]))
    )
    median_d = np.median(res_d)
    res_small_q = np.mean(np.abs(resolved.charge[0, res_d <= median_d]))
    res_large_q = np.mean(np.abs(resolved.charge[0, res_d > median_d]))
    sg_d = box.packet["target"]
    sg_w = box.weight[box.packet["row"]] * box.packet["count"]
    sg_q = np.abs(box.packet["charge"])
    fit_small_q = np.average(
        sg_q[sg_d <= median_d], weights=sg_w[sg_d <= median_d]
    )
    fit_large_q = np.average(
        sg_q[sg_d > median_d], weights=sg_w[sg_d > median_d]
    )
    assert fit_large_q > fit_small_q
    assert fit_small_q == pytest.approx(res_small_q, rel=0.1)
    assert fit_large_q == pytest.approx(res_large_q, rel=0.1)

    # Disk archive round-trip preserves exact multi-charge state.
    path = tmp_path / "multicharge.npz"
    save_statistical_particles(path, fit)
    reloaded = load_statistical_particles(path)
    assert reloaded.charge_inventory[0] == pytest.approx(
        expected_net, rel=1e-13
    )
    assert _charge_summary(reloaded) == fitted_counts

    # Warp CPU (and CUDA if available) round-trip preserves multi-charge state.
    for device in ["cpu", "cuda:0"]:
        if device.startswith("cuda") and not wp.is_cuda_available():
            continue
        dev = to_warp_statistical_particles(fit, device=device)
        host = from_warp_statistical_particles(dev)
        assert host.charge_inventory[0] == pytest.approx(
            expected_net, rel=1e-13
        )


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_multicharge_transport_regroup_and_restart(tmp_path, backend):
    """Multi-charge (-5..+5) exchange, regroup and checkpoint stay within 512 rows."""
    if backend.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("requires physical CUDA")
    res_a = _make_multicharge_fixture(n_members=2000, max_charge=5, seed=41)
    res_b = _make_multicharge_fixture(n_members=2000, max_charge=5, seed=42)
    fit_a = StatisticalParticleData.from_resolved(
        res_a,
        species=("organic", "sulfate"),
        water_index=2,
        capacity=128,
        buffer_capacity=128,
        attempts=0,
    )
    fit_b = StatisticalParticleData.from_resolved(
        res_b,
        species=("organic", "sulfate"),
        water_index=2,
        capacity=128,
        buffer_capacity=128,
        attempts=0,
    )
    total_charge = fit_a.charge_inventory[0] + fit_b.charge_inventory[0]
    total_number = fit_a.population.sum() + fit_b.population.sum()

    session = StatisticalParticleTransport.from_populations(fit_a, fit_b)
    driver = (
        session
        if backend == "numpy"
        else WarpStatisticalParticleTransport(session, device=backend)
    )
    driver.exchange(0, 0.3)
    driver.regroup(1, target=0.5, threshold=5.0)
    driver.exchange(1, 0.2)

    cpu_after = driver if backend == "numpy" else driver.to_cpu()
    inv0 = cpu_after.get_inventory(0)
    inv1 = cpu_after.get_inventory(1)
    assert inv0["charge"] + inv1["charge"] == pytest.approx(
        total_charge, rel=1e-12
    )
    assert inv0["number"] + inv1["number"] == pytest.approx(
        total_number, rel=1e-12
    )
    assert len(cpu_after.get_row_members(0)) <= 256
    assert len(cpu_after.get_row_members(1)) <= 256

    if backend == "numpy":
        ckpt = tmp_path / "multicharge_transport.npz"
        save_statistical_transport(ckpt, cpu_after)
        reloaded = load_statistical_transport(ckpt)
        assert reloaded.get_inventory(1)["charge"] == pytest.approx(
            inv1["charge"], rel=1e-13
        )
        detached = reloaded.to_statistical_particles(1)
        assert detached.charge_inventory[0] == pytest.approx(
            inv1["charge"], rel=1e-13
        )


def test_multicharge_falls_back_to_charge_separated_rows_under_strict_cap():
    """Five charge states with capacity=5 and max_subgroups_per_row=4 fit cleanly."""
    n = 100
    masses = np.tile(np.array([1.0e-18, 0.5e-18, 0.1e-18]), (n, 1))
    charges = np.tile(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]), n // 5)
    resolved = ParticleData(
        masses=masses[None],
        population=np.full((1, n), 1e3),
        charge=charges[None],
        density=np.array([1400.0, 1770.0, 1000.0]),
        volume=np.array([1.0]),
        distribution_type="particle_resolved",
    )
    fit = StatisticalParticleData.from_resolved(
        resolved,
        species=("organic", "sulfate"),
        water_index=2,
        capacity=5,
        max_subgroups_per_row=4,
        attempts=2,
    )
    box = fit.boxes[0]
    assert len(box.weight) == 5
    by_row = np.bincount(box.packet["row"].astype(int))
    assert by_row.max() <= 4
    assert fit.charge_inventory[0] == pytest.approx(0.0, abs=1e-12)
    counts = _charge_summary(fit)
    for q in range(-2, 3):
        assert counts[q] == pytest.approx(20 * 1e3, rel=1e-13)


def test_invalid_max_subgroups_per_row_is_rejected():
    """Out-of-range max_subgroups_per_row raises ValueError cleanly."""
    resolved = _make_multicharge_fixture(n_members=100, max_charge=2)
    for bad in (3, 0, -1, 257, True):
        with pytest.raises(ValueError, match="max_subgroups_per_row"):
            StatisticalParticleData.from_resolved(
                resolved,
                species=("organic", "sulfate"),
                water_index=2,
                capacity=16,
                max_subgroups_per_row=bad,
            )
