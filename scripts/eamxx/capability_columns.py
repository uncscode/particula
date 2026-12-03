"""Controlled residence, cloud-encounter and removal experiments in SI units."""

import numpy as np
from particula.coupling.eamxx import activation_mask
from particula.coupling.eamxx_split import (
    SEED_MASS,
    advance_positions,
    cell_ids,
    exchange_material,
)
from particula.particles.properties.settling_velocity import (
    get_particle_settling_velocity,
)
from particula.particles.properties.slip_correction_module import (
    get_cunningham_slip_correction,
)


def slab_seconds(left, right, edges, dt):
    """Time an increasing linear trajectory spends between faces."""
    return (
        dt
        * np.maximum(
            0, np.minimum(right, edges[1:]) - np.maximum(left, edges[:-1])
        )
        / (right - left)
    )


def vapor_crossing():
    """Compare endpoint and face-crossing uptake with finite reservoirs."""
    edges = 80000.0 + 5 * np.array([0.0, 22.0, 47.0, 65.0, 81.0, 120.0])
    interfaces = edges.reshape(1, 1, -1)
    pm = (interfaces[..., 1:] + interfaces[..., :-1]) / 2
    forcing = pm, np.broadcast_to([0.0, 0.0, 2.5], (*pm.shape, 3))
    air = np.array([20.0, 30.0, 20.0, 25.0, 50.0])
    gas0 = np.array([0.15, 3.0, 0.05, 0.02, 0.1]) * 1e-9
    count = np.array([1e8])
    rate = 0.012
    # Starts at depth 5 m, descends at 0.5 m/s. Analytic crossing clock.
    exact_times = np.diff([0.0, 34.0, 84.0, 120.0, 152.0, 200.0])
    target = -np.expm1(-rate * exact_times) * gas0 * air
    rows = []
    for dt in (100, 50, 25):
        for mode in ("endpoint", "residence"):
            p = np.array([[2500.0, 2500.0, 80025.0]])
            gas = gas0.copy()
            solid = np.array([SEED_MASS])
            visits = np.zeros_like(air)
            for _ in range(200 // dt):
                next_p = advance_positions(p, forcing, forcing, dt, 25)
                if mode == "endpoint":
                    exposure = np.zeros_like(air)
                    exposure[cell_ids(next_p, interfaces)] = dt
                else:
                    exposure = slab_seconds(p[0, 2], next_p[0, 2], edges, dt)
                for k in np.flatnonzero(exposure):
                    solid, gas, _ = exchange_material(
                        np.array([k]),
                        count,
                        solid,
                        gas,
                        air,
                        exposure[k],
                        rate,
                        "occupied",
                    )
                visits += exposure
                p = next_p
            donors = (gas0 - gas) * air
            gain = float((solid[0] - SEED_MASS) * count[0])
            np.testing.assert_allclose(gain, donors.sum(), rtol=1e-14, atol=0)
            if mode == "residence":
                np.testing.assert_allclose(
                    visits, exact_times, atol=1e-10, rtol=0
                )
                np.testing.assert_allclose(donors, target, rtol=1e-12, atol=0)
            rows.append(
                dict(
                    step_s=dt,
                    mode=mode,
                    residence_s=visits.tolist(),
                    donor_kg=donors.tolist(),
                    particle_gain_kg=gain,
                    growth_relative_bias=gain / target.sum() - 1,
                    donor_relative_l1=float(
                        abs(donors - target).sum() / target.sum()
                    ),
                )
            )
    return dict(
        analytic_residence_s=exact_times.tolist(),
        analytic_donor_kg=target.tolist(),
        analytic_particle_gain_kg=float(target.sum()),
        runs=rows,
    )


def cloud_crossing(seed=None):
    """Move a two-size release through a known periodic supersaturated strip."""
    n = 1024
    # Each fine/coarse pair has the same starting point and a different weight.
    offset = (
        0.5 if seed is None else np.random.default_rng(seed).uniform(size=n)
    )
    x = np.repeat((np.arange(n) + offset) * 1000 / n, 2)
    radius = np.tile([30e-9, 150e-9], n)
    w = np.tile([2.0, 1.0], n)
    eligible = activation_mask(radius, np.full_like(x, 290.0))
    np.testing.assert_array_equal(eligible, np.tile([False, True], n))
    speed = 4.0
    results = []
    for dt in (50, 25, 10):
        end = np.zeros(len(x))
        crossed = np.zeros(len(x))
        ever = np.zeros(len(x), bool)
        for tick in range(250 // dt):
            left = x + tick * dt * speed
            right = left + dt * speed
            inside = ((right % 1000) >= 215) & ((right % 1000) < 365)
            end += dt * inside
            ever |= eligible & inside
            for offset in (0.0, 1000.0):
                crossed += (
                    np.maximum(
                        0,
                        np.minimum(right, offset + 365)
                        - np.maximum(left, offset + 215),
                    )
                    / speed
                )
        np.testing.assert_allclose(crossed, 37.5, rtol=0, atol=1e-12)
        true = w[eligible].sum()
        results.append(
            dict(
                step_s=dt,
                exact_s_per_particle=37.5,
                endpoint_rms_time_error_s=float(
                    np.sqrt(np.mean((end - crossed) ** 2))
                ),
                endpoint_ever_activated=float(w[ever].sum()),
                true_ever_activated=float(true),
                exact_activated_number_seconds=float(
                    w[eligible] @ crossed[eligible]
                ),
                endpoint_activated_number_seconds=float(
                    w[eligible] @ end[eligible]
                ),
            )
        )
    return dict(
        period_m=1000,
        cloud_interval_m=[215, 365],
        speed_m_s=speed,
        placement_seed=seed,
        supersaturation_percent=0.1,
        size_radius_nm=[30, 150],
        runs=results,
    )


def removal():
    """Integrate first surface contact and a prescribed rain hazard."""
    rho, mu, g = 1500.0, 1.8e-5, 9.80665
    r = np.array([0.1e-6, 8e-6])
    kn = 66e-9 / r
    slip = get_cunningham_slip_correction(kn)
    speed = get_particle_settling_velocity(r, rho, slip, mu, g, 1.2)
    # Independent Stokes drag vs buoyant weight balance.
    balance = (4 * np.pi / 3 * r**3 * (rho - 1.2) * g) / (
        6 * np.pi * mu * r / slip
    )
    np.testing.assert_allclose(speed, balance, rtol=1e-14)
    n = 8192
    initial = (np.arange(n) + 0.5) * 50 / n
    dry_mass = (4 * np.pi / 3) * r**3 * rho
    rain_rate = 0.005 / 3600  # m/s, monodisperse 1 mm drops at 4 m/s
    drop_radius = 0.0005
    drop_density = rain_rate / (4 * (4 * np.pi / 3) * drop_radius**3)
    efficiency = np.array([0.02, 0.6])
    rows = []
    for process in ("settling", "rain", "combined"):
        fall = np.zeros_like(speed) if process == "rain" else speed
        hazard = (
            drop_density
            * np.pi
            * (drop_radius + r) ** 2
            * (4 - fall)
            * efficiency
            if process != "settling"
            else np.zeros_like(r)
        )
        hit = np.full((n, 2), np.inf)
        np.divide(initial[:, None], fall, out=hit, where=fall > 0)
        residence = np.minimum(3600, hit)
        survival = np.exp(-hazard * residence)
        expected = np.stack(
            [
                (survival * (hit > 3600)).sum(axis=0),
                (survival * (hit <= 3600)).sum(axis=0),
                (1 - survival).sum(axis=0),
            ]
        )
        for dt in (100, 25):
            z = np.broadcast_to(initial[:, None], (n, 2)).copy()
            air = np.ones((n, 2))
            surface = np.zeros(2)
            wet = np.zeros(2)
            for _ in range(3600 // dt):
                time = np.full_like(z, dt)
                np.minimum(
                    time,
                    np.divide(
                        z, fall, out=np.full_like(z, np.inf), where=fall > 0
                    ),
                    out=time,
                )
                collected = air * (-np.expm1(-hazard * time))
                wet += collected.sum(axis=0)
                air -= collected
                z = np.maximum(0, z - fall * dt)
                deposit = z <= 0
                surface += np.where(deposit, air, 0).sum(axis=0)
                air[deposit] = 0
            ledger = np.stack([air.sum(axis=0), surface, wet])
            np.testing.assert_allclose(ledger, expected, atol=1e-8, rtol=1e-11)
            np.testing.assert_allclose(ledger.sum(axis=0), n, atol=1e-8, rtol=0)
            # Each size carries a different mixture of two labeled materials.
            material = dry_mass[:, None] * [[0.8, 0.2], [0.3, 0.7]]
            mass = ledger @ material
            np.testing.assert_allclose(
                mass.sum(axis=0), np.array([n, n]) @ material, rtol=1e-11
            )
            np.testing.assert_allclose(
                z,
                np.maximum(0, initial[:, None] - 3600 * fall),
                atol=2e-12,
                rtol=0,
            )
            rows.append(
                dict(
                    process=process,
                    step_s=dt,
                    air_surface_rain_number_fraction=(ledger / n).tolist(),
                    air_surface_rain_material_kg=mass.tolist(),
                    lambda_per_s=hazard.tolist(),
                )
            )
    return dict(
        radius_um=(r * 1e6).tolist(),
        settling_speed_m_s=speed.tolist(),
        free_fall_distance_m=(3600 * speed).tolist(),
        collector_efficiency=efficiency.tolist(),
        initial_number_each=n,
        duration_s=3600,
        runs=rows,
    )
