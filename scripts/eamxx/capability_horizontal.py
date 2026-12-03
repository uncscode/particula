"""Measure absolute and relative dispersion in filtered periodic shears."""

import numpy as np


def horizontal_dispersion():
    """Test horizontal closures on independent random-phase shears."""
    length, cells, amp, dt = 50000.0, 10, 3.0, 10.0
    wave = 2 * np.pi / 250
    ensemble, pairs = 96, 256
    clocks = [10, 40, 120, 300]
    mean_wind = np.array([2.0, 0.5])
    rng = np.random.default_rng(8103)
    # Infer the covariance scale and RMS speed from separate fine-grid samples.
    g = (np.arange(12800) + 0.5) * length / 12800
    train = amp * np.sin(wave * g + rng.uniform(0, 2 * np.pi, (32, 1)))
    spectrum = np.abs(np.fft.rfft(train, axis=1)) ** 2
    fitted_wave = np.argmax(spectrum.mean(axis=0)[1:]) + 1
    k = 2 * np.pi * fitted_wave / length
    fitted_amp = np.sqrt(2 * np.mean(train**2))
    coarse = np.abs(
        train.reshape(-1, cells, len(g) // cells).mean(axis=2)
    ).max()
    np.testing.assert_array_less(coarse, 1e-12)
    phases = rng.uniform(0, 2 * np.pi, (30, ensemble, 1, 1))
    pos = rng.uniform(0, length, (ensemble, pairs, 2, 2))
    pos[..., 1, :] = pos[..., 0, :] + [0, 2]
    # Follow a compact plume as well as the uniformly sampled background pairs.
    # Release width is independent of the member’s velocity field.
    plume_rng = np.random.default_rng(8106)
    centers = plume_rng.uniform(0, length, (ensemble, 1, 1, 2))
    plume = centers + plume_rng.normal(0, 10, (ensemble, 128, 2, 2))
    plume[..., 1, :] = plume[..., 0, :] + [0, 2]
    pos = np.concatenate((pos, plume), axis=1)
    output = {}
    moments = {}
    for mode in (
        "analytic",
        "fine6400",
        "fine12800",
        "resolved",
        "independent",
        "correlated",
    ):
        # Use unwrapped coordinates that move with the uniform resolved wind.
        p = pos.copy()
        state = np.random.default_rng(8104 if mode == "independent" else 8105)
        metrics = {}
        for tick, phase in enumerate(phases, start=1):
            axis = (tick - 1) % 2
            transverse = p[..., 1 - axis]
            if mode == "analytic":
                speed = amp * np.sin(wave * transverse + phase)
            elif mode.startswith("fine"):
                n = int(mode[4:])
                grid = (np.arange(n) + 0.5) * length / n
                profiles = amp * np.sin(wave * grid + phase[:, 0, :])
                f = (transverse % length) * n / length - 0.5
                i = np.floor(f).astype(int)
                frac = f - i
                member = np.arange(ensemble)[:, None, None]
                speed = (1 - frac) * profiles[member, i % n] + frac * profiles[
                    member, (i + 1) % n
                ]
            elif mode == "resolved":
                speed = 0.0
            elif mode == "independent":
                speed = fitted_amp * np.sin(
                    state.uniform(0, 2 * np.pi, transverse.shape)
                )
            else:
                speed = fitted_amp * np.sin(
                    k * transverse
                    + state.uniform(0, 2 * np.pi, (ensemble, 1, 1))
                )
            p[..., axis] += dt * speed
            time = int(tick * dt)
            if time in clocks:
                background = p[:, :pairs]
                pair = background[..., 1, :] - background[..., 0, :]
                cloud = p[:, pairs:].reshape(ensemble, -1, 2)
                relative = cloud - cloud.mean(axis=1, keepdims=True)
                width2 = np.sum(relative**2, axis=-1).mean(axis=1)
                # Each ensemble member has its own realization of the flow.
                ms = np.stack(
                    [
                        np.sum(
                            (background - pos[:, :pairs]) ** 2, axis=-1
                        ).mean(axis=(1, 2)),
                        np.sum(pair**2, axis=-1).mean(axis=1),
                        width2,
                    ]
                )
                rms = np.sqrt(ms.mean(axis=1))
                se = np.divide(
                    ms.std(axis=1, ddof=1),
                    2 * rms * np.sqrt(ensemble),
                    out=np.zeros(3),
                    where=rms > 0,
                )
                metrics[time] = dict(
                    absolute_rms_m=float(rms[0]),
                    pair_rms_m=float(rms[1]),
                    plume_rms_radius_m=float(rms[2]),
                    ensemble_standard_errors_m=se.tolist(),
                )
        output[mode] = metrics
        moments[mode] = np.array(
            [
                [
                    metrics[t][key]
                    for key in (
                        "absolute_rms_m",
                        "pair_rms_m",
                        "plume_rms_radius_m",
                    )
                ]
                for t in clocks
            ]
        )
    # Exact first-kick moment for pairs initially 2 m apart in y.
    oracle = np.sqrt(4 + (amp * dt) ** 2 * (1 - np.cos(wave * 2)))
    np.testing.assert_allclose(moments["analytic"][0, 1], oracle, rtol=0.005)
    np.testing.assert_allclose(
        moments["independent"][0, 1], np.hypot(2, amp * dt), rtol=0.02
    )
    np.testing.assert_allclose(
        moments["resolved"][:, :2], np.tile([0, 2], (4, 1)), atol=1e-13
    )
    np.testing.assert_allclose(
        moments["resolved"][:, 2], moments["resolved"][0, 2]
    )
    ref = moments["analytic"]
    fine_errors = [
        np.max(abs(moments[m] / ref - 1)) for m in ("fine6400", "fine12800")
    ]
    np.testing.assert_array_less(fine_errors[1], min(fine_errors[0], 0.015))
    np.testing.assert_array_less(
        10 * moments["fine12800"][0, 1], moments["independent"][0, 1]
    )
    return dict(
        domain_m=length,
        host_cells_per_axis=cells,
        resolved_wind_m_s=mean_wind.tolist(),
        epoch_s=dt,
        independent_flow_members=ensemble,
        pairs_per_member=pairs,
        plume_pairs_per_member=128,
        initial_plume_axis_standard_deviation_m=10,
        initial_pair_distance_m=2,
        training_wavelength_m=float(2 * np.pi / k),
        training_rms_velocity_m_s=float(fitted_amp / np.sqrt(2)),
        max_filtered_fluctuation_m_s=float(coarse),
        fine6400_and_12800_max_relative_rms_errors=fine_errors,
        analytic_first_pair_rms_m=float(oracle),
        runs=output,
    )
