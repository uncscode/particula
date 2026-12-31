# %%
"""Paired Oahu rising-layer experiment. Read pooled arrivals from results/."""

import csv
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from particula.dynamics.coagulation.particle_resolved_step import (
    _super_droplet as sd,
)
from particula.dynamics.coagulation.sedimentation_kernel import (
    get_sedimentation_kernel_sp2016,
)
from particula.particles.particle_data import ParticleData
from reference import M, air, citations, dp, dt, fall, growth, p0, pa, t0
from scipy.special import ndtri

ROOT = Path("results")
V0 = 8192 * 12000.0  # exact normalization of thousandths per m3 times 12 slides
C = 4 * np.pi / 3 * 1.0e-18
DS = 2160 * C
DW = 1000 * C
T0 = float(t0 + 1050 * dt)
P0 = float(p0 + 1050 * dp)
RD = 287.05
RV = 8.31446261815324 / M
EPS = RD / RV
G = 9.80665
CP = 1005.0
L = 2.501e6 - 2370 * (T0 - 273.15)


def sat(temperature):
    """Return Buck saturation vapor pressure in Pa for temperature in K."""
    tc = temperature - 273.15
    return 611.21 * np.exp((18.678 - tc / 234.5) * tc / (257.14 + tc))


def vapor(h, temperature, pressure):
    """Return vapor mixing ratio (kg/kg dry air) for fractional humidity."""
    e = h * sat(temperature)
    return EPS * e / (pressure - e)


def rh(q, temperature, pressure):
    """Recover fractional relative humidity from the vapor mixing ratio."""
    return pressure * q / (EPS + q) / sat(temperature)


def vol(m, temperature, q, pressure):
    """Return air volume in m³ at the current temperature and pressure."""
    return m * temperature * (RD + q * RV) / pressure


@lru_cache(None)
def population(wind, h, k, bg, conc, common=False):
    # k quantiles at each dry radius, split at both wet thresholds.
    """Pool the first crossings into integral dry salt and water groups."""
    ar = np.load(ROOT / f"entry{wind}.npz")
    d, n = ar["d"], ar["n"]
    rr = ar["r"][list(ar["levels"]).index(max(0, h))]
    if common:
        rr = np.where((ar["r"][0] > 0) & (ar["r"][2] > 0), rr, 0.0)
    cnt = np.zeros((d.size, k + 2))
    dry = np.zeros_like(cnt)
    water = np.zeros_like(cnt)
    if h >= 0:
        for i, di in enumerate(d):
            x = np.sort(rr[:, i][rr[:, i] > 0])
            if n[i] == 0 or not x.size:
                continue
            cuts = np.unique(
                np.r_[
                    np.arange(1, k) * len(x) // k, np.searchsorted(x, [40, 50])
                ]
            )
            for j, xx in enumerate(np.split(x, cuts)):
                if len(xx) == 0:
                    continue
                wt = len(xx) * n[i] * 12000.0
                np.testing.assert_(abs(wt - round(wt)) < 1.0e-3)
                cnt[i, j] = round(wt)
                dry[i, j] = di**3 * DS
                water[i, j] = ((xx**3).mean() - di**3) * DW
        np.testing.assert_(
            np.isclose(cnt.sum() / V0, (rr > 0).mean(0) @ n, rtol=1.0e-12)
        )
        np.testing.assert_(
            np.isclose(
                (cnt * dry).sum() / V0,
                (rr > 0).mean(0) @ (n * d**3 * DS),
                atol=1.0e-22,
            )
        )
        target = (np.maximum(rr**3 - d**3, 0) * DW).mean(0) @ n
        np.testing.assert_(abs((cnt * water).sum() / V0 - target) < 1.0e-20)
        for lim in [40, 50]:
            np.testing.assert_(
                (
                    abs(
                        cnt[(water / DW + dry / DS) >= lim**3].sum() / V0
                        - (rr >= lim).mean(0) @ n
                    )
                    < 1.0e-10
                )
            )
    bgr = 6 * np.exp(np.log(1.12) * ndtri((np.arange(bg) + 0.5) / bg))
    np.testing.assert_((conc * 1.0e6 * V0) % bg == 0)
    return (
        np.r_[np.full(bg, conc * 1.0e6 * V0 / bg), cnt.ravel()],
        np.column_stack(
            [
                np.r_[np.zeros(bg), dry.ravel()],
                np.r_[bgr**3 * DW, water.ravel()],
            ]
        ),
    )


def particle(count, mass):
    """Construct one Particula box with two masses per represented drop."""
    return ParticleData(
        masses=mass.reshape(1, -1, 2).copy(),
        population=count.reshape(1, -1).copy(),
        volume=np.array([V0]),
        charge=np.zeros((1, count.size)),
        density=np.array([2160.0, 1000.0]),
        distribution_type="particle_resolved",
    )


def coeffs():
    """Check the frozen growth factors and drag table against Particula."""
    es, mu, k, latent_heat, diffusivity = air(T0, P0)
    resistance = (
        pa.dynamics.get_thermal_resistance_factor(
            diffusivity, latent_heat, es, k, T0, M
        )
        / (RV * T0)
        - 1.0
    )
    growth_factor = diffusivity * es * 1e9 / (RV * T0)
    # The Stokes Reynolds number scales as density times radius cubed.
    rad = np.arange(0.001, 150.002, 0.01)
    vv = fall(rad, 0.0, T0, P0, 1.0)
    test = np.array([3.0, 6.0, 11.0, 18.0, 29.0, 48.0, 64.0])
    salt = np.array([0.0, 0.0, 2.0, 4.0, 7.0, 8.0, 11.0])
    vv1 = fall(test, salt, T0, P0, 1.0)
    np.testing.assert_allclose(speed(test, salt**3, vv), vv1, rtol=1e-5)
    np.testing.assert_allclose(sat(T0), es, rtol=1e-9)
    g = growth(test, np.maximum(salt, 1.0e-8), T0, P0, 1.001)
    hs = 1 - 1.08**3 * salt**3 / (test**3 - 1.1 * 1.08**3 * salt**3)
    np.testing.assert_allclose(
        growth_factor * (1.001 - hs) / test / (1 + resistance * hs),
        g,
        rtol=2.0e-10,
    )
    collision_rate = get_sedimentation_kernel_sp2016(
        test * 1e-6, vv1, calculate_collision_efficiency=False
    )
    np.testing.assert_allclose(
        collision_rate,
        np.pi * 1e-12 * (test[:, None] + test) ** 2 * abs(vv1[:, None] - vv1),
        rtol=1e-12,
    )
    return float(growth_factor), float(resistance), np.array(vv)


def speed(r, d3, tab):
    """Interpolate fall speed in m/s with a dry-core density correction."""
    re = np.cbrt(r**3 + 1.16 * d3)
    x = np.maximum((re - 0.001) * 100.0, 0.0)
    i = x.astype(np.intp)
    return (
        (tab[i] + (x - i) * (tab[i + 1] - tab[i])) * re / np.maximum(r, 1.0e-8)
    )


def kernel(radius_a, radius_b, v, u, eff):
    # Long-type sensitivity, sizes in um. No bounce or breakup.
    """Return swept volume per second for two wet radii in µm."""
    a = np.maximum(radius_a, radius_b)
    b = np.minimum(radius_a, radius_b)
    e = np.where(
        a >= 50.0,
        1.0,
        np.minimum(
            1.0, 4.5e-4 * a * a * np.maximum(0.0, 1 - 3.0 / np.maximum(b, 3.0))
        ),
    )
    return (
        np.pi * 1.0e-12 * (radius_a + radius_b) ** 2 * np.abs(v - u) * e * eff
    )


def check_native(tab):
    # Independent Particula _propose replay, with a full kernel in a small box.
    """Check the paired update against a small native Particula box."""
    counts, mass = population(40, 0, 4, 512, 50)
    use = np.r_[
        np.arange(0, 512, 10), np.flatnonzero(counts[512:] > 0)[::3] + 512
    ]
    c, m = counts[use], mass[use]
    r = np.cbrt(m[:, 0] / DS + m[:, 1] / DW)
    v = speed(r, m[:, 0] / DS, tab)
    f = sd._factor(len(r))
    e = kernel(r, r[:, None], v, v[:, None], 1.0)
    np.testing.assert_allclose(
        e,
        get_sedimentation_kernel_sp2016(
            r * 1e-6,
            v,
            collision_efficiency=lambda s, large: 1.0
            if large >= 50e-6
            else min(1.0, 4.5e8 * large * large * max(0.0, 1.0 - 3e-6 / s)),
        ),
        atol=1e-24,
        rtol=1e-10,
    )
    h = 0.8 * V0 / (e.max() * c.max() * f)
    events = 0
    for seed in range(24):
        rng = np.random.default_rng(seed)
        oracle = sd._propose(
            particle(c, m),
            temperature=T0,
            pressure=P0,
            h=h,
            rng=rng,
            kernel=lambda i, j: e[i, j],
            kernel_bound=float(e.max()),
        )
        box = particle(c, m)
        rng = np.random.default_rng(seed)
        pairs = sd._matching(rng.permutation(len(c)))
        a, b = pairs.T
        p = (
            sd._rates(
                kernel(r[a], r[b], v[a], v[b], 1.0),
                np.maximum(c[a], c[b]),
                f,
                V0,
            )
            * h
        )
        chosen = pairs[sd._accepted(p, rng.random(len(p)))]
        loss, ties = sd._collect(box, chosen)
        events += len(chosen)
        np.testing.assert_(loss == oracle.diagnostics.represented_loss)
        np.testing.assert_array_equal(
            box.population, oracle.particle.population
        )
        np.testing.assert_array_equal(box.masses, oracle.particle.masses)
    np.testing.assert_(events > 0)
    print(
        "Particula native proposal parity",
        events,
        "events across 24 matchings",
        flush=True,
    )


# %%


def _winds(seq, seconds, turbulence):
    noises = np.random.default_rng([7231, seq]).normal(size=seconds + 1)
    amp = np.exp(-1 / 40.0)
    for i in range(1, len(noises)):
        noises[i] = amp * noises[i - 1] + np.sqrt(1 - amp**2) * noises[i]
    draft = 0.4 + (0.15 * noises if turbulence else 0.0 * noises)
    return draft


def _radii(m):
    """Return wet radius in µm and dry volume divided by 4π/3."""
    d3 = m[:, :, 0] / DS
    return np.cbrt(d3 + m[:, :, 1] / DW), d3


def _collision_stepper(
    box, c, m, seq, tab, step, eff, native, losses, n_events
):
    """Share a permutation across treatments or use native active pairs."""
    b, slots = c.shape
    factor = sd._factor(slots)
    offsets = slots * np.arange(b)[:, None]
    rng = np.random.default_rng([591266, seq])

    def collide(r, v, pmax, volume, temperature, pressure):
        if native:
            np.testing.assert_(b == 1)
            box.volume[0] = volume[0]
            rm = r.max()
            vm = v.max()
            vl = tab[max(0, int((0.6 * rm - 0.001) * 100))]
            bound = float(
                np.pi * 1e-12 * rm**2 * max(2.56 * vm, 4 * (vm - vl)) * eff
            )

            def native_kernel(i, j, r=r, v=v):
                return kernel(r[0, i], r[0, j], v[0, i], v[0, j], eff)

            prop = sd._propose(
                box,
                temperature=float(temperature[0]),
                pressure=float(pressure[0]),
                h=step,
                rng=rng,
                kernel=native_kernel,
                kernel_bound=bound,
            )
            c[:] = prop.particle.population
            m[:] = prop.particle.masses
            losses[0] += prop.diagnostics.represented_loss
            n_events[0] += prop.diagnostics.accepted
            pmax = max(pmax, prop.diagnostics.max_probability)
        else:
            # Certify every possible match before sampling. If both radii exceed
            # 0.6 R, even a pure water smaller drop falls at least at v(0.6 R).
            # Otherwise the sum of radii is at most 1.6 R.
            rm = r.max()
            vm = v.max()
            vl = tab[max(0, int((0.6 * rm - 0.001) * 100))]
            limit = (
                np.pi
                * 1.0e-12
                * rm**2
                * max(2.56 * vm, 4 * (vm - vl))
                * eff
                * factor
                * c.max()
                * step
                / volume.min()
            )
            np.testing.assert_(limit < 1.0, limit)
            pairs = sd._matching(rng.permutation(slots))
            i, j = pairs.T
            collision_rate = kernel(r[:, i], r[:, j], v[:, i], v[:, j], eff)
            a, bw = c[:, i], c[:, j]
            rate = sd._rates(collision_rate, np.maximum(a, bw), factor, V0)
            prob = np.where(
                (a > 0) & (bw > 0), rate * (step * V0 / volume[:, None]), 0.0
            )
            # Empty pairs never collide. Share draws across treatments.
            np.testing.assert_(prob.max() <= limit + 1e-14)
            pmax = max(pmax, prob.max())
            np.testing.assert_(pmax <= 1.0, pmax)
            accept = sd._accepted(prob, rng.random(len(pairs))[None, :])
            if accept.any():
                group, idx = np.nonzero(accept)
                chosen = pairs[idx] + offsets[group]
                lost = np.minimum(a[group, idx], bw[group, idx]).astype(
                    np.int64
                )
                loss, _ = sd._collect(box, chosen)
                np.testing.assert_(loss == int(lost.sum()))
                np.add.at(losses, group, lost)
                np.add.at(n_events, group, 1)
        return pmax

    return collide


def _initial_box(wind, levels, k, bg, conc, common, salt_scale):
    """Stack treatment populations and return views of counts and masses."""
    initial = [population(wind, h, k, bg, conc, common) for h in levels]
    count = np.stack([x[0] for x in initial])
    if salt_scale != 1:
        count[:, bg:] = np.rint(count[:, bg:] * salt_scale)
    mass = np.stack([x[1] for x in initial])
    b, slots = count.shape
    np.testing.assert_(slots % 2 == 0)
    box = particle(count, mass)
    c = box.population.reshape(b, slots)
    m = box.masses.reshape(b, slots, 2)
    m[c == 0] = 0.0
    return box, c, m


def _exporter(c, m, out, exits, exported_n, tag_out, flux):
    """Track moving-bottom and collector exits without double counting."""

    def export(num, isfall, r):
        removed = num * m[:, :, 1]
        out[:, 0] += (num * m[:, :, 0]).sum(1)
        out[:, 1] += removed.sum(1)
        exits[:] += num.sum(1, dtype=np.int64)
        flux[:, isfall] += (removed * (r >= 50)).sum(1)
        exported_n[:] += (num * (r >= 50)).sum(1)
        tag_out[:] += (removed * (r >= 50) * (m[:, :, 0] > 0)).sum(1)
        c[:] -= num
        m[c == 0] = 0.0

    return export


def simulate(
    constants,
    wind,
    seq,
    mode,
    seconds=900,
    step=0.5,
    k=4,
    bg=512,
    conc=50,
    levels=(0, 850, 1021, -1),
    eff=1.0,
    salt_scale=1,
    native=False,
    common=False,
    cut=70.0,
):
    """Advance independent layers with paired random draws."""
    growth_factor, resistance, tab = constants
    begin = time.monotonic()
    box, c, m = _initial_box(wind, levels, k, bg, conc, common, salt_scale)
    b = len(levels)
    turbulence = mode in ["gust", "mix"]
    collision = mode in ["closed", "gust", "mix"]
    spec = mode == "forced"
    temperature = np.full(b, T0)
    pressure = np.full(b, P0)
    q = vapor(1.001 if spec else 1.0, temperature, pressure)
    ma = V0 / vol(1.0, temperature, q, pressure)
    volume = np.full(b, V0)
    gm = ma * q
    h_air = np.zeros(b)

    salt0 = (m[:, :, 0] * c).sum(1)
    water0 = gm + (m[:, :, 1] * c).sum(1)
    entering = np.zeros(b)
    init_num = c.sum(1, dtype=np.int64)
    losses = np.zeros(b, dtype=np.int64)
    exits = np.zeros(b, dtype=np.int64)
    out = np.zeros((b, 2))
    flux = np.zeros((b, 2))
    exported_n = np.zeros(b)
    tag_out = np.zeros(b)
    first = np.full(b, np.nan)
    first_mass = np.full(b, np.nan)
    n_events = np.zeros(b, int)
    pmax = 0.0
    rows = []
    draft = _winds(seq, seconds, turbulence)
    collide = _collision_stepper(
        box, c, m, seq, tab, step, eff, native, losses, n_events
    )
    smax = np.full(b, -1.0)
    smin = np.full(b, 10.0)
    min_drop = 100.0

    export = _exporter(c, m, out, exits, exported_n, tag_out, flux)

    def snapshot(time_s, r, save):
        nonlocal first, first_mass
        driz = r >= 50
        n50 = (c * driz).sum(1) / V0
        first = np.where(
            np.isnan(first) & ((n50 + exported_n / V0) >= 1.0), time_s, first
        )
        mass50 = (m[:, :, 1] * c * driz).sum(1)
        yield50 = (mass50 + flux.sum(1)) * 1e6 / V0
        first_mass = np.where(
            np.isnan(first_mass) & (yield50 >= 0.01), time_s, first_mass
        )
        if not save:
            return
        tag = ((m[:, :, 0] > 0) * m[:, :, 1] * c * driz).sum(1) + tag_out
        excess = rh(q, temperature, pressure) - 1
        err_water = (
            abs(gm + (m[:, :, 1] * c).sum(1) + out[:, 1] - water0 - entering)
            / water0
        )
        err_salt = abs((m[:, :, 0] * c).sum(1) + out[:, 0] - salt0) / np.where(
            salt0 > 0, salt0, 1.0
        )
        distinct = np.array([sum(map(int, row)) for row in c], dtype=np.int64)
        np.testing.assert_((distinct + losses + exits == init_num).all())
        np.testing.assert_(
            (err_water < 1.0e-10).all() and (err_salt < 1.0e-10).all()
        )
        np.testing.assert_(
            np.isfinite(m).all() and np.min(m) >= 0 and np.min(c) >= 0
        )
        for j, lev in enumerate(levels):
            rows.append(
                dict(
                    wind=wind,
                    seed=seq,
                    mode=mode,
                    seconds=time_s,
                    step=step,
                    k=k,
                    bg=bg,
                    conc=conc,
                    eff=eff,
                    salt_scale=salt_scale,
                    level=lev,
                    altitude=1050 + h_air[j],
                    T=temperature[j],
                    P=pressure[j],
                    vol_ratio=volume[j] / V0,
                    s_pct=100 * excess[j],
                    maxS_pct=smax[j] * 100,
                    minS_pct=smin[j] * 100,
                    lwc_gm3=(m[:, :, 1] * c).sum(1)[j] * 1e3 / volume[j],
                    n40=(c[j] * (r[j] >= 40)).sum() / V0,
                    n50=n50[j],
                    all50=n50[j] + exported_n[j] / V0,
                    suspended_mg=mass50[j] * 1e6 / V0,
                    bottom_mg=flux[j, 1] * 1e6 / V0,
                    collector_mg=flux[j, 0] * 1e6 / V0,
                    total_mg=yield50[j],
                    tag_mg=tag[j] * 1e6 / V0,
                    onset=first[j],
                    onset_mass=first_mass[j],
                    events=n_events[j],
                    mergers_m3=losses[j] / V0,
                    salt_ug=salt0[j] * 1e9 / V0,
                    water_err=err_water[j],
                    salt_err=err_salt[j],
                    pmax=pmax,
                )
            )

    r, d3 = _radii(m)
    smax[:] = smin[:] = rh(q, temperature, pressure) - 1
    snapshot(0, r, True)
    for it in range(round(seconds / step)):
        t = it * step
        w = draft[int(t)]
        z = w * step
        h_air += z
        pressure *= np.exp(-G * z / (RD * temperature * (1 + 0.61 * q)))
        temperature -= G * z / CP
        if mode == "mix":
            fresh = ma * np.expm1(0.0008 * max(z, 0.0))
            added = fresh * vapor(0.99, temperature, pressure)
            gm += added
            entering += added
            ma += fresh
            q = gm / ma
        # After dry ascent, update squared radius and heat the same air.
        excess = (
            np.full(b, 0.001) if spec else rh(q, temperature, pressure) - 1.0
        )
        ok = c > 0
        u = np.where(ok, r, 1.0)
        hs = 1.0 - 1.08**3 * d3 / (u**3 - 1.1 * 1.08**3 * d3)
        r2 = u * u + 2 * step * growth_factor * (1.0 + excess[:, None] - hs) / (
            1.0 + resistance * hs
        )
        np.testing.assert_((r2 > 0).all())
        new = np.where(ok, (r2 * np.sqrt(r2) - d3) * DW, 0.0)
        diff = ((new - m[:, :, 1]) * c).sum(1)
        m[:, :, 1] = new
        gm -= diff
        temperature += L * diff / (CP * ma)
        if spec:
            q = vapor(1.001, temperature, pressure)
            entering += ma * q - gm
            gm = ma * q
        else:
            q = gm / ma
        volume = vol(ma, temperature, q, pressure)
        actual = rh(q, temperature, pressure) - 1
        smax = np.maximum(smax, actual)
        smin = np.minimum(smin, actual)
        r = np.where(ok, np.sqrt(r2), 0.0)
        min_drop = min(min_drop, np.min(r[ok]))
        v = speed(r, d3, tab)
        # Perfectly mixed bottom of the rising layer, swept relative to the air.
        export(np.rint(c * (-np.expm1(-v * step / 200.0))), 1, r)
        if (r >= cut).any():
            export(c * (r >= cut), 0, r)
        if collision:
            pmax = collide(r, v, pmax, volume, temperature, pressure)
        r, d3 = _radii(m)
        if (r >= cut).any():
            export(c * (r >= cut), 0, r)
            r, d3 = _radii(m)
        end = (it + 1) * step
        snapshot(end, r, end % 60 == 0 or end == seconds)
    print(
        wind,
        seq,
        mode,
        step,
        bg,
        eff,
        seconds,
        "runtime",
        round(time.monotonic() - begin, 2),
        "min radius",
        round(min_drop, 3),
        "max probability",
        round(pmax, 3),
        "events",
        n_events.tolist(),
        "mg",
        np.round([x["total_mg"] for x in rows[-len(levels) :]], 6),
        flush=True,
    )
    return rows


def save(path, rows):
    """Write one time series with a row per treatment and sample time."""
    with open(path, "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    trials = json.loads(Path(__file__).with_name("cases.json").read_text())
    with citations.collect(
        label="Particula gravitational collection, Oahu"
    ) as rep:
        const = coeffs()
        check_native(const[2])
        for group, cases in trials.items():
            dest = ROOT / group
            dest.mkdir(exist_ok=False)
            for j, cfg in enumerate(cases):
                save(dest / f"{j:04d}.csv", simulate(const, **cfg))
    rep.cite().save(str(ROOT / "cloud-methods.json"))
