"""Which measurements distinguish two otherwise comparable EC populations?"""

from dataclasses import replace

import numpy as np
import polars as pl
from constraints import (
    RHO_EC,
    RHO_HOST,
    comparators,
    population,
    spectra,
    states,
)
from estimator import fit
from evidence import pooled
from flight import assign, flights, fraction, profile_pair
from geometry import mass_table
from particula.particles import get_mixing_state_index
from scipy.special import entr

BANDS = (200, 300, 400, 500)
CORES = tuple(range(40, 301, 10))
GLOBAL = dict(moment_group=())
TESTS = {
    "images": ("image", {}),
    "core_spectrum": ("core", {}),
    "binary": ("entropy", {}),
    "d43_only": ("d4", dict(group=())),
    "mass": ("mass", {}),
    "mass_shared_cdf": ("mass", dict(common_cdf=True)),
    "mass_radial": ("mass_moment", {}),
    "mass_binary": ("mass_entropy", {}),
    "mass_both": ("both", {}),
    "five_both": ("both", dict(group=BANDS)),
    "mass_core": ("mass_core", {}),
    "mass_d43": ("d4", GLOBAL),
    "five_mass": ("mass", dict(group=BANDS)),
    "five_d43": ("d4", dict(group=BANDS, **GLOBAL)),
    "five_binary": ("mass_entropy", dict(group=BANDS)),
    "three_d43": ("d4", dict(group=(250, 400), **GLOBAL)),
    "two_d43": ("d4", dict(group=(316.23,), **GLOBAL)),
    "d43_per_bin": ("d4", {}),
    "mass_d5": ("d5", GLOBAL),
    "mass_d6": ("d6", GLOBAL),
    "joint": ("joint", {}),
    "joint_radial": ("joint_moment", {}),
}
HEADLINE = ("mass", "mass_d43", "mass_binary", "joint")
ALL = ("images", "core_spectrum", "five_mass", "five_d43", *HEADLINE)


def setup(tables, frac=0.005):
    """The reference mass is a unit conversion unless fixed=True."""
    obs = flights(tables)
    pop = population(pooled(tables["sizes"]), tables["offset"], frac)
    pop = replace(pop, weights=obs.by_size.sum(axis=0))
    assert np.isclose(pop.weights.sum(), 1) and np.all(
        pop.weights <= pop.capacity
    )
    return pop, obs


def measures(p, grid, x):
    """Mass diameter, two-species mixing index and normalized mixing entropy."""
    i, c, _ = grid
    rest = np.maximum(
        p.capacity - np.bincount(i, weights=x, minlength=len(p.weights)), 0
    )
    weights = np.maximum(x, 0)
    e = RHO_EC * np.r_[c**3 * weights, 0 * rest]
    h = (
        RHO_HOST
        * np.r_[(p.diameter[i] ** 3 - c**3) * weights, p.diameter**3 * rest]
    )
    m = np.column_stack([e, h])
    positive = e + h > 0
    entropy = (e[positive] + h[positive]) @ entr(
        m[positive] / (e + h)[positive, None]
    ).sum(axis=1)
    index = get_mixing_state_index(m * np.pi / 6 * 1e-24)
    total = m.sum()
    gamma = entr(m.sum(axis=0) / total).sum()
    assert abs(index - np.expm1(entropy / total) / np.expm1(gamma)) < 1e-7
    return (
        float(weights @ c**4 / (weights @ c**3)),
        float(index),
        float(entropy / e.sum()),
    )


def liu_fraction(ratio):
    """Liu et al. (2017), supplement Eqs. 4–5. Endpoint convention explicit."""
    return np.where(
        ratio <= 1.5, 0.0, np.where(ratio >= 3.0, 1.0, 0.57 * ratio - 0.74)
    )


class Study:
    """Store reduced results and the sparse populations behind key bounds."""

    def __init__(self, tables):
        self.tables = tables
        self.p, self.obs = setup(tables)
        self.grid = states(self.p, CORES, step=0.025, cap=0.875)
        self.extra = assign(self.p, self.grid, self.obs)
        self.spectra = {}
        self.rows = []
        self.witness = []
        self.assigned = []
        self.certificates = []
        self.checks = []
        self.transfer = []

    def run(
        self,
        label,
        values,
        tests=HEADLINE,
        *,
        wave=550,
        grid=None,
        p=None,
        extra="default",
        other=None,
        keep=False,
        **settings,
    ):
        """Optimize a separate pair for each hypothetical measurement design."""
        if grid is None:
            grid = self.grid
        if p is None:
            p = self.p
        if isinstance(extra, str):
            extra = self.extra
            assert grid is self.grid
        high = values[:, 0]
        low = high if other is None else other[:, 0]
        for key in tests:
            kind, opt = TESTS[key] if isinstance(tests, tuple) else tests[key]
            aux = []
            try:
                a, b, t = profile_pair(
                    p,
                    grid,
                    values,
                    kind,
                    extra,
                    other=other,
                    save=aux,
                    **opt,
                    **settings,
                )
            except ValueError as error:
                if str(error) != "infeasible population":
                    raise
                self.rows.append(
                    dict(case=label, wave_nm=wave, test=key, feasible=False)
                )
                continue
            ma, mb = measures(p, grid, a), measures(p, grid, b)
            z1, z2 = t * (a @ high), t * (b @ low)
            if other is None and z1 - z2 < -1e-6:
                raise ArithmeticError("negative width")
            if kind in ("mass_entropy", "entropy", "both") and not opt.get(
                "precision"
            ):
                assert abs(ma[1] - mb[1]) < 1e-6
            if (
                kind in ("d4", "both")
                and not opt.get("window")
                and not opt.get("precision")
            ):
                assert abs(ma[0] - mb[0]) < 1e-4
            if settings.get("base_settings", {}).get("external"):
                assert (
                    min(ma[0], mb[0]) >= 185 - 1e-5
                    and max(ma[0], mb[0]) <= 205 + 1e-5
                )
            self.rows.append(
                dict(
                    case=label,
                    wave_nm=wave,
                    test=key,
                    feasible=True,
                    ec_fraction=fraction(p, t),
                    mac_a=z1,
                    mac_b=z2,
                    width=z1 - z2,
                    d43_a=ma[0],
                    d43_b=mb[0],
                    chi_a=ma[1],
                    chi_b=mb[1],
                    entropy_a=ma[2],
                    entropy_b=mb[2],
                )
            )
            if keep and key in ALL:
                self.save(key, wave, grid, p, a, b, t, aux)

    def save(self, key, wave, grid, p, a, b, t, aux):
        """Report channels for the SAME pair, and assignments to each flight."""
        i, c, u = grid
        for w, arr in self.spectra.items():
            self.transfer.append(
                dict(
                    test=key,
                    optimized_nm=wave,
                    evaluated_nm=w,
                    high=t * (a @ arr[:, 0]),
                    low=t * (b @ arr[:, 0]),
                    signed_difference=t * ((a - b) @ arr[:, 0]),
                )
            )
        if wave != 550:
            return
        cells = np.unique(np.column_stack([i, c]), axis=0)
        flights_id, j = np.where(
            self.obs.by_size[:, cells[:, 0].astype(int)] > 0
        )
        for side, x, y in zip(("A", "B"), (a, b), aux, strict=True):
            for k in np.flatnonzero(x > 1e-12):
                self.witness.append(
                    dict(
                        test=key,
                        side=side,
                        d_nm=p.diameter[i[k]],
                        core_nm=c[k],
                        u=u[k],
                        carrier_share=x[k],
                        ec_share=t * x[k] * (c[k] / p.equivalent) ** 3,
                        mac_share=t * x[k] * self.spectra[wave][k, 0],
                    )
                )
            for k in np.flatnonzero(y > 1e-12):
                idx, diam = cells[j[k]]
                self.assigned.append(
                    dict(
                        test=key,
                        side=side,
                        flight=(15, 17, 18, 19, 21, 23)[flights_id[k]],
                        d_nm=p.diameter[int(idx)],
                        core_nm=diam,
                        carrier_share=y[k],
                    )
                )

    def primary(self):
        """Compare exact and approximate summaries at several wavelengths."""
        for wave in (550, 405, 870):
            self.spectra[wave] = spectra(self.p, self.grid, wave)
        for wave, v in self.spectra.items():
            self.run("nominal", v, tuple(TESTS), wave=wave, keep=True)
            self.run(
                "channel",
                v,
                {
                    f"mac_{w}": ("channel", dict(channel=y[:, 0]))
                    for w, y in self.spectra.items()
                    if w != wave
                },
                wave=wave,
            )
            for bands, name in [(None, "all"), (BANDS, "five")]:
                coef, offset, radius, a, b = fit(
                    self.p, self.grid, v, self.extra, bands
                )
                target = next(
                    row["width"]
                    for row in self.rows
                    if row["wave_nm"] == wave
                    and row["case"] == "nominal"
                    and row["test"]
                    == ("mass_d43" if bands is None else "five_d43")
                )
                assert abs(2 * radius - target) < 1e-5
                for j, value in enumerate(np.r_[coef, offset, radius]):
                    self.certificates.append(
                        dict(wave_nm=wave, bands=name, term=j, value=value)
                    )
            print(
                f"nominal {wave} nm and both dual checks complete", flush=True
            )

    def measurement(self):
        v = self.spectra[550]
        tests = {}
        for group, tag in [(None, "bins"), (BANDS, "five")]:
            for tol in (5, 9, 10, 15, 20, 35):
                tests[f"{tag}_{tol}nm"] = (
                    "d4",
                    dict(group=group, precision=tol, **GLOBAL),
                )
            for tol in (0.05, 0.1, 0.2, 0.4):
                tests[f"{tag}_entropy_{tol}"] = (
                    "mass_entropy",
                    dict(group=group, precision=tol),
                )
            for bounds in ((80, 300), (110, 300), (80, 250)):
                tests[f"{tag}_{bounds[0]}_{bounds[1]}"] = (
                    "d4",
                    dict(group=group, window=bounds, **GLOBAL),
                )
            tests[f"{tag}_noisy"] = (
                "d4",
                dict(
                    group=group,
                    mass_error=0.2,
                    precision=10,
                    window=(80, 300),
                    **GLOBAL,
                ),
            )
        self.run("precision", v, tests)
        for f in (0.005, 0.01, 0.02):
            p, _ = setup(self.tables, f)
            y = v * (self.p.equivalent / p.equivalent) ** 3
            for level in ("bulk", "count", "size", "image", "flight"):
                opts = dict(level=level if level != "flight" else "image")
                self.run(
                    f"{level}_{f}",
                    y,
                    ("images", "mass", "mass_d43"),
                    p=p,
                    extra=self.extra if level == "flight" else None,
                    fixed=True,
                    base_settings=opts,
                )
        bulk = mass_table(self.tables)
        mass_reading = assign(self.p, self.grid, self.obs, bulk=bulk)
        for name, options in [
            ("bulk_s4", dict(extra=mass_reading)),
            ("no_location", dict(base_settings=dict(level="size"))),
            ("no_s4", dict(extra=None)),
            (
                "unrounded",
                dict(extra=assign(self.p, self.grid, self.obs, rounding=False)),
            ),
            (
                "streaks",
                dict(extra=assign(self.p, self.grid, self.obs, strokes=True)),
            ),
            ("pyrocb_sizes", dict(base_settings=dict(external=True))),
            ("mass_cap", dict(base_settings=dict(limit_atoms=0.30))),
            ("tight_cdf", dict(tolerance=0.0)),
            ("clustered_scale", dict(tolerance=0.19)),
            ("compressed", dict(base_settings=dict(scale=0.90))),
            ("expanded", dict(base_settings=dict(scale=1.1))),
        ]:
            self.run(name, v, ALL, **options)
            print(name, flush=True)

    def optics(self):
        p = self.p
        i, c, u = self.grid
        v = self.spectra[550]
        bare, mg, _ = comparators(p, self.grid)
        ratio = RHO_HOST * ((p.diameter[i] / c) ** 3 - 1) / RHO_EC
        liu = bare + liu_fraction(ratio) * (v[:, 1] - bare)
        for tag, y in [
            ("bare", bare),
            ("homogenized", mg),
            ("center", v[:, 1]),
            ("liu", liu),
        ]:
            self.run(tag, y[:, None], ALL)
            self.run(
                f"{tag}_free",
                y[:, None],
                ("images", "mass", "mass_d43"),
                base_settings=dict(level="size"),
            )
        self.run(
            "shape_uncertain",
            np.maximum(v[:, 0], liu)[:, None],
            ALL,
            other=np.minimum(v[:, 0], liu)[:, None],
        )
        for name, params in [
            ("weak_ec", dict(core=1.75 + 0.44j)),
            ("acid", dict(host=1.42)),
            ("organic", dict(host=1.55)),
        ]:
            z = spectra(p, self.grid, **params)
            self.run(name, z, ALL)
            if name == "weak_ec":
                self.run("different_ec", v, ALL, other=z)
            print(name, flush=True)
        for fill in (0.6, 0.4):
            # Same EC and total volume, matrix also fills the inner sphere.
            q = c / (p.diameter[i] * fill ** (1 / 3))
            allowed = q + u <= 0.975
            grid = i[allowed], c[allowed], u[allowed]
            extra = assign(p, grid, self.obs)
            self.run(f"compact_{fill}", v[allowed], grid=grid, extra=extra)
            if not self.rows[-1]["feasible"]:
                continue
            h = 1.5
            n = 1.95 + 0.79j
            f = fill * (n * n - h * h) / (n * n + 2 * h * h)
            core = h * np.sqrt((1 + 2 * f) / (1 - f))
            values = spectra(
                p, (grid[0], grid[1] / fill ** (1 / 3), grid[2]), core=core
            )
            self.run(f"porous_{fill}", values, grid=grid, extra=extra)

    def tables_out(self):
        return dict(
            widths=pl.DataFrame(self.rows, infer_schema_length=None),
            channels=pl.DataFrame(self.transfer),
            coefficients=pl.DataFrame(self.certificates),
            populations=pl.DataFrame(self.witness),
            assignments=pl.DataFrame(self.assigned),
        )
