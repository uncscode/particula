"""Linear programs on compact inclusions. Probabilities refer to EC carriers."""

from dataclasses import dataclass

import numpy as np
from eccentric import cross_sections
from particula.optics import get_mie_efficiencies
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, hstack, vstack
from scipy.special import entr

RHO_EC = 1.8  # g/cm³
RHO_HOST = 1.65
CORES = (50, 100, 150, 200, 250)


@dataclass(frozen=True)
class Population:
    diameter: np.ndarray
    weights: np.ndarray
    capacity: np.ndarray
    projected: np.ndarray
    equivalent: float


def population(sizes, offsets, fraction=0.005):
    """Impose a scenario mass fraction, retaining measured relative frequencies."""
    d = sizes["d_nm"].to_numpy()
    h = sizes["ec"].to_numpy()
    cap = sizes["count"].to_numpy() / 135
    volume = (
        fraction * RHO_HOST / (RHO_EC * (1 - fraction) + fraction * RHO_HOST)
    )
    equivalent = (volume * (cap @ d**3)) ** (1 / 3)
    return Population(d, h / h.sum(), cap, offsets["p"].to_numpy(), equivalent)


def indicator(*keys):
    _, idx = np.unique(np.column_stack(keys), axis=0, return_inverse=True)
    return csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))))


def projection(u, edges, power=0.5):
    """P(r <= edge) for isotropic directions or uniform volume (power 1.5)."""
    return (
        1
        - np.maximum(0, 1 - (edges[:, None] / np.maximum(u, 1e-14)) ** 2)
        ** power
    )


def states(
    pop, cores=CORES, step=0.02, clearance=0.025, cap=0.85, loading_grid=False
):
    """Enumerate all geometrically allowed positions, including the endpoint."""
    rows = []
    for i, d in enumerate(pop.diameter):
        host_cores = list(cores)
        if loading_grid:
            for share in (0.03, 0.10, 0.20, 0.35, 0.5, 0.60, 0.69):
                dc = d * (
                    share * RHO_HOST / (RHO_EC - share * (RHO_EC - RHO_HOST))
                ) ** (1 / 3)
                if min(cores) <= dc <= max(cores):
                    host_cores.append(dc)
        for dc in sorted(set(host_cores)):
            if dc / d > cap or dc / d + clearance > 1:
                continue
            last = 1 - dc / d - clearance
            grid = np.unique(
                np.round(np.r_[np.arange(0, last, step), last], 12)
            )
            rows.extend((i, dc, offset) for offset in grid)
    i, c, u = np.array(rows).T
    return i.astype(int), c, u


def spectra(
    pop, grid, wavelength=550, host=1.5, core=1.95 + 0.79j, order=28, inner=14
):
    """MAC and scattering per mean core mass. Coating has zero absorption."""
    i, dc, u = grid
    mass = RHO_EC * np.pi / 6 * pop.equivalent**3 * 1e-3  # nm² per (m²/g)
    values = np.empty((len(i), 4))
    for k, c in np.unique(np.column_stack((i, dc)), axis=0):
        d = pop.diameter[int(k)]
        use = (i == k) & (dc == c)
        out = cross_sections(
            d, wavelength, c / d, np.r_[0, u[use]], host, core, order, inner
        )
        values[use, 0] = out[1:, 2]
        values[use, 1] = out[0, 2]
        values[use, 2] = out[1:, 1]
        values[use, 3] = out[1:, 0]
    assert np.allclose(
        values[:, 0] + values[:, 2], values[:, 3], atol=1e-7, rtol=1e-11
    )
    return values / mass


def comparators(pop, grid, wavelength=550, host=1.5, core=1.95 + 0.79j):
    """Particula homogeneous-sphere MAC proxies and bare-core reference."""
    i, dc, _ = grid
    d = pop.diameter[i]
    mass = RHO_EC * np.pi / 6 * pop.equivalent**3 * 1e-3

    def absorption(sizes, indices):
        q = get_mie_efficiencies(sizes * 5e-10, wavelength * 1e-9, indices)
        return q.absorption * np.pi / 4 * sizes**2 / mass

    def effective(f):
        a = f * (core**2 - host**2) / (core**2 + 2 * host**2)
        return host * np.sqrt((1 + 2 * a) / (1 - a))

    # Distribute the same total core volume over *all* hosts at equal volume fraction.
    bulk = pop.equivalent**3 / (pop.capacity @ pop.diameter**3)
    all_mixed = pop.capacity @ absorption(pop.diameter, effective(bulk))
    return (
        absorption(dc, core),
        absorption(d, effective((dc / d) ** 3)),
        all_mixed,
    )


@dataclass
class Constraints:
    eq: csr_matrix
    target: np.ndarray
    ub: csr_matrix
    limit: np.ndarray

    def solve(self, loss, dual_rows=False):
        result = linprog(
            loss, self.ub, self.limit, self.eq, self.target, method="highs"
        )
        if not result.success:
            if result.status == 2:
                raise ValueError("infeasible population")
            raise ArithmeticError(result.message)
        x = result.x
        err = max(
            abs(self.eq @ x - self.target).max(),
            (self.ub @ x - self.limit).max(),
            -x.min(),
        )
        if err > 3e-7 or not np.isfinite(x).all():
            raise ArithmeticError(f"infeasible optimum, residual {err}")
        dual = (
            self.limit @ result.ineqlin.marginals
            + self.target @ result.eqlin.marginals
        )
        if abs(dual - loss @ x) > 2e-6:
            raise ArithmeticError("unresolved duality gap")
        return (x, result.eqlin.marginals) if dual_rows else x


def system(
    pop,
    grid,
    level="image",
    tolerance=0.0,
    scale=1.0,
    external=False,
    response=None,
    limit_atoms=None,
):
    """Constrain each population separately. Input tolerances apply at CDF edges."""
    i, dc, u = grid
    a = csr_matrix(
        np.equal.outer(np.arange(len(pop.diameter)), i).astype(float)
    )
    v = (dc / pop.equivalent) ** 3
    eq = [csr_matrix(v)]
    b = [1.0]
    ub = [a]
    lim = list(pop.capacity)
    if level == "bulk":
        pass
    elif level == "count":
        eq.append(csr_matrix(np.ones_like(v)))
        b.append(1.0)
    else:
        eq.append(a)
        b.extend(pop.weights)
    if level == "image":
        cdf = csr_matrix(projection(u * scale, np.arange(1, 10) / 10))
        if response is not None:
            if not np.allclose(response[:, :3], np.column_stack(grid)):
                raise ValueError("detector state order changed")
            n = response[:, 3]
            keep = n >= 0.9 * n.max()
            ub.append(csr_matrix((~keep).astype(float)))
            lim.append(0.0)
            cdf = csr_matrix(
                (
                    np.cumsum(response[:, 4:-1], axis=1)
                    / np.maximum(n, 1)[:, None]
                ).T
            )
        y = pop.projected.cumsum()[:-1]
        if tolerance == 0:
            eq.append(cdf)
            b.extend(y)
        else:
            ub.extend([cdf, -cdf])
            lim.extend(np.r_[y + tolerance, tolerance - y])
    if limit_atoms is not None:
        mass_bins = indicator(np.floor(dc / 30)).multiply(v)
        bound = csr_matrix(np.broadcast_to(v * limit_atoms, mass_bins.shape))
        ub.append(mass_bins - bound)
        lim.extend([0.0] * mass_bins.shape[0])
    if external:
        # Deliberately transfer the Beeler et al. Fig. 2A quartiles and
        # mean, with intervals for graphical reading and core binning.
        ub.extend([csr_matrix(v * (dc - 205)), csr_matrix(v * (185 - dc))])
        lim.extend([0.0, 0.0])
        for threshold, p in [(130, 0.25), (175, 0.5), (235, 0.75)]:
            ub.extend(
                [
                    csr_matrix(v * ((dc < threshold - 15) - p)),
                    csr_matrix(v * (p - (dc <= threshold + 15))),
                ]
            )
            lim.extend([0.0, 0.0])
    return Constraints(
        vstack(eq, format="csr"),
        np.asarray(b),
        vstack(ub, format="csr"),
        np.asarray(lim),
    )


def matched(
    pop,
    grid,
    base,
    kind,
    precision=0.0,
    channel=None,
    group=None,
    mass_error=0.0,
    moment_group=None,
    common_cdf=False,
    window=None,
):
    """Require two hypothetical populations to share additional information."""
    i, c, u = grid
    strata = indicator(
        i if group is None else np.digitize(pop.diameter[i], group)
    )
    if kind in ("image", "entropy"):
        shared = []
    elif kind == "core":
        shared = [indicator(c)]
    elif kind in (
        "both",
        "mass",
        "mass_entropy",
        "mass_moment",
        "d4",
        "d5",
        "d6",
        "mass_core",
    ):
        shared = (
            [] if mass_error else [strata.multiply((c / pop.equivalent) ** 3)]
        )
    elif kind == "channel":
        if channel is None:
            raise ValueError("missing channel")
        shared = [csr_matrix(channel)]
    elif kind in ("joint", "joint_moment"):
        shared = [indicator(i, c)]
    else:
        raise ValueError("unknown comparison")
    if kind == "mass_core":
        shared.append(indicator(c))
    eq = block_diag([base.eq] * 2)
    ub = block_diag([base.ub] * 2)
    lim = np.tile(base.limit, 2)
    vol = (c / pop.equivalent) ** 3
    m = strata.multiply(vol)
    if mass_error:
        if kind not in ("mass", "d4", "mass_entropy"):
            raise ValueError("mass bands only for volume and fourth moment")
        diff = hstack([m, -m])
        bound = hstack([m, m]) * (mass_error / 2.0)
        ub = vstack([ub, diff - bound, -diff - bound])
        lim = np.r_[lim, np.zeros(2 * m.shape[0])]
    if kind in ("mass_entropy", "entropy", "both"):
        h = RHO_HOST * (pop.diameter[i] ** 3 - c**3)
        e = RHO_EC * c**3
        total = e + h
        entropy = (entr(e / total) + entr(h / total)) * total
        term = csr_matrix(entropy / (RHO_EC * pop.equivalent**3))
        if precision:
            diff = hstack([term, -term])
            ratio = csr_matrix(vol * precision / 2)
            bound = hstack([ratio, ratio])
            ub = vstack([ub, diff - bound, -diff - bound])
            lim = np.r_[lim, 0.0, 0.0]
        else:
            shared.append(term)
    if kind == "both":
        shared.append(csr_matrix(vol * c / 100))
    if common_cdf:
        shared.append(csr_matrix(projection(u, np.arange(1, 10) / 10)))
    if kind.startswith("d"):
        if moment_group is not None:
            m = indicator(np.digitize(pop.diameter[i], moment_group)).multiply(
                vol
            )
        if window is not None:
            m = m.multiply((c >= window[0]) & (c <= window[1]))
            shared.append(m)
        for index in kind[1:].rstrip("r"):
            band = m.multiply((c / 100.0) ** (int(index) - 3))
            if precision and index == "4":
                diff = hstack([band, -band])
                bound = hstack([m, m]) * (precision / 200.0)
                ub = vstack([ub, diff - bound, -diff - bound])
                lim = np.r_[lim, np.zeros(2 * m.shape[0])]
            else:
                shared.append(band)
    if kind in ("mass_moment", "joint_moment"):
        shared.append(indicator(i).multiply(vol * (2 / 3) * u**2))
    match = vstack(shared) if shared else csr_matrix((0, len(i)))
    return Constraints(
        vstack([eq, hstack([match, -match])], format="csr"),
        np.r_[np.tile(base.target, 2), np.zeros(match.shape[0])],
        ub.tocsr(),
        lim,
    )
