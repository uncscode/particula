"""Reconstruct flight contrasts and the marginal distributions in Figs. 3 and 6."""

import zipfile
from itertools import combinations, permutations
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import polars as pl
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "website/public/study-data/sharpe-stratosphere"


def read_table(archive, key):
    with ZipFile(archive) as z, z.open(key + ".csv") as source:
        return pl.read_csv(source)


def write_tables(archive, tables):
    with ZipFile(archive, "w") as z:
        for key, table in sorted(tables.items()):
            info = ZipInfo(key + ".csv")
            z.writestr(
                info, table.write_csv(), compress_type=zipfile.ZIP_DEFLATED
            )


def rank(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def offsets(data):
    m = read_table(data, "marks")
    assert m.select("x", "y").unique().height == m.height == 136
    assert m["rgb_error"].max() < 12
    r = m["radial_bin"].to_numpy()
    color = m["od_bin"].to_numpy()
    counts = np.bincount(r, minlength=10)
    assert counts.sum() == len(m)
    freq = counts / counts.sum()
    mid = (np.arange(10) + 0.5) / 10
    q = 1 - freq @ mid * 16 / (3 * np.pi)
    edge = np.arange(1, 11) / 10
    random = 1 - np.maximum(1 - (edge / (1 - q)) ** 2, 0) ** 1.5
    return pl.DataFrame(
        dict(
            r_mid=mid,
            n=counts,
            p=freq,
            random_probability=np.diff(np.r_[0, random]),
        )
    ), rank(r, color)


def flight_test(flights):
    assert flights["flight"].to_list() == [15, 17, 18, 19, 21, 23]
    assert flights.select(
        (
            pl.sum_horizontal("ec", "oc", "ocin", "inorganic")
            == pl.col("n_stxm")
        ).all()
    ).item()
    ec = flights["ec"].to_numpy()
    size = flights["n_stxm"].to_numpy()
    assert (ec.sum(), size.sum()) == (135, 2865)
    x = flights["oc_pct"].to_numpy()
    y = flights["palms_org"].to_numpy()
    conv = flights["group"].to_numpy() == "convection"

    def difference(t):
        return np.mean((ec / size)[t]) - np.mean((ec / size)[~t])

    contrast = difference(conv)
    perm = [
        difference(np.isin(np.arange(6), ids))
        for ids in combinations(range(6), 3)
    ]
    rho = rank(x, y)
    return dict(
        n_ec=int(ec.sum()),
        n_stxm=int(size.sum()),
        stxm_ovf_count_mean=np.average(flights["ovf"].to_numpy(), weights=size),
        ec_conv_mean=np.mean((ec / size)[conv]),
        ec_survey_mean=np.mean((ec / size)[~conv]),
        assignment_tail=np.mean(np.abs(perm) >= abs(contrast) - 1e-12),
        oc_rank=rho,
        oc_rank_p=np.mean(
            [abs(rank(x, t)) >= abs(rho) - 1e-12 for t in permutations(y)]
        ),
        oc_rank_alternate=rank(x, np.r_[y[:-1], 0.59]),
    )


def sizes(data, flights, hidden=1, edge_shift=0, height_shift=0):
    """One bin spans 1/16 decade. All vertical lengths are in image pixels."""
    bars = read_table(data, "bars").join(
        read_table(data, "frame"), on="flight", validate="m:1"
    )
    totals = {
        int(f): n for f, n in flights.select("flight", "n_stxm").iter_rows()
    }
    totals[0] = sum(totals.values())
    assert bars.height == bars.select("flight", "j").unique().height == 22 * 7
    assert set(bars["flight"]) == set(totals)
    rows = []
    checks = []
    for f, n in totals.items():
        t = bars.filter(pl.col("flight") == f).sort("j")
        j = t["j"].to_numpy()
        assert np.array_equal(j, np.arange(-22, 0))
        h = t["height_px"].to_numpy()
        alive = t["occupied"].to_numpy()
        h = np.where(
            alive, np.where(h == 0, hidden, np.maximum(h + height_shift, 0)), 0
        )
        width = t["inset_bottom"][0] - t["inset_top"][0]
        purple = t["ec_px"].to_numpy()
        p = np.clip(np.where(purple > 0, purple + edge_shift, 0) / width, 0, 1)
        count = h * n / h.sum()
        ec = count * p
        assert np.isclose(count.sum(), n) and np.all((ec >= 0) & (ec <= count))
        line = (
            (t["y0"][0] - t["gray_y"].to_numpy())
            * 30
            / (t["y0"][0] - t["y30"][0])
        )
        window = (j >= -13) & (j <= -6)
        assert (
            np.array_equal(np.isfinite(line), window)
            and (line[window] > 0).all()
        )

        def contrast(split, j=j, ec=ec, count=count):
            a = (j >= -16) & (j < split)
            b = (j >= split) & (j < -1)
            return ec[a].sum() / count[a].sum(), ec[b].sum() / count[b].sum()

        small, large = contrast(-8)
        s = window & (j < -8)
        upper = window & ~s
        checks.append(
            dict(
                flight=f,
                ec_recovered=ec.sum(),
                small=small,
                large=large,
                diff_lower=np.diff(contrast(-9)).item(),
                diff_higher=np.diff(contrast(-7)).item(),
                imaging_ratio=h[s].sum() / h[upper].sum(),
                counter_ratio=line[s].sum() / line[upper].sum(),
                panel_incidence=np.average(p[window], weights=h[window]),
                counter_incidence=np.average(p[window], weights=line[window]),
            )
        )
        for k, number, carriers, gray in zip(j, count, ec, line, strict=True):
            rows.append(
                dict(
                    flight=f,
                    j=int(k),
                    d_nm=1000 * 10 ** ((k + 0.5) / 16),
                    count=number,
                    ec=carriers,
                    dpops_cm3_per_decade=gray if np.isfinite(gray) else None,
                )
            )
    return pl.DataFrame(rows), pl.DataFrame(checks)


def pooled(values, combined=False):
    t = values.filter(
        pl.col("flight") == 0 if combined else pl.col("flight") != 0
    )
    table = (
        t.group_by("j")
        .agg(pl.first("d_nm"), pl.sum("count"), pl.sum("ec"))
        .sort("j")
    )
    return table.filter(pl.col("j").is_between(-16, -2))


def reconstruct(data=DATA / "digitizations.zip"):
    flights = read_table(data, "flights").sort("flight")
    offset, color_rank = offsets(data)
    stats = flight_test(flights)
    stats.update(
        od_rank=color_rank, mean_offset=offset["r_mid"].dot(offset["p"])
    )
    panel, checks = sizes(data, flights)
    perturbations = []
    for invisible, edge, height in [
        (0, -1, -1),
        (3, 1, 1),
        (0, 1, -1),
        (3, -1, 1),
    ]:
        _, audit = sizes(data, flights, invisible, edge, height)
        perturbations.append(
            audit.with_columns(hidden=invisible, edge=edge, height=height)
        )
    return dict(
        offset=offset,
        summary=pl.DataFrame([stats]),
        sizes=panel,
        flight_check=checks,
        perturbations=pl.concat(perturbations),
    )


def selection(tables, source=DATA / "digitizations.zip"):
    """Check selection near the common size range, and the projection null."""
    flights = read_table(source, "flights").sort("flight")
    checks = tables["flight_check"].filter(pl.col("flight") != 0).sort("flight")
    ec = flights["ec"].to_numpy()
    x = checks["ec_recovered"].to_numpy()
    a = checks["imaging_ratio"].to_numpy()
    b = checks["counter_ratio"].to_numpy()
    pressure = flights["open_hpa"].to_numpy()
    frequency = tables["offset"]["p"].to_numpy()
    mid = tables["offset"]["r_mid"].to_numpy()
    mean = mid @ frequency
    q = 1 - mean * 16 / (3 * np.pi)
    n = tables["offset"]["n"].to_numpy()
    leave = (n @ mid - mid[n > 0]) / (n.sum() - 1)
    summary = pl.DataFrame(
        [
            dict(
                reconstructed=x.sum(),
                pressure_rank=rank(pressure, b / a),
                null_ratio=q,
                random_gap=np.max(
                    abs(
                        np.cumsum(
                            frequency
                            - tables["offset"]["random_probability"].to_numpy()
                        )
                    )
                ),
                leave_low=min(leave),
                leave_high=max(leave),
                mean_mass_share=flights["ec_pct"].mean() / 100,
                count_mean_conditional=flights["ec_pct"].dot(flights["n_stxm"])
                / (100 * ec.sum()),
            )
        ]
    )
    rows = []
    for j, f in enumerate(flights["flight"]):
        panel = (
            tables["sizes"]
            .filter((pl.col("flight") == f) & pl.col("j").is_between(-13, -6))
            .sort("j")
        )
        values = panel["count"].to_numpy()
        counter = panel["dpops_cm3_per_decade"].to_numpy()
        # Hold the midpoint split at j = -8 for imaging. Allow a one-bin
        # differential shift and retain only the common reported range.
        for shift in (-1, 0, 1):
            idx = np.arange(8)
            idx = idx[(idx + shift >= 0) & (idx + shift < 8)]
            small = idx < 5
            image = values[idx]
            online = counter[idx + shift]
            ratio_im = image[small].sum() / image[~small].sum()
            ratio_on = online[small].sum() / online[~small].sum()
            rows.append(
                dict(
                    flight=f,
                    shift=shift,
                    ratio=ratio_on / ratio_im,
                    passes_count=abs(x[j] - ec[j]) <= max(2, 0.2 * ec[j]),
                )
            )
    return dict(selection=pl.DataFrame(rows), diagnostics=summary)
