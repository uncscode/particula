"""Check the size denominator and bound whole carrier counts from the plots."""

import numpy as np
import polars as pl
from evidence import DATA, read_table
from scipy.optimize import LinearConstraint, milp
from scipy.special import entr


def counts(
    panel,
    record,
    width,
    cut=False,
    pixels=3,
    integer=True,
    which=None,
    sign=1,
    ovf=None,
    return_classes=False,
    quantity=None,
    reversal=None,
):
    """Fit four class counts per occupied bar and one counts-per-pixel scale.

    The unknown nonnegative scale makes the bar height intervals linear.
    Each cumulative class edge, divided by its frame height, is a fraction
    of the unknown number in a bar. Include the optional six OVF bins as
    separate variables with the same total per size but no assumed linkage
    to any individual chemical class.
    """
    h = panel["height_px"].to_numpy()
    j = panel["j"].to_numpy()
    full = j >= -16
    included = full if cut else np.ones_like(full)
    raw = panel.select(
        "oc_px", "ocin_px", "in_px", "ocec_px", "ocecin_px"
    ).to_numpy()
    oc, _, inorganic, _, _ = (raw / raw.sum(axis=1, keepdims=True)).T
    carrier = panel["ec_px"].to_numpy() / width
    edges = np.column_stack([oc, 1 - inorganic - carrier, 1 - carrier])
    dim = 4 if ovf is None else 10
    eye = np.eye(dim * len(h) + 1)
    scale = eye[-1]
    variables = eye[:-1].reshape(len(h), dim, -1)
    classes = variables[:, :4]
    num = classes.sum(axis=1)
    totals = [record[k] for k in ("oc", "ocin", "inorganic", "ec")]
    present = classes[included].sum(axis=0)
    constraints = [
        LinearConstraint(present, totals, totals),
        LinearConstraint(num, 1, np.inf),
        LinearConstraint(
            num - np.maximum(h - pixels, 0)[:, None] * scale, 0, np.inf
        ),
        LinearConstraint(num - (h + pixels)[:, None] * scale, -np.inf, 0),
        LinearConstraint(classes[carrier == 0, 3].sum(axis=0), 0, 0),
    ]

    def fit_edges(cells, fractions, margin):
        for idx in range(fractions.shape[1]):
            center = fractions[:, idx, None]
            part = cells[:, : idx + 1].sum(axis=1)
            constraints.extend(
                [
                    LinearConstraint(part - (center - margin) * num, 0, np.inf),
                    LinearConstraint(
                        part - (center + margin) * num, -np.inf, 0
                    ),
                ]
            )

    fit_edges(classes, edges, pixels / width)
    if ovf is not None:
        target, border = ovf
        cells = variables[:, 4:]
        raw = panel.select([f"b{k}" for k in range(6)]).to_numpy()
        assert np.all(raw.sum(axis=1) == 135)
        constraints.append(LinearConstraint(cells.sum(axis=1) - num, 0, 0))
        constraints.append(
            LinearConstraint(
                cells[included].sum(axis=0),
                (target - 0.5) * sum(totals) / 100,
                (target + 0.5) * sum(totals) / 100,
            )
        )
        fit_edges(cells, raw.cumsum(axis=1)[:, :5] / 135, border / 135)

    objective = (
        num[~full].sum(axis=0)
        if which is None
        else classes[j == which, 3].sum(axis=0)
    )
    if quantity is not None:
        objective = {
            "small": num[full & (j < -8)].sum(axis=0),
            "large": num[j >= -8].sum(axis=0),
            "large_ec": classes[j >= -8, 3].sum(axis=0),
        }[quantity]
    if reversal is not None:
        # Holding the observed number of large EC labels t fixed, require
        # erasing i of them to suffice for a tie or reversal.
        t, i = reversal
        small = num[full & (j < -8)].sum(axis=0)
        large = num[j >= -8].sum(axis=0)
        t_row = classes[j >= -8, 3].sum(axis=0)
        constraints.extend(
            [
                LinearConstraint(t_row, t, t),
                LinearConstraint(
                    (t - i) * small - (record["ec"] - t) * large, -np.inf, 0
                ),
            ]
        )
    result = milp(
        sign * objective,
        integrality=np.r_[np.full(len(eye) - 1, int(integer)), 0],
        constraints=constraints,
        options={"time_limit": 60, "mip_rel_gap": 0.0},
    )
    if result.status == 2:
        return None
    if not result.success:
        raise ArithmeticError(result.message)
    if integer and np.max(abs(result.x[:-1] - np.rint(result.x[:-1]))) > 1e-5:
        raise ArithmeticError("fractional count")
    for con in constraints:
        if min(np.min(v, initial=0) for v in con.residual(result.x)) < -1e-5:
            raise ArithmeticError("unresolved panel constraints")
    if return_classes:
        assert integer
        return np.rint(result.x[:-1].reshape(len(h), dim)[:, :4]).astype(int)
    return float(objective @ result.x)


def audit(source=DATA / "digitizations.zip"):
    """Return denominator, integer count and diversity diagnostics by flight."""

    def read(key):
        return read_table(source, key)

    bars = read("bars").filter(
        (pl.col("occupied") == 1) & (pl.col("flight") > 0)
    )
    for table in ("classes", "ovf2"):
        bars = bars.join(
            read(table), on=["flight", "j"], how="left", validate="1:1"
        )
    assert bars.null_count()["oc_px"][0] == bars.null_count()["b0"][0] == 0
    flights = read("flights")
    for table in ("frame", "diversity", "s2"):
        flights = flights.join(read(table), on="flight", validate="1:1")
    assert flights.height == 6
    denom = []
    ranges = []
    diversity = []
    for row in flights.sort("flight").iter_rows(named=True):
        f = row["flight"]
        panel = bars.filter(pl.col("flight") == f).sort("j")
        width = row["inset_bottom"] - row["inset_top"]
        kargs = dict(panel=panel, record=row, width=width)
        target = np.array([row[f"b{k}"] for k in range(6)])
        heights = np.maximum(panel["height_px"].to_numpy(), 1)
        freq = panel.select([f"b{k}" for k in range(6)]).to_numpy() / 135
        large = panel["j"].to_numpy() >= -16
        error = []
        for select in (np.ones(len(large), bool), large):
            estimate = np.average(freq[select], weights=heights[select], axis=0)
            error.append(abs(estimate * 100 - target).sum())
        lo, hi = [counts(**kargs, sign=s) for s in (1, -1)]
        if lo is None or hi is None:
            raise ArithmeticError(
                "whole counts infeasible at nominal tolerance"
            )
        denom.append(
            dict(
                flight=f,
                shaded_min=round(lo),
                shaded_max=round(hi),
                cut_relaxed=counts(**kargs, cut=True, integer=False, sign=0)
                is not None,
                cut4_relaxed=counts(
                    **kargs, cut=True, integer=False, pixels=4, sign=0
                )
                is not None,
                ovf4=counts(**kargs, ovf=(target, 4), sign=0) is not None,
                ovf8=counts(**kargs, ovf=(target, 8), sign=0) is not None,
                l1_all=error[0],
                l1_cut=error[1],
            )
        )
        if f in (18, 21):
            for pix, margin in [(3, 0), (3, 8), (4, 10)]:
                for j in panel.filter(pl.col("ec_px") > 0)["j"]:
                    bounds = [
                        counts(
                            **kargs,
                            sign=s,
                            pixels=pix,
                            which=j,
                            ovf=(target, margin) if margin else None,
                        )
                        for s in (1, -1)
                    ]
                    ranges.append(
                        dict(
                            flight=f,
                            j=j,
                            pixels=pix,
                            ovf_margin=margin,
                            lower=round(bounds[0]),
                            upper=round(bounds[1]),
                        )
                    )
        alpha = 1 + (row["x"] - 155) / 384
        gamma = 1 + (830 - row["y"]) / 384
        table = np.array([row[k] for k in ("oc_pct", "ec_pct", "in_pct")])
        naive = np.exp(entr(table / table.sum()).sum())
        diversity.append(
            dict(
                flight=f,
                d_alpha=alpha,
                d_gamma=gamma,
                chi=(alpha - 1) / (gamma - 1),
                hypothetical_gamma=naive,
                hypothetical_chi=(alpha - 1) / (naive - 1),
                green_share=row["green_px"] / row["total_px"],
            )
        )
    return dict(
        denominator=pl.DataFrame(denom),
        carrier_counts=pl.DataFrame(ranges),
        diversity_check=pl.DataFrame(diversity),
    )
