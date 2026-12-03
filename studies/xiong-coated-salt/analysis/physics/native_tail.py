"""Recalculate phase-equilibrated C7 water–alkyl fits and their frozen C2 predictions."""

from concurrent.futures import ProcessPoolExecutor
import warnings
import numpy as np
from common import INPUTS, read
from inputs import masses, prepare, equilibrium, T
from common import A, save

OBS = [row for row in read(INPUTS / "mixtures.csv") if row["chain"] != "C8"]


def block(args):
    i, z, rule, n, lo, hi = args
    row = OBS[i]
    chain = int(row["chain"][1:])
    model = prepare(row["salt"], chain, z)
    gs = np.geomspace(lo, hi, n)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for g in gs:
            m = masses(row["salt"], float(row["ovf"]), g)
            single = float(model.evaluate(m, T).neutral_activities[0])
            try:
                q = equilibrium(model, m, T)
                aw = float(q.alpha.neutral_activities[0])
                phases = 1 if q.beta is None else 2
                if phases == 2:
                    assert abs(q.beta.neutral_activities[0] - aw) < 1e-6
                assert (
                    abs(
                        (
                            q.alpha_masses.sum()
                            + (0 if phases == 1 else q.beta_masses.sum())
                        )
                        / m.sum()
                        - 1
                    )
                    < 1e-7
                )
                error = ""
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                aw = np.nan
                phases = 0
                error = str(exc)
            rows.append(
                dict(
                    row=i,
                    host=row["salt"],
                    chain=row["chain"],
                    ovf=row["ovf"],
                    z=z,
                    rule=rule,
                    g=g,
                    hom_aw=single,
                    aw=aw,
                    phases=phases,
                    error=error,
                )
            )
    return rows


def predict(rows):
    g = np.array([float(r["g"]) for r in rows])
    aw = np.array([float(r["aw"]) for r in rows])
    ok = np.isfinite(aw)
    ds = np.fromstring(OBS[int(rows[0]["row"])]["sizes_nm"], sep=",")
    summaries = []
    for d in ds:
        # No bridging failed equilibrium intervals. Homogeneous aw is a diagnostic,
        # not a rigorous upper bound on the equilibrium value in gaps.
        results = []
        for ids in np.split(
            np.flatnonzero(ok), np.flatnonzero(np.diff(np.flatnonzero(ok)) != 1) + 1
        ):
            if len(ids) < 3:
                continue
            s = np.log(aw[ids]) + A / (d * g[ids])
            ls = np.log(g[ids])
            # Refine the sampled equilibrium supersaturation directly, avoiding
            # spurious peaks from an unconstrained interpolant of the water activity.
            for j in np.flatnonzero((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])) + 1:
                co = np.polyfit(ls[j - 1 : j + 2] - ls[j], s[j - 1 : j + 2], 2)
                delta = -co[1] / (2 * co[0])
                if abs(delta) > ls[j + 1] - ls[j]:
                    continue
                results.append((np.polyval(co, delta), np.exp(ls[j] + delta)))
        if not results:
            summaries.append((float("nan"), float("nan")))
            continue
        height, growth = max(results)
        if height < np.nanmax(np.log(aw) + A / (d * g)) - 1e-9:
            summaries.append((float("nan"), float("nan")))
            continue
        summaries.append((4 * (A / d) ** 3 / (27 * height**2), growth))
    return np.array(summaries)


def run(specs, path):
    with ProcessPoolExecutor(max_workers=6) as pool:
        batches = list(pool.map(block, specs))

    summary = []
    for batch in batches:
        p = predict(batch)
        r = batch[0]
        summary.append(
            dict(
                row=r["row"],
                host=r["host"],
                chain=r["chain"],
                ovf=r["ovf"],
                rule=r["rule"],
                z=r["z"],
                mean_k=np.mean(p[:, 0]),
                min_peak_growth=np.min(p[:, 1]),
                max_peak_growth=np.max(p[:, 1]),
                unresolved=sum(v["phases"] == 0 for v in batch),
                two_liquid=sum(v["phases"] == 2 for v in batch),
                nodes=len(batch),
            )
        )
    save(path + "_summary.csv", summary)
    return summary
