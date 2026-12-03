"""Fast row response surfaces, controlled aerosol fitting and direct forward checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numpy.polynomial.chebyshev import chebvander2d, chebder
from scipy.optimize import least_squares
from common import HERE, ROWS, save, timed
from activation import Physics, peaks


Q_RANGE = (0.3, 2.5)
RANGES = {"salt": (0.30, 1.0), "diameter": (0.83, 1.05), "time": (0.05, 1.7)}
CHAINS = np.array([r["chain"] for r in ROWS])
TARGET = np.array([r["obs"] for r in ROWS])
SD = np.array([r["sd"] for r in ROWS])
PARENT = CHAINS != 8
PHYS = {
    "native_none": Physics("native"),
    "kappa_none": Physics("kappa"),
    "charge4_Gibbs": Physics("association", "Gibbs", "charge4"),
}
FOLDS = {"all": PARENT}
for val in [0.25, 0.70, 0.90]:
    FOLDS[f"omit_{val}"] = PARENT & np.array([r["v"] != val for r in ROWS])
for h in ["AS", "NaCl"]:
    FOLDS["omit_" + h] = PARENT & np.array([r["host"] != h for r in ROWS])


def physical(z, b):
    return 0.5 * (b[0] + b[1]) + 0.5 * (b[1] - b[0]) * z


def normalized(x, b):
    return (2 * x - b[0] - b[1]) / (b[1] - b[0])


def surface(task):
    label, fy, i, degree = task
    r = ROWS[i]
    phy = PHYS[label]
    u = np.cos(np.pi * np.arange(degree + 1) / degree)
    xx, yy = np.meshgrid(u, u, indexing="ij")
    q = physical(xx.ravel(), Q_RANGE)
    p = physical(yy.ravel(), RANGES[fy])
    basis = chebvander2d(xx.ravel(), yy.ravel(), [degree, degree]).reshape(len(q), -1)
    value = np.concatenate(
        [
            peaks(r, q[j : j + 16], p[j : j + 16], fy, phy, n=81)["k"].mean(axis=1)
            for j in range(0, len(q), 16)
        ]
    )
    return f"{label}:{fy}:{i}", np.linalg.solve(basis, value).reshape(
        degree + 1, degree + 1
    )


def build(path, labels, families, degree, workers):
    tasks = [
        (label, fy, i, degree)
        for label in labels
        for fy in families
        for i in range(len(ROWS))
    ]
    # For C2 every AIOMFAC variant uses the exact same water-tension equation.
    # Within mixtures some stable background branches coincide only approximately.
    aliases = {}
    unique = []
    for task in tasks:
        label, fy, i, j = task
        key = f"{label}:{fy}:{i}"
        if (
            ROWS[i]["chain"] == 2
            and label not in ["native_none", "kappa_none"]
            and "native_none" in labels
        ):
            aliases[key] = f"native_none:{fy}:{i}"
        else:
            unique.append(task)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        mats = dict(pool.map(surface, unique, chunksize=2))
    for new, old in aliases.items():
        mats[new] = mats[old]
    np.savez_compressed(path, **mats)


def q_coordinates(z):
    q2, q7 = physical(z[:2], Q_RANGE)
    q8 = q7**1.2 / q2**0.2
    return np.where(
        CHAINS == 2, z[0], np.where(CHAINS == 7, z[1], normalized(q8, Q_RANGE))
    )


def predict(z, coef):
    x = q_coordinates(z)
    y = np.full(len(ROWS), z[2])
    # chebval2d would broadcast independent coefficient and point axes. Here
    # each row has its own basis, so evaluate their rowwise dot products.
    vx = np.polynomial.chebyshev.chebvander(x, coef.shape[1] - 1)
    vy = np.polynomial.chebyshev.chebvander(y, coef.shape[2] - 1)
    return np.einsum("ri,rij,rj->r", vx, coef, vy)


def gradients(z, coef):
    x = q_coordinates(z)
    dx = predict(z, chebder(coef, axis=1))
    dy = predict(z, chebder(coef, axis=2))
    q2, q7 = physical(z[:2], Q_RANGE)
    q8 = q7**1.2 / q2**0.2
    return np.column_stack(
        [
            dx * np.where(CHAINS == 2, 1, np.where(CHAINS == 8, -0.2 * q8 / q2, 0)),
            dx * np.where(CHAINS == 7, 1, np.where(CHAINS == 8, 1.2 * q8 / q7, 0)),
            dy,
        ]
    )


def solve(coef, mask, fy, target=TARGET, sd=SD, organic_fixed=False):
    starts = [-0.75, 0, 0.75] if fy == "time" else [0.0]
    q0 = normalized(1.0, Q_RANGE)

    def full(z):
        return np.array([q0, q0, z[0]]) if organic_fixed else z

    def residual(z):
        return (predict(full(z), coef)[mask] - target[mask]) / sd[mask]

    def jac(z):
        j = gradients(full(z), coef)[mask] / sd[mask, None]
        return j[:, 2:] if organic_fixed else j

    fits = [
        least_squares(
            residual,
            [start] if organic_fixed else [q0, q0, start],
            jac=jac,
            bounds=(-1, 1),
            xtol=5e-9,
            ftol=5e-9,
            gtol=1e-8,
        )
        for start in starts
    ]
    return full(min(fits, key=lambda f: f.cost).x)


def family_values(z, fy):
    q2, q7 = physical(z[:2], Q_RANGE)
    return {2: q2, 7: q7, 8: q7**1.2 / q2**0.2}, physical(z[2], RANGES[fy])


def score_one(task):
    label, fy, path = task
    phy = PHYS[label]
    with np.load(path) as archive:
        coef = np.stack([archive[f"{label}:{fy}:{i}"] for i in range(len(ROWS))])
    fits = []
    rows = []
    sizes = []
    for fold, mask in FOLDS.items():
        for organic_fixed in [False, True]:
            z = solve(coef, mask, fy, organic_fixed=organic_fixed)
            qs, p = family_values(z, fy)
            proxy = predict(z, coef)
            yh = []
            delta = []
            for i, r in enumerate(ROWS):
                result = peaks(r, qs[r["chain"]], p, fy, phy, n=145)
                value = result["k"][0].mean()
                yh.append(value)
                delta.append(value - proxy[i])
                status = (
                    "training"
                    if mask[i]
                    else "C8_transfer"
                    if r["chain"] == 8
                    else "omitted"
                )
                rows.append(
                    dict(
                        physics=label,
                        family=fy,
                        fold=fold,
                        org_fixed=organic_fixed,
                        row=i,
                        host=r["host"],
                        chain=r["chain"],
                        v=r["v"],
                        status=status,
                        obs=r["obs"],
                        sd=r["sd"],
                        pred=value,
                        proxy=proxy[i],
                        boundary=bool(np.any(result["boundary"])),
                        max_log_aw=result["max_log_aw"].max(),
                    )
                )
                if fold == "all":
                    for j, d in enumerate(r["sizes"]):
                        sizes.append(
                            dict(
                                physics=label,
                                family=fy,
                                org_fixed=organic_fixed,
                                row=i,
                                host=r["host"],
                                chain=r["chain"],
                                v=r["v"],
                                d=d,
                                **{k: a[0, j] for k, a in result.items()},
                            )
                        )
            fits.append(
                dict(
                    physics=label,
                    family=fy,
                    fold=fold,
                    org_fixed=organic_fixed,
                    q2=qs[2],
                    q7=qs[7],
                    q8=qs[8],
                    p=p,
                    train_max_proxy_error=np.max(np.abs(np.array(delta)[mask])),
                    test_max_proxy_error=np.max(np.abs(np.array(delta)[~mask])),
                    train_weighted_error=np.sum(
                        ((np.array(yh)[mask] - TARGET[mask]) / SD[mask]) ** 2
                    ),
                )
            )
    return fits, rows, sizes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "fit"])
    parser.add_argument("--labels", default=",".join(PHYS))
    parser.add_argument("--families", default="salt,diameter,time")
    parser.add_argument("--degree", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prefix", default="full")
    args = parser.parse_args()
    labels = args.labels.split(",")
    families = args.families.split(",")
    archive = HERE / f"{args.prefix}_responses.npz"
    with timed(f"{args.prefix} {args.action}"):
        if args.action == "build":
            build(archive, labels, families, args.degree, args.workers)
            return
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(
                pool.map(score_one, [(l, f, archive) for l in labels for f in families])
            )
        for j, n in enumerate(["fits", "rows", "sizes"]):
            save(f"{args.prefix}_{n}.csv", [r for v in results for r in v[j]])


if __name__ == "__main__":
    main()
