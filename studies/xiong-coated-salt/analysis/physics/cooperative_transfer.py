"""Freeze the fitted interfacial relation and predict C7/C8 mixture activation."""

from unittest.mock import patch
import numpy as np
from common import fitted, T, AVOGADRO, ROWS
from chemistry import phase, partition as native_partition
from cooperative import surface
from activation import Physics, peaks, state


def partitioner(lk, b, beta):
    sites = b * 0.001 * AVOGADRO / (2.0 * 8.314462618 * T) * 1e-18

    def fun(total, host_sodium, capacity, chain, assoc, law, **kwargs):
        if chain == 2:
            return native_partition(
                total, host_sodium, capacity, chain, False, "none", **kwargs
            )
        cap = capacity * sites / kwargs["footprint"]
        prof = kwargs["profile"]

        def residual(m):
            f, eff, act = phase(
                m,
                host_sodium,
                chain,
                assoc,
                prof,
                kwargs["resolution"],
                kwargs["direct"],
            )
            theta, sigma = surface(act, lk, b, beta)
            return m + cap * theta - total, f, eff, sigma, cap * theta

        lo = np.zeros_like(total)
        hi = total.copy()
        for _ in range(23):
            mid = (lo + hi) * 0.5
            above = residual(mid)[0] > 0
            lo = np.where(above, lo, mid)
            hi = np.where(above, mid, hi)
        yl = residual(lo)[0]
        yh = residual(hi)[0]
        m = lo - yl * (hi - lo) / np.maximum(yh - yl, 1e-30)
        err, f, eff, sigma, ads = residual(m)
        return m, f, eff, sigma, ads, err

    return fun


def run(task):
    setting, rows = task
    cal, prof, beta, rh, d, curv, area = setting
    fit = next(
        r
        for r in fitted()
        if r["physics"] == "charge4_Gibbs"
        and r["family"] == "salt"
        and r["fold"] == "all"
        and r["org_fixed"] == "False"
    )
    out = []
    for rr in rows.itertuples():
        phy = Physics("association", "Frumkin", prof)
        with patch("activation.partition", partitioner(rr.logk, rr.b, beta)):
            for r in ROWS:
                if r["chain"] != rr.chain:
                    continue
                st = peaks(r, rr.q, float(fit["p"]), "salt", phy, n=145)
                path = state(
                    np.geomspace(1.055, 70.0, 97)[None, None, :],
                    r,
                    rr.q,
                    float(fit["p"]),
                    "salt",
                    phy,
                )
                out.append(
                    dict(
                        calibration=cal,
                        profile=prof,
                        beta=beta,
                        rh=rh,
                        d=d,
                        curvature=curv,
                        area=area,
                        chain=rr.chain,
                        host=r["host"],
                        v=r["v"],
                        q=rr.q,
                        pred=st["k"].mean(),
                        obs=r["obs"],
                        sd=r["sd"],
                        max_balance=st["max_closure"].max(),
                        min_sigma_path=path["sigma"].min(),
                        peak_floor=st["sigma"].min(),
                        pure_sigma=rr.pure_sigma,
                        phosphate_rms=rr.phosphate_rms_mN_m,
                        pure_kappa=rr.pure_kappa,
                    )
                )
    return out
