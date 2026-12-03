"""Locate activation cutoffs with independent tracer drops along the coupled parcel history."""

from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr
import numpy as np
from growth import box, material, G


def locate(job, sampled_history=None):
    label, chain, host, v, nconc, median, width, w, height, bins, nodes = job
    ts, s, dd, peak_over_crit = (
        box(job, history=True) if sampled_history is None else sampled_history
    )
    model_s = PchipInterpolator(ts, s)
    calls = 0

    def trace(d):
        nonlocal calls
        calls += 1
        _, diam, eq, x0, xc, sc, _ = material(label, chain, host, v, 1, nodes, (d,))
        factor = 2e12 * G

        def fun(t, x):
            return factor * (model_s(t) - eq(x)[0])

        def jac(t, x):
            return np.reshape(-factor * eq(x)[1], (1, 1))

        # Crossing the critical wet radius defines the transition consistently
        # across tracer sizes. A terminal event removes sensitivity to how the
        # integrator samples late, rapidly growing activated droplets.
        def event(t, x):
            return x[0] - xc[0]

        event.direction = 1
        event.terminal = True
        sol = solve_ivp(
            fun,
            (0, ts[-1]),
            x0,
            events=event,
            method="BDF",
            jac=jac,
            rtol=1e-6,
            atol=1e-10,
            max_step=min(2.0, ts[-1] / 80),
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        return len(sol.t_events[0]) > 0

    signs = peak_over_crit > 1
    # Every detected crossing is independently retraced. Adjacent-bin centers
    # are widened if trajectories differ at an endpoint of the narrow bracket.
    bounds = []
    for j in np.flatnonzero(signs[1:] != signs[:-1]):
        lower = dd[j]
        upper = dd[j + 1]
        left = trace(lower)
        right = trace(upper)
        jl = j
        ju = j + 1
        while left == right and (jl > 0 or ju < len(dd) - 1):
            jl = max(0, jl - 1)
            ju = min(len(dd) - 1, ju + 1)
            lower = dd[jl]
            upper = dd[ju]
            left = trace(lower)
            right = trace(upper)
        if left == right:
            raise ValueError("No tracer sign change near coupled-bin crossing")
        for _ in range(13):
            mid = np.sqrt(lower * upper)
            if trace(mid) == left:
                lower = mid
            else:
                upper = mid
        bounds.append(np.sqrt(lower * upper))
    boundaries = [24.0, *sorted(bounds), 360.0]
    cdf = lambda d: ndtr(np.log(d / median) / np.log(width))
    integral = 0.0
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if trace(np.sqrt(lo * hi)):
            integral += cdf(hi) - cdf(lo)
    integral /= cdf(360.0) - cdf(24.0)
    return dict(
        model=label,
        chain=chain,
        host=host,
        v=v,
        bins=bins,
        nodes=nodes,
        updraft=w,
        median_nm=median,
        number_cm3=nconc,
        thresholds=len(bounds),
        first_cutoff_nm=bounds[0] if bounds else None,
        activated_fraction=integral,
        peak_ss_pct=100 * s.max(),
        tracer_runs=calls,
    )
