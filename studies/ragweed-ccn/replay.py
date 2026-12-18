"""Reintegrate the ragweed test with native Particula parcel tendencies."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from model import (
    HISTORY,
    PS,
    VAPOR,
    P,
    T,
    counter,
    moment,
    seed,
    table,
    weights,
)
from particula.dynamics.multivapor_parcel import (
    MultiVaporParcelInitialState,
    ParcelVapor,
)
from particula.particles.activity_strategies import ActivityKappaParameter

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "walser-saharan-sulfate")
)
from integrate import run_sparse  # noqa: E402


def solve(st, nb, w=0.4, path="steady"):
    """Carry the same particle and gas masses through every change of speed."""
    valid = st[:, 1] > 0
    boundary = valid[:nb].sum()
    r, num, k, wet = st[valid].T
    den = np.array([1000.0, 1500.0, 1500.0])
    v = 4 * np.pi / 3
    dry = v * r**3
    mass = np.column_stack([v * (wet**3 - r**3), dry * k, dry * (1 - k)]) * den
    activity = ActivityKappaParameter(
        kappa=np.array([0.0, 1.0, 0.0]),
        density=den,
        molar_mass=np.array([0.01801528, 0.1, 0.1]),
        water_index=0,
    )
    state = MultiVaporParcelInitialState(
        mass,
        num,
        np.array([VAPOR]),
        ("water", "active", "inert"),
        den,
        (ParcelVapor("water", 0, 0.01801528, PS, T, 2.5e6, 2.11e-5),),
        activity,
        P,
        T,
    )
    water = VAPOR + num @ mass[:, 0]
    peak = 0.0
    speeds = [w] if path == "steady" else np.array(HISTORY[path]) * w
    for speed in speeds:
        sol = run_sparse(
            state,
            speed,
            np.linspace(0, 100 / w / len(speeds), 1201),
            tol=5.0e-8,
        )
        np.testing.assert_allclose(
            sol.wet_radius[0], wet, rtol=1e-10, atol=1e-17
        )
        np.testing.assert_allclose(
            sol.masses[-1, :, 1:], mass[:, 1:], atol=0, rtol=1e-10
        )
        if not (abs((sol.vapor + sol.liquid)[:, 0] - water).max() < 1e-09):
            raise ValueError("Water budget changed")
        peak = max(peak, 100 * sol.supersaturation.max())
        wet = sol.wet_radius[-1]
        state = replace(
            state,
            masses=sol.masses[-1].copy(),
            vapor=sol.vapor[-1].copy(),
            temperature=sol.temperature[-1],
            pressure=sol.pressure[-1],
            height=sol.height[-1],
        )
    if not (abs(sol.height[-1] - 100) < 1e-07):
        raise ValueError("Ascent height mismatch")
    drops = num * 1.0e-6 / sol.volume[-1] * (wet >= 2e-6)
    return drops[:boundary].sum(), drops[boundary:].sum(), peak


def reference():
    """Reconstruct the two reported yields and compare the three settings."""
    d = table("microscopy")["d_um"].to_numpy()
    n = 17.7**3 / np.mean(d**3)
    t = table("chamber").select("low", "high").to_numpy().flatten()
    print("Microscopy, all and >600 nm", n, n * np.mean(d > 0.6))
    print("Chamber, mean and sample SD", np.mean(t), np.std(t, ddof=1))
    np.testing.assert_allclose(
        weights("A").sum(0), weights("B").sum(0), atol=1e-10
    )
    for label in ("A", "B"):
        m = weights(label)
        np.testing.assert_allclose(m.sum(1), 0.5)
        np.testing.assert_allclose(m @ moment(200, 3) / 1e6, 0.5)
        print(
            label,
            "at 0.20, 0.33, 0.50%",
            [float(counter(label, s)) for s in (0.2, 0.33, 0.5)],
        )


def compare(level, path="steady"):
    """Check the net gain in drops per cubic centimetre of final air."""
    air = (
        f"clean_{level}"
        if path == "steady"
        else ("C1_pause" if path == "pause" else f"clean_{path}")
    )
    labels = [1.0, 1.005, 1.01, 1.25] if path == "pause" else ["A", "B"]
    for i, label in enumerate(labels):
        control, pair, nb = seed(air, label, intervals=192 * level)
        if i == 0:
            base = solve(control, nb, path=path)[0]
        bg, frag, peak = solve(pair, nb, path=path)
        gain = bg + frag - base
        print(
            level,
            path,
            label,
            base,
            bg,
            frag,
            peak,
            gain,
            100 * gain / base,
            flush=True,
        )
        if path == "steady" and level == 6:
            if not (abs(gain - {"A": 3.28, "B": 6.98}[label]) < 0.05):
                raise ValueError(
                    "Steady reference changed by >0.05 droplets/cm³"
                )


def edge(air, speeds):
    """Check the one-size transition at neighbouring speeds in C1."""
    control, pair, nb = seed(air, 1.0)
    for w in speeds:
        base = solve(control, nb, w, "pause")[0]
        bg, frag, _ = solve(pair, nb, w, "pause")
        gain = bg + frag - base
        print(w, base, bg, frag, gain, 100 * gain / base, flush=True)


if __name__ == "__main__":
    reference()
    print("level history population control bg frag peak(%) gain gain(%)")
    for level in (4, 6):
        compare(level)
    for history in ("early", "late", "pause"):
        compare(6, history)
    print("C1 speed control background fragments gain gain(%)")
    edge("C1_pause", (0.385, 0.390, 0.395, 0.425))
    edge("C1_upper", (0.420, 0.425, 0.430, 0.435))
