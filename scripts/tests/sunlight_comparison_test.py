"""Fast checks for the offline oxygen comparison and its disk boundary."""

import csv
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from studies.sunlight.high_altitude import (
    comparison,
    controls,
    reduced,
    restart,
)
from studies.sunlight.high_altitude.chemistry import Case, audit, integrate

CASE = Case("all", "background", 0.01)
SAVED = Path(comparison.__file__).parent / "results"


def test_matrix():
    """The thermal group must never leak into the stress matrix."""
    groups = list(comparison.groups())
    assert all(group[0].mode == "prompt" for group in groups)
    cases = [case for group in groups for case in group]
    assert len(set(cases)) == len(cases) == 294
    assert sum(case.thermal for case in cases) == 10
    assert sum(case.stress != "central" for case in cases) == 144
    assert all(
        case.mixture == "background" and not case.thermal
        for case in cases
        if case.stress != "central"
    )


@pytest.mark.parametrize(
    "case",
    [
        CASE,
        Case("without_association", "background", 0.001, "3km", "loss2+"),
        Case("prompt", "clean", 0.01, thermal=True),
    ],
)
def test_independent(case):
    """Check saved traces and extents against fresh independent solves."""
    _, row = comparison.evaluate(case)
    path = SAVED / ("thermal.csv" if case.thermal else "matrix.csv")
    with path.open() as stream:
        (saved,) = [
            r
            for r in csv.DictReader(stream)
            if (
                r["mode"],
                r["mixture"],
                float(r["peak"]),
                r["dry"],
                r["stress"],
            )
            == (case.mode, case.mixture, case.peak, case.dry, case.stress)
        ]
    for key, value in row.items():
        if key.endswith("_ppb"):
            assert float(saved[key]) == pytest.approx(value, abs=2e-5, rel=0)
    if case == CASE:
        assert row["competition"] < 0.001
        assert row["lifetime_s"] < 0.001
        assert row["time_ratio"] < 0.001
        assert row["association_ppb"] > 0
        assert float(saved["O3_peak"]) < -0.1


def test_reduced_rhs_uses_case_switches():
    """The three-argument derivative gets its channel switches from Case."""
    state = np.zeros(9)
    state[1] = 1e-8
    rates = reduced.rhs(CASE, 43200, state)
    assert rates[5] > 0 and rates[6] == 0
    thermal = replace(CASE, mode="without_association", thermal=True)
    rates = reduced.rhs(thermal, 43200, state)
    assert rates[5] == 0 and rates[6] > 0


def test_inactive_thermal_bdf():
    """A disabled thermal extent stays exactly zero even with association."""
    case = Case("all", "clean", 0.001, "3km")
    trace = reduced.reduced(case, comparison.SAMPLES)
    assert trace.states[-1, 12] > 0
    assert np.all(trace.states[:, 13] == 0)
    bad = trace.states.copy()
    bad[-1, 13] = 1e-30
    with pytest.raises(ValueError, match="inactive channel extent"):
        audit(case, bad, seconds=trace.seconds)


def test_thermal():
    """The analytic control preserves the strict day input boundary."""
    with pytest.raises(ValueError):
        Case("all", "background", 0, thermal=True)
    result = controls.isolated()
    assert result["remaining_ppb"] == pytest.approx(7.682985, abs=1e-6)
    assert result["error_ppb"] <= 2e-5


@pytest.mark.parametrize("split", [21600, 32123, 64800])
def test_disk(tmp_path, split):
    """Retain gross turnover and clock, including a non-knot ramp split."""
    reference = comparison.sampled(integrate(CASE, comparison.SAMPLES))
    path = tmp_path / "run"
    assert restart.replay(path, CASE, split, reference) <= 2e-5
    digest = sha256(path.read_bytes()).hexdigest()
    for wrong in (
        replace(CASE, peak=0.001),
        replace(CASE, dry="2km"),
        replace(CASE, mode="delay"),
        replace(CASE, thermal=True),
    ):
        with pytest.raises(ValueError, match="history"):
            restart.resume(path, digest, wrong, split)
    with pytest.raises(ValueError, match="history"):
        restart.resume(path, digest, CASE, 21600 if split != 21600 else 32123)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="corrupt"):
        restart.resume(path, digest, CASE, split)


def test_invalid_payload(tmp_path):
    """Exercise semantic checks even with an updated artifact checksum."""
    path = tmp_path / "bad.npz"
    restart.save(path, CASE, 32123)
    with np.load(path) as saved:
        t, y, metadata = saved["seconds"], saved["states"], saved["metadata"]
    for column in (0, 6, 14):
        bad = y.copy()
        bad[-1, column] += 0.01
        np.savez(path, seconds=t, states=bad, metadata=metadata)
        with pytest.raises(ValueError):
            restart.resume(
                path, sha256(path.read_bytes()).hexdigest(), CASE, 32123
            )
    t[np.searchsorted(t, 120)] = 121
    np.savez(path, seconds=t, states=y, metadata=metadata)
    with pytest.raises(ValueError, match="clock"):
        restart.resume(path, sha256(path.read_bytes()).hexdigest(), CASE, 32123)


@pytest.mark.parametrize(
    "times",
    [[0], [0, 0], [0, np.nan], [1, 0], [[0, 1]], [0, np.inf], [0, 86401]],
)
def test_clock(times):
    """A malformed clock cannot bypass exact dark checks."""
    with pytest.raises(ValueError, match="clock"):
        audit(CASE, np.stack([CASE.initial] * 2), seconds=times)


@pytest.mark.parametrize("column", [6, 14])
def test_sunset(column):
    """Even tiny increases in dose or photolysis are invalid."""
    states = np.stack([CASE.initial] * 2)
    states[-1, column] = 1e-12
    with pytest.raises(ValueError, match="sunset"):
        audit(CASE, states, seconds=[64800, 64801])


def test_failures(monkeypatch):
    """Fail closed on incomplete solves or nonfinite comparisons."""
    monkeypatch.setattr(
        reduced, "solve_ivp", lambda *a, **k: SimpleNamespace(success=False)
    )
    with pytest.raises(RuntimeError, match="BDF"):
        reduced.reduced(CASE, comparison.SAMPLES)
    for error in (np.nan, 2.001e-5):
        with pytest.raises(ValueError):
            comparison.agreement(np.zeros(1), np.array([error]))


def test_native_history():
    """Check all analytic history integrals independently of the ODE."""
    saved = json.loads((SAVED / "controls.json").read_text())
    for kind in ("dark", "constant", "linear"):
        _, history, exact = controls.forcing(kind)
        values = history["series"]["values"]
        assert np.trapezoid(values, history["times_s"]) == pytest.approx(
            exact, rel=1e-12, abs=0
        )
        assert saved[kind]["extent_ppb"] <= 2e-5
        assert saved[kind]["trace_ppb"] <= 2e-5
        assert saved[kind]["dose"] == pytest.approx(exact, rel=1e-12, abs=0)
    assert saved["linear"]["relative_dose"] == pytest.approx(
        -3.9664e-5, rel=1e-4
    )


def test_native_interval():
    """Exercise the actual RK23 binding without running three whole days."""
    case, history, _ = controls.forcing("dark")
    history["times_s"] = [0, 300]
    history["series"].update(values=[0.0, 0.0], qc=[0, 0])
    observed = controls.native(case, history)
    expected = integrate(case, [300])
    row = expected.states[expected.seconds == 300]
    comparison.agreement(observed[1:], row)
    assert observed[-1, 8] > 0


def test_saved_cases():
    """Verify row identities, storage by source and comparison decisions."""
    expected = [case for group in comparison.groups() for case in group]
    for thermal, name in [(True, "thermal.csv"), (False, "matrix.csv")]:
        with (SAVED / name).open() as stream:
            rows = list(csv.DictReader(stream))
        for row, case in zip(
            rows, (c for c in expected if c.thermal == thermal), strict=True
        ):
            assert (
                row["mode"],
                row["mixture"],
                float(row["peak"]),
                row["dry"],
                row["stress"],
                row["thermal"],
            ) == (
                case.mode,
                case.mixture,
                case.peak,
                case.dry,
                case.stress,
                str(case.thermal),
            )
            assert float(row["NO3_final_ppb"]) == pytest.approx(
                float(row["association_ppb"]) + float(row["thermal_ppb"]),
                abs=2e-7,
                rel=0,
            )
            assert float(row["bdf_error"]) <= 2e-5
            assert float(row["refined_error"]) <= 2e-5
            if thermal:
                assert "trace_ok" not in row
            elif case.mode != "prompt":
                assert row["instant_ok"] == row["lifetime_ok"] == "True"
                worst = max(
                    abs(float(row[k + "_peak"])) for k in ("NO", "NO2", "O3")
                )
                assert row["trace_ok"] == str(worst < 0.1)


def test_sunset_decay():
    """An atom already present may still stabilize after the source stops."""
    states = np.stack([CASE.initial] * 2)
    states[:, 6] = 1e-4
    states[1, 7] = 9e-5
    states[:, :6] += states[:, 6:14] @ CASE.net
    audit(CASE, states, seconds=[64800, 64800.00004])
    assert states[0, 4] > states[1, 4] > 0


def test_same_dose_different_history(tmp_path):
    """A zero-integral sine harmonic preserves dawn and whole-day dose."""

    class Alternate(Case):
        def light(self, t):
            phase = np.pi * (t - 21600) / 43200
            return super().light(t) * (1 + 0.8 * np.cos(phase))

    path = tmp_path / "prefix.npz"
    changed = Alternate("all", "background", 0.01)
    assert changed.light(21600) == CASE.light(21600)
    assert changed.light(30000) != CASE.light(30000)
    digest = restart.save(path, CASE, 21600)
    with pytest.raises(ValueError, match="canonical"):
        restart.resume(path, digest, changed, 21600)
    with pytest.raises(ValueError, match="canonical"):
        restart.save(path, changed, 21600)


@pytest.mark.parametrize("split", [21600, 32123])
def test_resealed_prefix(tmp_path, split):
    """Reject a balanced disabled flux and a monotone interior dose edit."""
    path = tmp_path / "prefix.npz"
    restart.save(path, CASE, split)
    with np.load(path) as data:
        t, y, metadata = data["seconds"], data["states"], data["metadata"]
    if split == 21600:
        y[-1, 13] += 0.01
        y[-1, :6] += 0.01 * CASE.net[7]
        reason = "inactive"
    else:
        y[t == 30000, 14] += 0.005
        assert np.all(np.diff(y[:, 14]) >= 0)
        reason = "dose"
    np.savez(path, seconds=t, states=y, metadata=metadata)
    with pytest.raises(ValueError, match=reason):
        restart.resume(path, sha256(path.read_bytes()).hexdigest(), CASE, split)


@pytest.mark.parametrize(
    "mode,disabled",
    [
        ("prompt", [7, 9, 10, 11, 12, 13]),
        ("delay", [9, 10, 11, 12, 13]),
        ("abstraction", [9, 10, 12, 13]),
        ("association", [9, 10, 11, 13]),
        ("return", [9, 11, 12, 13]),
        ("without_association", [12, 13]),
        ("all", [13]),
    ],
)
def test_inactive_modes(mode, disabled):
    """A disabled channel is exactly zero even below balance tolerances."""
    case = replace(CASE, mode=mode)
    for col in disabled:
        state = case.initial
        state[col] = 1e-20
        with pytest.raises(ValueError, match="inactive"):
            audit(case, state[None])


def test_native_ramp():
    """Compare one native sunrise ramp to a scalar prompt balance."""
    from scipy.integrate import solve_ivp

    case, history, _ = controls.forcing("linear")
    history["times_s"] = [0, 300]
    series = history["series"]
    series.update(values=series["values"][72:74], qc=[0, 0])
    peak = series["values"][1]
    assert peak > 0
    k = case.scale * 3e-12 * np.exp(-1500 / 275.154)

    def rhs(t, y):
        no = y[0]
        light = peak * t / 300 * (20 - no)
        return [light - k * no * (40 + no), light]

    solution = solve_ivp(
        rhs, (0, 300), [0.0, 0.0], method="DOP853", rtol=1e-12, atol=1e-14
    )
    assert solution.success
    no, light = solution.y[:, -1]
    observed = controls.native(case, history)[-1]
    expected = np.array([no, 20 - no, 40 + no, -no, light, light - no])
    comparison.agreement(observed[[0, 1, 2, 3, 6, 8]], expected)


def test_suffix_dose(tmp_path, monkeypatch):
    """A correct prefix and endpoint cannot excuse drift in the suffix."""
    path = tmp_path / "prefix.npz"
    digest = restart.save(path, CASE, 21600)
    march = restart._march

    def corrupt(*args):
        trace = march(*args)
        trace.states[trace.seconds == 30000, 14] += 0.005
        return trace

    monkeypatch.setattr(restart, "_march", corrupt)
    with pytest.raises(ValueError, match="dose"):
        restart.resume(path, digest, CASE, 21600)


@pytest.mark.parametrize("stress", ["slow", "fast"])
def test_dark_stress(stress):
    """The analytic dark solution must use the imposed titration rate."""
    _, row = comparison.evaluate(Case("all", "dark", 0, stress=stress))
    assert row["dark_error"] <= 2e-5


@pytest.mark.parametrize("mode", ["all", "association"])
@pytest.mark.parametrize("dark", [True, False])
def test_dark_nitrate(mode, dark):
    """Without thermal chemistry no nitrate can form before first light."""
    case = Case(mode, "dark", 0) if dark else replace(CASE, mode=mode)
    state = case.initial
    state[5] = 1e-10
    with pytest.raises(ValueError, match="dark production"):
        audit(case, state[None], seconds=[86400 if dark else 21600])


def test_boolean_clock():
    """False and True cannot stand in for elapsed seconds."""
    with pytest.raises(ValueError, match="clock"):
        audit(
            CASE, np.stack([CASE.initial] * 2), seconds=np.array([False, True])
        )
