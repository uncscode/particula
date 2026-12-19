"""Discriminating limits for the development measurements and pricing."""

import json
from collections import Counter
from dataclasses import replace
from math import pi
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from coupled import Frame, simulate
from feasibility import (
    _compare_events,
    allowance,
    effects,
    intervals,
    read_pilot,
    required,
    summarize,
)
from growth import Chamber, wet_flux
from numpy.testing import assert_allclose, assert_array_equal
from pilot import (
    END,
    FILM,
    GAS,
    IDS,
    LEVELS,
    TAGS,
    UNIT,
    VOLUME,
    main,
    observe,
    run,
    tickets,
)


def test_same_grid_dry(monkeypatch):
    """Two jumps with the same reactant sizes in both channel orderings."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "sd-g2"))
    import finite_box as dry

    times = LEVELS["grid"][2]
    tags = [(1, 0)] * 4
    draws = [(1.5, 0), (1.6, 0.5), (100, 0)]
    z = iter(item[0] for item in draws)
    rng = SimpleNamespace(
        exponential=lambda scale: next(z) * scale,
        random=iter(u for _, u in draws).__next__,
    )
    direct = dry.simulate(Counter(tags), 1, VOLUME, times, rng)
    frames = simulate(
        tags,
        UNIT,
        [0] * 4,
        [GAS[0], 0],
        volume_m3=VOLUME,
        vapor_lane=1,
        draws=draws,
        times=times,
        growth_rtol=1e-8,
        clock_rtol=1e-8,
    )
    assert [Counter(f.tags) for f in frames if f.pair is None] == direct
    assert [c.total() for c in direct] == [3, 2]
    for f in frames:
        assert f.uptake_kg == f.release_kg == 0
        assert_array_equal(f.film_kg, 0)
        assert_array_equal(f.gas_kg_m3, [GAS[0], 0])


def test_growth_control():
    """A wrong gas lane or stale initial area must change this result."""
    cores = UNIT * TAGS
    assert (wet_flux(0, cores, np.array(FILM), GAS[1]) > 0).all()
    expected = Chamber(cores, VOLUME, 0).grow(FILM, GAS[::-1], END, rtol=1e-8)
    (end,) = run(None, "base")
    assert end.tags == TAGS
    assert end.gas_kg_m3[0] == GAS[0]
    assert end.gas_kg_m3[1] < GAS[1]
    assert end.uptake_kg > end.release_kg > 0
    assert_allclose(
        [*end.film_kg, *end.gas_kg_m3[::-1], end.uptake_kg, end.release_kg],
        expected,
        rtol=1e-10,
        atol=0,
    )

    def area(film):
        return (
            sum(
                4 * pi * (1e-24 + 3 * m / (4 * pi * 1200)) ** (2 / 3)
                for m in film
            )
            / VOLUME
        )

    metrics = observe(end)
    assert_allclose(metrics["area"], area(expected[:4]), rtol=1e-12)
    assert metrics["area"] > 1.001 * area(FILM)
    assert_allclose(
        metrics["sink"], VOLUME * (GAS[1] - expected[4]), rtol=1e-12
    )


def test_composition_swap():
    """Exchange one A and B between unequal products, keeping all totals."""
    # (AA, BB) -> (AB, AB), at fixed but unequal coating masses.
    f = Frame(
        END, ((2, 0), (0, 2)), np.array([1e-21, 3e-21]), np.array(GAS), 0, 0
    )
    g = replace(f, tags=((1, 1), (1, 1)))
    a, b = observe(f), observe(g)
    for name in (
        "area",
        "moment",
        "number",
        "sink",
        "gain",
        "count_12",
        "count_15",
    ):
        assert_allclose(a[name], b[name], rtol=1e-14)
    assert a["mixed"] == 0 and b["mixed"] == 1
    assert a["joint_A_15"] == a["joint_B_15"] == 0.5
    assert b["joint_mixed_15"] == 1
    assert not np.allclose(
        wet_flux(0, UNIT * f.tags, f.film_kg, GAS[1]),
        wet_flux(0, UNIT * g.tags, g.film_kg, GAS[1]),
        atol=0,
        rtol=1e-3,
    )


def test_zero_flux_boundary():
    """Straddle the first pair CDF boundary at a prescribed endpoint tie."""
    for uniform, pair in [(np.nextafter(1 / 6, 0), (0, 1)), (1 / 6, (0, 2))]:
        event, end = simulate(
            TAGS,
            UNIT,
            FILM,
            GAS,
            volume_m3=VOLUME,
            vapor_lane=1,
            times=[END],
            draws=[(6 * END, uniform)],
            kernel=lambda *args: VOLUME,
            flux=lambda t, c, m, v: np.zeros_like(m),
        )
        assert event.time_s == end.time_s == END
        assert event.pair == pair
        assert len(end.tags) == 3
        assert_array_equal(end.gas_kg_m3, GAS)
        assert end.uptake_kg == end.release_kg == observe(end)["gain"] == 0
        assert observe(end)["mixed"] == (0 if pair == (0, 1) else 1 / 3)


@pytest.mark.parametrize(
    "fault", [None, "wrong_lane", "pre_merge", "lost_gas", "lost_film"]
)
def test_first_exchange_fault(monkeypatch, fault):
    """Force a merger before exchange, with no subsequent rounding by jumps."""
    rhs = Chamber.rhs

    def corrupt(box, t, state, flux):
        delta = rhs(box, t, state, flux)
        if len(box.cores_kg) == 1:
            if fault == "wrong_lane":
                delta[-4], delta[-3] = delta[-3], delta[-4]
            elif fault == "pre_merge":
                delta[-3] *= 2  # two parents charged for one product
            elif fault == "lost_gas":
                delta[-3] = 0
            else:
                delta[0] = 0
        return delta

    def exchange():
        return simulate(
            TAGS[:2],
            UNIT,
            FILM[:2],
            GAS,
            volume_m3=VOLUME,
            vapor_lane=1,
            times=[END],
            draws=[(END / 2, 0)],
            kernel=lambda *args: VOLUME,
            flux=lambda t, c, m, v: np.full_like(
                m, 1e-22 if len(m) == 1 else 0
            ),
        )

    if fault is None:
        jump, end = exchange()
        assert jump.uptake_kg == end.release_kg == 0
        assert end.gas_kg_m3[0] == GAS[0]
        assert_allclose(
            [end.uptake_kg, VOLUME * (GAS[1] - end.gas_kg_m3[1])],
            1e-22 * END / 2,
            rtol=1e-12,
            atol=0,
        )
    else:
        monkeypatch.setattr(Chamber, "rhs", corrupt)
        with pytest.raises(ArithmeticError, match="budget|Inert"):
            exchange()


def test_material_cdfs():
    """Normalize each material separately, retaining the overflow product."""
    f = Frame(
        END, ((1, 0), (1, 2)), np.array([1e-21, 3e-21]), np.array(GAS), 0, 0
    )
    m = observe(f)
    assert m["count_12"] == m["A_12"] == 0.5
    assert m["B_12"] == 0
    assert m["C_12"] == 0.25
    assert m["joint_mixed_16"] == m["joint_A_12"] == 0.5
    product = replace(f, tags=((2, 2),), film_kg=np.array([4e-21]))
    m = observe(product)
    assert m["joint_mixed_inf"] == 1
    assert m["count_16"] == m["C_16"] == 0


def test_price_and_effects():
    """Use per-path differences, a mixed absolute/relative budget and a floor."""
    rows = [
        dict(metrics=dict(area=a, sink=s)) for a, s in [(4, 2), (3, 1), (2, 4)]
    ]
    assert_array_equal(effects(rows), [[0.25, -1], [0.5, 2]])
    lo, hi = intervals(np.ones((32, 2)), np.array([0.5, 0.25]))
    assert_array_equal(lo, [0.5, 0.75])
    assert_array_equal(hi, [1.5, 1.25])
    assert allowance("gain", {"uptake": 3, "release": 2}) == 0.05
    assert required(0, 1, 1) == required(0, 0, 1) == 128
    with pytest.raises(ValueError, match="zero allowance"):
        required(1, 0, 1)
    assert required(1, 0.1, 1) == 385
    assert required(1, 0.1, 896) > 1500
    assert len({tuple(tickets(i)) for i in IDS}) == 32


def test_refusal(tmp_path, monkeypatch):
    """Preserve a failed attempt and refuse to analyze the partial pilot."""

    def refuse(*args):
        raise ArithmeticError("Unresolved exchange budget")

    monkeypatch.setattr("pilot.run", refuse)
    path = tmp_path / "attempt.jsonl"
    with path.open("x") as stream, pytest.raises(ArithmeticError):
        main(stream)
    attempt, failure = map(json.loads, path.read_text().splitlines())
    assert attempt["path_id"] is None and attempt["level"] == "base"
    assert "budget" in failure["failure"]
    with pytest.raises(ValueError, match="failed"):
        read_pilot(path)


def test_complete_log(tmp_path, monkeypatch, capsys):
    """Analysis requires one complete, ordered record for every input."""

    def unchanged(path_id, level):
        return [
            Frame(t, TAGS, np.array(FILM), np.array(GAS), 0.0, 0.0)
            for t in LEVELS[level][2]
        ]

    monkeypatch.setattr("pilot.run", unchanged)
    path = tmp_path / "complete.jsonl"
    with path.open("x") as stream:
        main(stream)
    summarize(read_pilot(path))
    output = capsys.readouterr().out
    assert "family 896" in output
    assert "51000031 4 0.0 0.0" in output
    lines = path.read_text().splitlines()
    for bad in (
        lines[:-1],
        lines + lines[-1:],
        lines[:8] + lines[:8] + lines[16:],
    ):
        path.write_text("\n".join(bad))
        with pytest.raises(ValueError):
            read_pilot(path)
    result = json.loads(lines[1])
    result["metrics"]["gain"] = 1e-22
    lines[1] = json.dumps(result)
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="observations"):
        read_pilot(path)


@pytest.fixture
def zero_log(tmp_path, monkeypatch):
    """Mix no-event controls with 3+1 paths and a jump tied at 0.12 s."""

    def synthetic(path_id, level):
        current = Frame(0, TAGS, np.array(FILM), np.array(GAS), 0, 0)
        frames = []
        if path_id == IDS[0]:
            for t, tags in [
                (0.06, ((2, 0), (0, 1), (0, 1))),
                (0.12, ((2, 1), (0, 1))),
            ]:
                film = current.film_kg
                merged = np.array([film[0] + film[1], *film[2:]])
                current = replace(
                    current, time_s=t, tags=tags, film_kg=merged, pair=(0, 1)
                )
                frames.append(current)
        return frames + [
            replace(current, time_s=t, pair=None) for t in LEVELS[level][2]
        ]

    monkeypatch.setattr("pilot.run", synthetic)
    path = tmp_path / "zero.jsonl"
    with path.open("x") as stream:
        main(stream)
    return path


def test_zero_gross_rounding(zero_log, capsys):
    """The solver's trimer sum loses half an ulp without any exchange."""
    records = read_pilot(zero_log)
    gains = [row["metrics"]["gain"] for row in records["base"]]
    assert gains[1] == -1.88079096131566e-37
    assert gains[0] == gains[2] == 0
    summarize(records)
    output = capsys.readouterr().out
    gain = next(
        line.split() for line in output.splitlines() if line.startswith("gain ")
    )
    assert float(gain[3]) > 0
    assert gain[-2:] == ["128", "128"]


def _reject(path, rows, capsys):
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        summarize(read_pilot(path))
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "index, field, value",
    [
        (8, "failure", "aborted"),
        (-1, "completed_s", None),
        (-1, "completed_s", 0),
        (8, "attempt_s", 0),
        (9, "seconds", float("inf")),
        (9, "seconds", 0),
        (9, "seconds", 1e6),
        (9, "path_id", float(IDS[0])),
    ],
)
def test_invalid_record(zero_log, index, field, value, capsys):
    """Reject failed attempts, inconsistent timing and wrong ID types."""
    rows = list(map(json.loads, zero_log.read_text().splitlines()))
    rows[index][field] = value
    _reject(zero_log, rows, capsys)


@pytest.mark.parametrize(
    "changes",
    [
        {"pair": [1, 0]},
        {"gas_kg_m3": [42, GAS[1]]},
        {"uptake_kg": 1e-22},
        {"uptake_kg": 1e-22, "release_kg": 1e-22},  # decreases by next jump
        {"time_s": -1},
        {"tags": [[1, 1], [1, 0], [0, 1]]},
        {"film_kg": [2e-21, 1e-21]},
        {"film_kg": [2e-21, 3e-21, -1e-21]},
        {"film_kg": [2e-21, float("nan"), 1e-21]},
    ],
)
def test_invalid_intermediate_frame(zero_log, changes, capsys):
    """Enforce jump and exchange invariants before the last observation."""
    rows = list(map(json.loads, zero_log.read_text().splitlines()))
    rows[9]["frames"][0].update(changes)
    _reject(zero_log, rows, capsys)


@pytest.mark.parametrize(
    "fault",
    ["missing_event", "control", "bad_tie", "film_rounding", "zero_control"],
)
def test_corrupt_history(zero_log, fault, capsys):
    """Mutate the first control or paired path, keeping the endpoint plausible."""
    rows = list(map(json.loads, zero_log.read_text().splitlines()))
    frames = rows[9]["frames"]
    match fault:
        case "missing_event":
            frames.pop(0)
        case "control":
            rows[1]["frames"].insert(0, frames[0])
        case "bad_tie":
            tied = rows[15]["frames"]
            tied[1], tied[2] = tied[2], tied[1]
        case "film_rounding":
            # Recompute the terminal metrics consistently with the altered film.
            for frame in frames[1:]:
                frame["film_kg"][0] = np.nextafter(frame["film_kg"][0], 0)
            rows[9]["metrics"] = observe(Frame(**frames[-1]))
        case "zero_control":
            # Equal U and E would satisfy both net balances.
            end = rows[7]["frames"][-1]
            end["uptake_kg"] = end["release_kg"] = 1e-22
            rows[7]["metrics"] = observe(Frame(**end))
    _reject(zero_log, rows, capsys)


def test_clock_classification():
    """Identical pairs can move through a clock or onto an endpoint."""

    def events(times):
        return [{"frames": [{"pair": [0, 1], "time_s": t} for t in times]}]

    changed, dt, crossings = _compare_events(
        events([0.10, 0.12, 0.23]), events([0.12, 0.13, 0.24])
    )
    assert changed == 0 and dt == pytest.approx(0.02)
    assert crossings == {0.12: 2, 0.24: 1}


def test_clock_before_divergence():
    """Keep earlier shifts, but never rematch indices after a different merge."""

    def path(first, second, last):
        return [
            {
                "frames": [
                    {"pair": [0, 1], "time_s": first},
                    {"pair": second, "time_s": 0.18},
                    {"pair": [0, 1], "time_s": last},
                ]
            }
        ]

    base = path(0.119, [0, 2], 0.23)
    other = path(0.121, [1, 2], 0.24)
    for length in (1, 3):
        variant = [{"frames": other[0]["frames"][:length]}]
        changed, dt, crossings = _compare_events(base, variant)
        assert changed == 1 and dt == pytest.approx(0.002)
        assert crossings == {0.12: 1, 0.24: 0}


def test_interval_spread():
    """The two-effect envelope must include both Bonferroni t endpoints."""
    sample = np.column_stack((np.arange(32), -np.arange(32) * 1e-24))
    lo, hi = intervals(sample, np.zeros(2))
    # t(31, 0.9875) is about 2.356. Both effects have the same standardized spread.
    mean = sample.mean(axis=0)
    se = sample.std(axis=0, ddof=1) / np.sqrt(len(sample))
    assert_allclose((mean - lo) / se, 2.356, rtol=0.001)
    assert_allclose((hi - mean) / se, 2.356, rtol=0.001)
