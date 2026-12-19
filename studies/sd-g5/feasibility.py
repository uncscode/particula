"""Summarize complete development logs only. No score data or candidate."""

import sys

import numpy as np
from coupled import Frame
from journal import read_pilot
from pilot import LEVELS, observe
from scipy.stats import norm, t


def effects(rows):
    """Subtract the same-clock zero-kernel control once per path."""
    control = rows[0]["metrics"]
    return np.array(
        [
            [
                1 - row["metrics"]["area"] / control["area"],
                row["metrics"]["sink"] - control["sink"],
            ]
            for row in rows[1:]
        ]
    )


def intervals(sample, margin):
    """Use common resampled path indices for both pilot effects."""
    n = len(sample)
    mean = sample.mean(axis=0)
    half = t.ppf(0.9875, n - 1) * sample.std(axis=0, ddof=1) / np.sqrt(n)
    rng = np.random.Generator(np.random.PCG64([0x47354442, 0]))
    draws = sample[rng.integers(n, size=(20_000, n))].mean(axis=1)
    low, high = np.quantile(draws, [0.0125, 0.9875], axis=0)
    return np.minimum(mean - half, low) - margin, np.maximum(
        mean + half, high
    ) + margin


def allowance(name, means):
    """Return the full tolerance in the original metric's units."""
    if name in ("number", "area"):
        return 0.01 * means[name]
    if name == "moment":
        return 0.03 * means[name]
    if name in ("gain", "sink", "uptake", "release"):
        return 0.01 * (means["uptake"] + means["release"])
    return 0.02


def required(sd, quarter, family):
    """Normal planning estimate only, conditional on pilot spread."""
    if quarter == 0:
        if sd != 0:
            raise ValueError("Nonzero spread at zero allowance")
        return 128
    return max(
        128, int(np.ceil((norm.isf(0.025 / family) * sd / quarter) ** 2))
    )


def _events(row):
    return [f for f in row["frames"] if f["pair"] is not None]


def _side(event, clock):
    time = event["time_s"]
    return int(time > clock) - int(time < clock)


def _compare_events(base, rows):
    """Count changed paths and time the shared prefix of each pair sequence."""
    changed = 0
    crossings = dict.fromkeys(LEVELS["grid"][2], 0)
    time_error = 0
    for original, other in zip(base, rows, strict=True):
        a, b = _events(original), _events(other)
        for left, right in zip(a, b, strict=False):
            # After a different merge, indices can name different cores.
            if left["pair"] != right["pair"]:
                changed += 1
                break
            for clock in crossings:
                crossings[clock] += _side(left, clock) != _side(right, clock)
            time_error = max(time_error, abs(left["time_s"] - right["time_s"]))
        else:
            changed += len(a) != len(b)
    return changed, time_error, crossings


def _balances(records):
    """Check both cumulative phase amounts against accepted gross transfers."""
    residuals = []
    for rows in records.values():
        for row in rows:
            for frame in row["frames"]:
                m = observe(Frame(**frame))
                net = m["uptake"] - m["release"]
                residuals.extend(
                    (m["sink"] - net, m["gain"] - net, m["gain"] - m["sink"])
                )
    print(
        "frames, maximum phase residual (kg)",
        len(residuals) // 3,
        max(map(abs, residuals)),
    )


def summarize(records):
    """Print path effects, numerical shifts and shared reference pricing."""
    _balances(records)
    base = records["base"]
    metrics = base[0]["metrics"]
    samples = {
        name: np.array(
            [[row["metrics"][key] for key in metrics] for row in rows[1:]]
        )
        for name, rows in records.items()
    }
    data = samples["base"]
    means = dict(zip(metrics, data.mean(axis=0), strict=True))
    quarter = np.array([allowance(k, means) / 4 for k in metrics])
    family = len(metrics) * (3 * 2 * 4 + 4)
    sizes = []
    print("metric control mean sd quarter marginal_n simultaneous_n")
    for k, sd, q in zip(
        metrics, data.std(axis=0, ddof=1), quarter, strict=True
    ):
        # Keep raw gain statistics visible. At zero budget the validated
        # addition roundoff is deterministic given the merge history.
        spread = 0 if k == "gain" and q == 0 else sd
        sizes.append(required(spread, q, family))
        print(k, metrics[k], means[k], sd, q, required(spread, q, 1), sizes[-1])
    sample = effects(base)
    print("id number area_reduction extra_sink_kg")
    for row, pair in zip(base[1:], sample, strict=True):
        print(row["path_id"], row["metrics"]["number"], *pair)
    margin = np.zeros(2)
    costs = []
    for name, rows in records.items():
        shifts = np.abs(effects(rows) - sample).max(axis=0)
        margin = np.maximum(shifts, margin)
        seconds = np.array([r["seconds"] for r in rows[1:]])
        costs.append(seconds.mean())
        delta = samples[name] - data
        changed, time_error, crossings = _compare_events(base, rows)
        print(
            name,
            "control, min, mean, max s",
            rows[0]["seconds"],
            seconds.min(),
            seconds.mean(),
            seconds.max(),
        )
        print(
            "changed races, max matched dt, max effect shifts",
            changed,
            time_error,
            shifts,
        )
        print("matched events changing clock classification", crossings)
        print(
            "largest mean shift / quarter",
            max(abs(delta.mean(axis=0)[quarter > 0]) / quarter[quarter > 0]),
        )
        print(
            "control shifts",
            {
                k: rows[0]["metrics"][k] - metrics[k]
                for k in ("area", "sink", "gain", "uptake", "release")
            },
        )
        print(
            "max absolute shifts",
            dict(zip(metrics, abs(delta).max(axis=0).tolist(), strict=True)),
        )
    print(
        "effects mean, sd, widened limits",
        sample.mean(axis=0),
        sample.std(axis=0, ddof=1),
        *intervals(sample, margin),
    )
    print("family", family)
    number_index = list(metrics).index("number")
    marginal = required(
        data[:, number_index].std(ddof=1), quarter[number_index], 1
    )
    for n in (128, marginal, max(sizes)):
        print(
            "paths, base seconds, paired seconds",
            n,
            n * costs[0],
            n * sum(costs),
        )


if __name__ == "__main__":
    summarize(read_pilot(sys.argv[1]))
