"""Check the highlighted numbers and freeze the alternative amplitude comparison."""

import csv
from pathlib import Path

from study import write_rows

P = Path(__file__).resolve().parent


def find(file, **values):
    with (P / file).open() as f:
        matching = [
            r for r in csv.DictReader(f) if all(r[k] == v for k, v in values.items())
        ]
    assert len(matching) == 1
    return matching[0]


def main():
    s = find("smooth-checks.csv", case="smooth_0.5_1.25")
    base = find("transport.csv", case="radar")
    ref = find("transport.csv", case="fixed_0")
    fit = find("smooth-scores.csv", case="smooth_0.5_1.25", model="common")
    out = find("smooth-blocks.csv", case="smooth_0.5_1.25", model="common", start="130")
    a, b = (float(base[k]) for k in ["early_pair", "late_pair"])
    y = (a * float(s["early"]) + b * float(s["late"])) / (a + b)
    predicted = float(out["predicted"]) * y / float(fit["beta1"])
    actual = float(out["observed"])
    early = find("small-pool.csv", frame="radar", phase="2")
    late = find("small-pool.csv", frame="radar", phase="3")
    fraction = (
        float(late["classified_per_pair"]) - float(early["classified_per_pair"])
    ) / float(early["small_per_pair"])
    assert round(float(ref["late_over_early"]), 2) == 10.84
    assert round(float(s["early"]), 2) == 6.53 and round(float(s["late"]), 2) == 6.56
    assert round(float(out["predicted"])) == 3545 and round(actual) == 569
    assert round(predicted) == 2277
    row = dict(
        inverse_pooled_yield=y,
        fitted_yield=float(fit["beta1"]),
        observed_flux=actual,
        fitted_forward_flux=float(out["predicted"]),
        inverse_pooled_forward_flux=predicted,
        ratio_with_pooled_yield=predicted / actual,
        extra_early_small_ice_fraction=fraction,
    )
    write_rows(P / "headline-check.csv", [row])


if __name__ == "__main__":
    main()
