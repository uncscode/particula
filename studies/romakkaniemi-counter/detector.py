"""Test exit diameter choices for the median and largest two-stream gaps."""

from dataclasses import replace

from simulate import cases, midpoint, read


def main():
    """Recalculate both vapor contrasts for three wet exit diameters."""
    config = dict(cases())
    pairs = read("pairs")
    print("case,wet_nm,both,low_nm,high_nm,gap_nm")
    for i in (45, 31):
        for wet in (800, 1000, 1200):
            for both in (False, True):
                row = pairs.filter(case=i, both=both).row(0, named=True)
                low = replace(
                    config[i],
                    s=row["s_pct"],
                    threshold=wet,
                    sheath=float(both),
                    method="BDF",
                    rtol=1e-5,
                    limit=0.12,
                )
                high = replace(low, core=3.0, base=3.0)
                a, b = midpoint(low), midpoint(high)
                if (
                    wet == 1000
                    and abs(a - b - row["corrected_delta_nm"]) > 0.01
                ):
                    raise ValueError("Reference gap differs by over 0.01 nm")
                print(i, wet, both, a, b, a - b, sep=",", flush=True)


if __name__ == "__main__":
    main()
