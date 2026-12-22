# Packing reduced CUDA scoring time in all 14 measured synthetic pairs

For 8,193 draws, [packed scoring](scoring_modes.md) took **1.189 s**
on sparse inputs and **2.232 s** on dense inputs. Optimized scoring took
3.183 s on each. Every independent check met its
[frozen prediction](timing_s4.md). The two warmups included extra copies
to check the contrasts before heap selection. We excluded them from the
speed comparisons. In the sparse warmup, packed scoring took 352.734 ms
and optimized scoring took 319.028 ms.

**Keep the [one-hour hold](admission.md).** Only sparse packed scoring
fell within the illustrative four-hour balance. Its conditional estimate
leaves just 83.872 s before any candidate work, new overhead or output.
Five later tiles in the longer check exceeded the illustrative 17.15 ms.
The synthetic support pattern and a few seconds of execution cannot
establish a physical runtime or sustained rate.

## Paired observations

Each call used 220,575 + 6 × 128 rows, 128 × 4,096 tiles and all 896
contrasts. Sparse inputs kept 27 baseline columns and eight shifts per
variant in every group. Dense inputs kept all 128 columns. These are
constructed full-precision values. Only support counts and positions are
modeled. Any nonzero value keeps an entire column. We used the S2 hashing
procedure on fresh inputs. No S2 tables or timings entered the fits.

Times are synchronized wall milliseconds. Short rows show the median
of three calls per mode and the median of three optimized / packed
ratios. Each longer row is one pair. The final column gives the median
time for the partial tile in the same mode order.

| Input | Draws | Optimized | Packed | Speedup | Tail (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse | 1,536 | 677.20 | 302.70 | 2.24× | None |
| Sparse | 1,681 | 734.00 | 321.42 | 2.28× | 9.23 / 3.88 |
| Sparse | 8,193 | 3,183.34 | 1,188.91 | 2.68× | 1.74 / 0.74 |
| Dense | 1,536 | 675.45 | 494.13 | 1.37× | None |
| Dense | 1,681 | 734.27 | 536.38 | 1.37× | 9.21 / 8.47 |
| Dense | 8,193 | 3,183.01 | 2,231.66 | 1.43× | 1.70 / 1.02 |

The timer includes validation, transfers, preparation, synchronized
checks, selection and diagnostics through return. Unlike [S2](timing_s2.md),
external logging, archive checks, comparisons and caller cleanup are
outside it. The fit median from the point check to preparation completion
rose from 1.151 to 1.433 ms on sparse inputs and 1.121 to 1.793 ms on
dense inputs. This includes point readback. The first tile includes
deferred heap allocation in packed mode.

## Prediction checks

Each fit had ten fill tiles and just **two** subsequent full tiles.
Fixed work includes setup and finish once. The first three columns of
times are separate maxima in ms over the three fits. The next two show
slowest observed / predicted total ms, including the 17-row or one-row
tail. All 12 short and four longer checks passed. No check entered a fit.

| Input and mode | Fixed | Fill | Later | 1,681 | 8,193 | Conditional 280,001 tiles (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse optimized | 101.445 | 483.710 | 48.356 | 735.80 / 1,167.87 | 3,183.34 / 4,867.13 | 20,309.902 |
| Sparse packed | 100.677 | 170.529 | 16.951 | 321.51 / 508.52 | 1,188.91 / 1,805.30 | 7,119.756 |
| Dense optimized | 98.132 | 482.143 | 48.204 | 734.77 / 1,159.64 | 3,183.01 / 4,847.25 | 20,245.955 |
| Dense packed | 98.158 | 330.221 | 33.101 | 538.36 / 841.17 | 2,231.66 / 3,373.37 | 13,902.462 |

For each longer check the 54 full tiles after fill took the following
times in ms. The 17.15 ms comparison applies to individual tiles. Only
the inclusive call totals above determine prediction success.

| Input and mode | Median | Slowest | Sample SD | Above 17.15 ms |
| --- | ---: | ---: | ---: | ---: |
| Sparse optimized | 48.076 | 48.341 | 0.060 | 54 |
| Sparse packed | 16.938 | 17.198 | 0.108 | 5 |
| Dense optimized | 48.107 | 48.361 | 0.076 | 54 |
| Dense packed | 33.359 | 33.409 | 0.022 | 54 |

Sparse packed tiles 11, 12, 36, 37 and 38 (zero-based) exceeded the
illustration. Its six full later fit tiles and nine full later short
check tiles all stayed below it. Every other series exceeded it on
all 69 later full tiles. The longer sparse maximum of 17.197743 ms
exceeded the fit maximum of 16.951376 ms. The projection retains the
frozen fit and its 1.5 factor.

### Recompute the estimates without CUDA

Run this Python block to check every prediction and the planning
subtraction from 7,203.628 s after historical wet work and overhead.
Each list contains three fit rows (total, fixed, fill, later maximum)
then four check totals in round order, all in integer nanoseconds.
The [runner](timing_s4.py) additionally checks the original private
receipts and arrays using the [offline command](timing_s4.md#execution-and-replay).

```python
records = {
    "sparse optimized": [
        (681845486, 101444688, 483710223, 48356373),
        (674083402, 96056750, 481823802, 48106029),
        (677203451, 99069480, 481913979, 48140833),
        733997480, 735801488, 731598157, 3183342184,
    ],
    "sparse packed": [
        (305069947, 100676541, 170528544, 16951376),
        (299818081, 97041105, 169099161, 16839018),
        (302698276, 99785919, 169179250, 16892597),
        321509943, 319757200, 321420056, 1188905363,
    ],
    "dense optimized": [
        (674517968, 96342589, 481797684, 48204131),
        (676175834, 98132120, 481663946, 48196877),
        (675454284, 96915261, 482143415, 48202477),
        732408922, 734269875, 734766646, 3183008994,
    ],
    "dense packed": [
        (494129298, 98157788, 329846594, 33078923),
        (493752959, 97772092, 329832808, 33081668),
        (494325280, 97918453, 330221349, 33100633),
        535604450, 538359722, 536384216, 2231658583,
    ],
}
for name, rows in records.items():
    _, fixed, fill, later = map(max, zip(*rows[:3], strict=True))
    limits = [1.5 * (fixed + fill + n * later) for n in (4, 4, 4, 55)]
    if all(x <= y for x, y in zip(rows[3:], limits, strict=True)):
        seconds = 1.5 * (fixed + fill + 279991 * later) / 1e9
        print(name, seconds, 7203.628 - seconds)
    else:
        print(name, "withheld")
```

## Evidence and limits

Freeze `3c1d2647ef1470f769a32f9da8c8deb248d79c37` preceded measurement.
On December 21, 2026 the host RTX 5060 ran cuda:0 with driver 620.85.02,
CUDA Toolkit 12.9, Warp 1.11.1, Python 3.12.12, NumPy 2.3.4 and SciPy
1.16.2. The scoring and timing suites passed 204 tests with required
CUDA and no skips. A pre-freeze guard check exposed fractional temperature
readings. We fixed both guards before the single launch.

Nineteen idle samples spanned 91.754 s. Setup through cleanup took
148.103 s including the gate, 55.948 s from heavy admission request
through exit and 0.035 s within that for admission. Measured calls took
23.212 s and warmups 2.083 s. No sampled contention, failed calls or
replacements occurred. Sampling cannot guarantee exclusive use.

All 34 calls together recorded 690 checked boundaries, 590 tiles,
35,400 logical chunks and 16,139,888,874 indices. Totals include paired
reuse and both reference warmups. Every mode reported 260,771,328 bytes
of explicit workspace. Warp pool high water reached 258,403,652 bytes,
host RSS peaked at 1,122,000 KiB and sampled free device memory stayed
at or above 7,984,316,416 bytes. Device-wide peak use remains unknown.

All paired outputs matched byte for byte with unchanged inputs. Both
warmup triples also matched the reference before heap selection. Offline
checks regenerated input hashes, compared reopened arrays, checked
summaries and warmup quantiles, and recovered counts and predictions.
The checksum list for 103 private raw files, sorted by relative path
in the C locale (`LC_ALL=C sort -k2` on the checksum lines), has SHA-256
`55e0d0175b77f553a263638d1382eb1db299ada952a15f02724ee1af6647941e`.
No physical or held-out comparison, full 35,840,001-draw run, rank
qualification or launch approval follows.
