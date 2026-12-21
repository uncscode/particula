# Choosing a CUDA scorer for synthetic comparisons

[The scorer](scoring_gpu.py) computes diagnostics for the
[fixed family of 896 contrasts](scoring.md). Omitting `algorithm_mode`
or setting it to `"reference"` keeps the original CUDA path. To try
the [optimized kernels](scoring_kernels.py), use the same validated
samples and an allocated resampling range.

```python
result = workload(
    samples, draws, prefix=prefix, first=first, rows=128, paths=4096,
    algorithm_mode="optimized",
)
```

The selector is keyword-only. All modes require CUDA and propagate
failures. Keep the mode with the calling experiment's records. The
returned fields and workspace calculation are identical. For a paired
replay, keep samples, counters **and tile sizes** fixed. Changing tile
boundaries can change binary64 addition order.

The reference kernel subtracts the baseline on each sampled visit.
The optimized path first computes raw summaries and point estimates.
It then replaces each nonbaseline column on the private device copy
with its paired difference. Each group of N paths has one launch over
(N, 3, 32). All seven launches must finish and pass a separate
synchronized count check before sampling.
The baseline and caller's tables stay intact. This reuses existing
storage and pays the preparation cost once per call.

For each (variant, replicate, block, metric), the kernel loads four
positions at a time and adds them in order, then handles up to three
remaining positions. Blocks still cover at most 128 positions. The
Philox indices, block accumulation, scales, support checks and both
1,201-entry tail heaps are shared. Only the expected far corner of each
grid credits completion. This catches omissions and rectangular
truncation, including reuse of stale buffers. It cannot detect arbitrary
interior corruption or compensating duplicates.

## Packing nonzero columns

Choose `algorithm_mode="packed"` to try [striped gathers](scoring_packed.py).
The GPU computes the same point summaries before changing its private
copy. For each group, keep a baseline or paired difference whenever its
minimum or maximum over **all paths** differs from zero. A single nonzero
path keeps the entire column. Summing either sign of zero starting at +0
always gives +0. The accumulation kernel writes that value explicitly for
each omitted column. All 896 contrasts, support flags and heaps remain.

The scorer stages up to 8,192 paths at a time and packs the original
device storage into 16-column stripes within each strip. The last strip
uses its actual length. Two launch counts must agree with the strip count
before sampling. Staging needs 8 MiB, released before allocating the
heaps. The column maps need at most 7,168 bytes of the existing 1 MiB
allowance for small arrays.

When `paths` is divisible by 128, one grid can cover up to four contiguous
chunks using the original tile budget and the released summary scratch.
The Philox positions, 128-position blocks and left-to-right additions
stay in order. Other tile widths keep one chunk per grid to preserve
short blocks. `chunks` counts logical chunks at the requested tile width.
Completion checks count actual grids. The reference and optimized modes
keep their original launch geometries and timing protocols.

## Rechecking the implementation

From the checkout root, run the [paired tests](scoring_optimized_test.py)
with the [original fixtures](scoring_gpu_test.py) using the
[CUDA setup](scoring.md#reproduction). Set `G5_REQUIRE_CUDA=1` and pass
both test files to pytest. The new fixtures reserve IDs 100,000,000
through 100,099,999 and prefix `0x47355354`. They check array bytes,
scalar metadata and every pre-heap contrast against the reference.
The independent direct means and sorted quantiles use the original
absolute tolerance of 1e-10 in allowance units.

Include [packed tests](scoring_packed_test.py) in the same CUDA run.
They reserve IDs 160,000,000–160,999,999 in blocks of 100,000 per case
and use prefix `0x53331000` plus the case number. They also check short
strips, a last-path shift, signed zeros, a rejected Philox word, grouped
workspace and truncated launches.

## Development timing on synthetic tables

On a GeForce RTX 5060 the optimized call took about 129 ms for 1,681
draws, down from 208 ms. Each of the twelve measured pairs favored the
optimized path. The table gives median synchronized wall times in ms
for six pairs of each kind. Speedup is the median of the six individual
reference / optimized ratios.

| Input | Reference | Optimized | Speedup | Full tile after heap fill, reference / optimized | Last 17 rows, reference / optimized |
| --- | ---: | ---: | ---: | ---: | ---: |
| Asymmetric | 208.14 | 128.99 | 1.61× | 13.67 / 7.48 | 2.30 / 1.65 |
| Dyadic | 208.14 | 128.35 | 1.62× | 13.55 / 7.44 | 2.28 / 1.65 |

Each call uploaded 52,176 reference paths and six groups of 128 paths
with four variants and 32 metrics. The explicit workspace bound was
82,435,072 bytes in either mode. Times include validation, transfers,
preparation, synchronized checks, heap selection and diagnostics.
The interval between the point and preparation checks took a median
0.36 ms on asymmetric and 0.35 ms on dyadic data. It includes downloading
and checking the point estimates and summaries, importing the kernels,
preparing the differences and checking completion. Full tiles use the median
over zero-based tiles 10–12 in each of six calls, after the 1,201-entry
heaps filled. The final partial tile has its own column.

Separate CUDA events around launches on one additional pair per table
put most of the saving in partial sums. Their summed durations went from
164.1 to 85.2 ms on asymmetric data and from 163.9 to 85.2 ms on dyadic
data. These profiles include instrumentation overhead and are excluded
from the paired wall times.

### Comparison design

The inputs, order, timers and decision were fixed before measurement.
Use driver 620.85.02, Python 3.12.12, Warp 1.11.1 and NumPy 2.3.4
with one numerical thread and an idle device. Time module loading
separately. For pair k = 0 through 15 use contiguous IDs starting at
100,100,000 + 52,944k, Philox prefix `0x47355344`, first replicate
1,681k and 128 × 4,096 tiles. These ranges are reserved for replay.
Keep each pair identical except for mode. Use even k for asymmetric
tables and odd k for the [dyadic generator](timing_cuda.py). Start
with reference on the first asymmetric pair and optimized on the first
dyadic pair. Reverse each order on every subsequent round. Warm up on
pairs 0–1, measure 2–13, then profile 14–15.

For an asymmetric table seed NumPy PCG64 with `[0x47355344, first_id]`.
For each group g in order, draw the (N, 32) baseline uniformly from
[0.26, 0.74), then add independent (N, 3, 32) shifts from [−0.24, 0.25)
to that baseline. Scale the first three columns by
`[1, 11.5, 1.3e-31] * (1 + 0.13*g)` elementwise. Subtract 0.5 from
columns 4 and 5, then multiply columns 4 through 7 by 1e-22 (zero-based).

All 16 pairs matched on array shape, dtype and byte digests, scalar
metadata and unchanged input digests. Both median paired ratios exceeded
one, the criterion for an advantage in this pilot. The timings cover
one device, one geometry and short synthetic runs. They cannot establish
a full-run budget, rank precision or scientific acceptance.
