# The idle window did not prevent CUDA contention

**Stop with no new forecast.** The [independent experiment](timing_quiet.md)
stopped before its second control. The two CUDA process IDs reported
by the guard triggered a refusal with 7,851,016,192 device bytes free,
20.785 s into the runner. The [earlier interruption](timing_b2_results.md)
occurred before the third grid fit. Both ledgers are closed, their
allocations remain reserved and neither supplies a timing estimate.

## Observed costs

The external check took 141.503 s across 29 samples. A compute process
reset the interval despite 0% reported utilization. The final 19 samples
spanned 90.859 s with no compute processes and 0% utilization. The
RTX 5060 was also clear at both admission checks. This sampling cannot
reserve the GPU or establish when contention began.

| Interval | Elapsed seconds |
| --- | ---: |
| External availability check | 141.503 |
| Preflight between wrappers | 0.245 |
| Heavy admission through cleanup, including the wait for a slot | 36.279 |
| Total, including availability | 178.027 |

Heavy admission took 12.064 s. The only completed call was the optimized
zero-kernel baseline at ID 81,000,000. Its inclusive 20.166 s included
the cold path, observer and reduction module loads of 18.930, 0.788
and 0.243 s. The control retained four members. Its flight, frame,
status, stage markers, tickets and all 32 endpoint metrics passed
offline replay. No other control, stochastic path, matched reference,
269-path check or synthetic scoring call ran in this experiment.

## Prediction limits

The reader rejected both ledgers as incomplete. All four wet and
four scoring predictions remain untested. For 52,176, 75,560, 220,575
and 319,433 paths, the baseline, combined reference and remaining
time are **unpriced**. No candidate, held-out evaluation, full scoring
or precision qualification ran. The five unresolved zero-spread bins
and [32-path timing result](timing_results.md) remain unchanged.
Neither interruption establishes whether optimized batching can meet
the one-hour limit.

## Evidence

Freeze `de34d40c365fccaf9fd1ce952012f42d7aa62c04` passed all 514 study
tests with CUDA required before the evaluation. Linux x86-64, RTX 5060
cuda:0, driver 620.85.02, CUDA Toolkit 12.9, Warp 1.11.1, Python 3.12.12,
NumPy 2.3.4 and SciPy 1.16.2 were used with empty private caches.
The original ledger still reproduced the original budget byte for byte.

The private independent ledger has SHA-256
`950e62fa929de519f2a18b1a3de8e239f95a762af32f7d99bba7d7536b0a54fd`.
The sorted three-file run checksum list has SHA-256
`3a40ae0009ee84b7820ed72db4f1d1e5e0ed2f5644515b3e29df61471bd95734`.
