# The first fresh candidate batch exceeded its timing limit

**Reject the timing extrapolation.** The first excluded 128-path call
took **112.856 ms** against a **110.652 ms** limit. The
[frozen rule](candidate_timing.md) stopped this development run at
that miss. No 13-path tail ran, so there is no validated 141-path
estimate. The allocation is closed, including unused IDs. No retry,
replacement, refit or held-out draw took place.

The failed prediction was for collision then growth with 128 cycles,
baseline, IDs 112,000,384–112,000,511. The fit times were 35.997,
50.326 and 37.089 ms. Twice the slowest plus 10 ms gave the limit.
The fresh call exceeded it by 2.204 ms (1.99%). All 128 paths passed
the stage and endpoint checks, with 60, 63, 5 and 0 paths ending at
one, two, three and four survivors respectively.

The fresh call took 32.516 ms through synchronized download and
endpoint checks, within the fit range of 32.006–45.446 ms. The rest
took 80.340 ms compared with 3.930–5.083 ms in the fits. This interval
includes NPZ writing, hashing, reopening and comparison, logging,
release of the result and final synchronization. The original host
draw array remained live until dispatch returned. Its cleanup falls
in residual wall time outside the per-call timer. The timers cannot
identify which part caused the delay.

## What ran

The [prototype](candidate_cuda.py) keeps separate CUDA stages for
coagulation (C) and condensation (G). GCG splits growth into two half
calls. Each G uses four internal steps. Each single-process refinement
doubles that process's passes or calls. Cycle refinement doubles the
number of complete cycles. See the [work and stream definitions](candidate_timing.md#work-per-path).

Each entry gives **median / slowest / sample SD in ms** for three
synchronized 128-path fits. Only the four variants within a row and
repetition share streams. All 72 fit calls completed before the
excluded checks began.

| Order | Cycles | Base | Collision | Growth | Cycle |
| --- | ---: | ---: | ---: | ---: | ---: |
| CG | 128 | 37.089 / 50.326 / 7.976 | 58.011 / 68.272 / 6.422 | 48.873 / 73.861 / 15.256 | 68.803 / 70.031 / 1.917 |
| CG | 256 | 68.499 / 69.800 / 1.468 | 109.339 / 112.435 / 3.781 | 87.609 / 89.865 / 2.540 | 129.914 / 132.249 / 3.241 |
| GC | 128 | 35.061 / 38.133 / 1.895 | 61.630 / 62.189 / 4.985 | 46.003 / 49.863 / 2.394 | 73.156 / 74.778 / 5.708 |
| GC | 256 | 70.311 / 71.912 / 1.773 | 112.627 / 120.779 / 5.524 | 93.367 / 94.217 / 1.692 | 129.670 / 140.613 / 6.671 |
| GCG | 128 | 46.035 / 47.572 / 1.136 | 67.683 / 67.830 / 0.572 | 80.483 / 80.856 / 1.829 | 88.512 / 89.992 / 1.603 |
| GCG | 256 | 90.645 / 93.121 / 3.163 | 134.413 / 136.569 / 4.268 | 153.967 / 157.798 / 4.741 | 172.362 / 195.589 / 14.416 |

The 72 fits took 6.245 s total. Summing one median per configuration
gives 2.064 s, including 0.348 s for the six baselines. These are
descriptive times only. At the fit medians, throughput ranged from
743 to 3,651 paths/s for individual configurations. The fits and first
excluded call together yielded 9,344 path executions across variants,
with 4,874 / 4,033 / 423 / 14 endpoints at one through four survivors.
The largest admitted pair probability was 0.030745 rounded to six decimals.

## Budget decision

The [S2 estimates](timing_s2_results.md) at 220,575 reference paths
leave 8,424.112 s in a hypothetical ten-hour development window after
179.728 s overhead, 7,016.643 s reference and 20,379.516 s conditional
scoring, using unrounded inputs. **The candidate remains unpriced.**
The miss prevents subtracting a candidate bound from that balance.
The one-hour rejection stands. Sustained scoring, final output and
required candidate sample sizes remain unresolved.

This trial used unit multiplicities with empty slots after mergers,
a study flux proposal for the pure-C Kelvin density, native inventory
coupling, current wet Brownian rates and host-generated fixed-stride
tickets. The frozen protocol's mixture-density description applies to
the [direct condensation_step_gpu call](../../particula/gpu/kernels/condensation.py),
which exposes no Kelvin density override. The
[prepared condensation path](../../particula/execution/prepared_condensation.py)
supports a uniform surface density override. This study did not time
that path. Production RNG continuation, arbitrary weights, owner
rollback and the cost of the eventual implementation remain open.
The timing checks establish no scientific accuracy, convergence or score.

## Audit trail

One host RTX 5060 on cuda:0 ran fp64 with driver 620.85.02, CUDA
Toolkit 12.9, Warp 1.11.1, Python 3.12.12 and NumPy 2.3.4. Fast math
was off, floating-point fusion enabled and the device pool enabled.
The CUDA-required study suite passed 580 tests with zero skips.
The availability gate took 203.899 s over 41 samples, ending with
all four heavy slots free. Only this job occupied a heavy slot on
entry. No competing compute process appeared in timing samples.
Sampling cannot guarantee exclusivity.

The admitted attempt took 14.185 s through wrapper cleanup. Admission
took 0.041 s. With empty private caches the cold control took 3.361 s,
warmup 0.142 s, the measured matrix through refusal 6.358 s and the
residual 4.284 s. The observed non-matrix work excluding admission was
7.787 s (11.680 s at the protocol margin). This partial accounting
cannot bound a completed evaluation. Setup through cleanup including
availability took 218.423 s. Warp pool use peaked at 4,839,432 bytes,
host RSS at 669,256 KiB and sampled free GPU memory stayed at or above
8,015,773,696 bytes. The 75 archives occupied 196,782,940 bytes.

All timings and the 580-test result apply to freeze
`136357c60959cb42db1797584581b7106068b1c2`. Offline checks verified
the archive hashes, regenerated wet tickets, reconstructed surviving
slots and core counts, checked phase budgets and reproduced the miss.
The original reader rejected this incomplete ledger with elapsed
14.18511700630188 and admission 0.04053807258605957 seconds.
Private ledger SHA-256 is
`13e03c4493068045c5bee298380912881e8c545500548f9f0d8e705ae081a94b`.
The sorted 76-file checksum list has SHA-256
`74f716498d58fceddbf0bd3df8005e12bc5458d481f35f956a3cb3450ff81aba`.

## Post-measurement checks

Review found that the original reader could price a fabricated ledger
ending in a completion record after a failure. Its replacement verifies
only the published refusal. The command in the frozen protocol is
historical. To verify the retained run offline from the repository
root, supply its directory containing the ledger and 75 NPZ archives.

```sh
PYTHONPATH=. python studies/sd-g5/candidate_timing.py --verify-refusal RUN_DIRECTORY
```

The [reader](candidate_timing.py) checks the published ledger digest
and archive bytes, verifies stage counts and reproduces the missed
limit from the three fits. It reports `unpriced`. The revised host audit
also checks the exact positions of live tickets and replays accepted
pairs to verify the surviving slots and both core identities. All 75
archives passed those checks. The 20 focused tests passed on cuda:0,
including an odd active count and an unsafe unmatched pair. The revised
code has no timing measurements. No allocation was reopened.
