# G2a development evidence

This is an opt-in feasibility and fault-detection exercise. No physical
pilot or score data were drawn. From the repository root with the project
environment active, run the following only with an available reservation.

```sh
dev-run status
dev-run heavy -- python -B -I studies/sd-g2/bounded.py
```

The runner uses Linux timeout, exclusive local accounting records and
scratch compilation. The original development launcher preceded the pilot and score modes.
The local directory .artifacts/sd-g2 holds source hashes and raw output.
The G1 prefix in the logs comes from the shared reporting function.

Host test on an NVIDIA RTX 5060, Warp 1.11.1, NumPy 2.3.4, Python 3.12.
The first run passed host checks, then NVRTC could not map memory under
a 4 MiB per-file limit. The retry bounded retained output separately from
compiler scratch and passed. Two later checks added fault and feasibility
measurements. Wall times were 2.31, 2.80, 4.72 and 6.23 s. Debits including
the full first reservation and rounding margins were 120, 4, 6 and 8 s.
The final run reached peak RSS 565,092 KiB. Raw final log SHA-256
9af06dae53d9f0e7d7efd7a06167dbcc7fed3b7bc3ba998ce54e8389b552a8d7.
The first error is preserved. No runtime claim follows from these timings.

- The direct reference matched explicit enumeration of 72 labeled pairs.
  Six scalar kernels agreed with independent 60-digit arithmetic to
  4.45 × 10⁻¹⁶ relative. Tiny scripted transitions included unequal
  categorical weights 1, 4, 6, 5 and an existing product. With 8,192
  draws per tiny law, maximum absolute standardized discrepancy was
  1.28 against a five-SE check. Doubling the clock failed the control.
- Changing which composition occupies 14.42 and 15.87 nm preserved
  bulk measures and overall mixed fraction. The 15 nm B profile detected it.
  For 6,144 represented members and eight passes, NumPy, Warp CPU and
  synchronized cuda:0 agreed in schedule, transfers and resulting states,
  with pair rates and probabilities checked to 2 × 10⁻¹⁴ relative.
- For 256 equal-size 2,048-record draws per variant, all four changes
  passed the clean analytic one-step check. Scaling h by 0.9 and 1.1
  mimicked uniform rate errors. Number loss errors were −11.43% and
  +8.45%. Neither four-SE interval lay inside ±10%. Suppressing all
  A–B collisions gave zero mixed products. This is a manufactured
  sensitivity test, separate from the finite-box bootstrap.
- A size-only deterministic design calculation predicts 33.37% number
  loss by 40 s. Replacing the kernel with its initial average changed
  the second moment by +5.19%. Reducing rates by 20% changed number by
  +7.16%. Stopping products from colliding changed the second moment by
  −17.23%. Both discretizations exceeded the corresponding gates. This
  calculation cannot substitute for the discrete physical comparison.
- An independent timing fixture used 7,680 members, volume ratio 7 and
  initial concentration 8 × 10¹² m⁻³. One reference path took 68 ms.
  One CUDA path each at weights 1, 2 and 4 with 16, 32 and 64 passes
  respectively took 81, 96 and 126 ms. The latter two paths had 592
  and 298 unequal-weight acceptances. No inventory drift was recorded.
  The pilot must price every actual arm independently.
