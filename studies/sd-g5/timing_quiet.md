# Independent timing evaluation after GPU contention

The [first B2 evaluation](timing_b2_results.md) stopped when another
CUDA process appeared. The incomplete ledger stays closed and unpriced.
Reserve its entire allocation, including unused checks and synthetic
inputs. Do not combine any of its observations with this experiment.

The sole reason for this new evaluation is shared GPU activity. Keep
the [B2 protocol](timing_b2.md), including all numerical gates, four
schedules, matched reference calls, 256-path fit, excluded 269-path
checks, scoring matrix, timing boundaries, margins and decision rule.
Change only stream identity and the external availability requirement.

- Select `g5d6-b2-quiet` with `--b2-quiet` in place of `--b2` for
  measurement and offline reporting. Use ID 81,000,000 for the control
  and 81,000,001–81,002,063 for wet paths, PCG64 prefix 0x47355157.
  Use synthetic IDs 82,000,000–86,025,791 under 0x47355146 and Philox
  prefix 0x47355152. Preserve draw order, group keys and counter layout.
- After the CUDA suite, sample the RTX 5060 every five seconds in a
  foreground light slot. Require at least 90 consecutive seconds with
  no compute processes and 0% reported utilization. Restart the idle
  interval on activity. Stop if the availability gate exceeds 1,200 s,
  including light admission. Log it separately from the timing model.
  Samples cannot guarantee exclusive use between checks.
- Immediately recheck before and after heavy admission. Keep the 300 s
  outer timeout starting before that admission, 5 s kill grace, 30 s
  admission limit, 220 s internal guard and all resource checks. Record
  elapsed time through cleanup and separately include the idle wait when
  checking the one-hour evaluation limit. Stop permanently on failure.
  No replacement, continuation or further experiment.
