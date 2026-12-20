# Timing in a window with all heavy slots free

The [first](timing_b2_results.md) and [second](timing_quiet_results.md)
experiments stopped on CUDA contention. Both allocations stay closed,
including unused IDs. This separately authorized evaluation uses the
[full B2 design](timing_b2.md) unchanged, including the four paired
schedules, matched reference subset, 256 fit, excluded 269 checks,
synthetic scoring, guards and decision rules. Never pool results.

Use `--b2-idle` for measurement and replay. Reserve ID 91,000,000 for
the control and 91,000,001–91,002,063 for wet paths with PCG64 prefix
0x47354957. Synthetic IDs are 92,000,000–96,025,791 under 0x47354946,
with Philox prefix 0x47354952. Keep draw order and counter layout.

Before admission, log GPU and heavy-slot availability every five seconds
in a foreground light slot for up to 2,400 s. Require 90 consecutive
seconds of idle GPU samples as in the [second protocol](timing_quiet.md)
and all four heavy slots free at admission. Recheck immediately before
requesting the single heavy slot and inside it before Python starts.
Require only that slot occupied and an idle RTX 5060 at entry. Defer a
prelaunch race within the availability limit without consuming inputs.
Samples cannot reserve the device.

Log waiting separately. Keep the 300 s timeout plus 5 s kill grace
starting before heavy admission, the 30 s admission limit and 220 s
internal guard. Include setup, waiting and cleanup in the one-hour
limit. Once Python starts, any failure ends the evaluation permanently.
