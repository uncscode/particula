# G1 pre-measurement record

Opt-in engineering study on 6f74ddc4a6c31846da9e0580dcdc091d62753972.
Synthetic inputs only. This study does not qualify a physical domain or
change package support. See the [pre-run amendment](scope.md) for the
final size limit.

* New synthetic spheres of radius 10 nm, 1400 kg/m³ in either of two
  pure species, alternating equal class counts. Neutral, 293 K, 101325 Pa,
  efficiency one. Initial number density 1e13 m⁻³, V=N/1e13 m³. One 4 s
  pass. Grouping ten consecutive members of each class preserves their
  initial physical inventory exactly. Compare w=10 and w=1. Radius chosen
  by scalar Fuchs arithmetic for appreciable activity and cross-size
  trial bounds near the monomer/dimer mixture.
* N=20000 with 16 independent replicates, also two 2 s passes from a
  separate stream. Then 1000000 and 2000000 with four replicates each
  at 4 s only. NumPy PCG64 seeds [71603,N,steps,replicate,arm] from zero,
  arm 1 or 10 for matching (shared across implementations), 101 native
  and 102 separate sampled individuals. No draws across arms reused.
  Run a separate cold control first (including Warp CPU before CUDA),
  exclude initialization, cold controls, cross-run comparisons, logging
  and file hashing from warm prices. Time every warm replicate, rotate
  backend order, report median and range. Include setup, host generation,
  preflight, copies, kernel, readback, checks and retrieval. Synchronize
  upload, launch and download. Price pinned proposal separately at small N.
* Compare native CPU Brownian strategy on actual unit records with an
  independent unit matching calculation and weighted algorithm. Check
  occupied grids, interpolation, possible kernel bounds and trial cap
  before native work. Skip unsafe clocks explicitly. Record actual trial
  probabilities, acceptances and post-chain losses. No N² particle table.
  Track weighted count, radius, mixed members, ESS, omitted internal rate,
  drift and events. For a frozen equal-weight step expect p=(n−1)wKh/V,
  mean loss nwp/2 and SD w sqrt(np(1−p)/2). Five SE smoke limit on mean
  over replicates, exact for zero SD. At least 10 accepted events and
  1% represented depletion per complete arm and replicate. Report sample
  SD, SE and independent descriptive contrasts. Require at least 30
  independent draws and 95% half-width ≤0.001 of initial count for a
  precision claim, so this matrix is engineering and conservation only.
  No cross-law or variance equivalence, speedup or physical inference.
* Detached fp64 single-box passes, grouped pre-draw guard 0.25, no
  clipping, fresh permutation and independent tickets. Check exact shared
  inputs, decisions, integer losses, splits, slot payloads, signed integral
  charge, zeros. Per-pair K and p rtol 2e-14, atol 0, each species and
  material volume by accurate summation rtol 2e-15 per pass, 2e-12
  cumulative. Check independent scalar physics and tiny dense kernel,
  pinned proposal, different boxes, odd/even, holes, unequal and tied
  pairs, unit exhaustion, trace, inverse volume, strict boundary and
  adjacent tickets, alias and invalid input, overflow and rollback including
  below-ticket pair beside a large pair. Inject max/min, odd factor, volume,
  split, suppressed channel and accounting faults. Stop escalation on any
  decision mismatch, unexplained discrepancy, missed control, inactivity,
  or unsafe resource demand. Preserve failures and rerun corrected controls
  before scaling. No tuning criteria or replacement seeds.
* One numeric thread, one foreground admission at a time. Budget 1800 s
  aggregate jobs including failures, excluding queue. Time out before
  exhaustion. Host working arrays ≤4 GiB. Reserve 1536 bytes per member
  plus 512 MiB fixed for copies, temporary arrays and allocator retention.
  Device ≤min(4 GiB, half free), reserve 256 bytes per member plus 512
  MiB fixed for context, compilation and scratch. Disable Warp memory
  pooling. Recheck before each tier. Record high-water RSS, CPU and wall
  time and device snapshots. Keep compact logs and hashes under 256 MiB.
