# Native gas chemistry qualification

A single native mechanism drives NumPy and resident CUDA integration for
closed, irreversible gas reactions at prescribed temperature. Three synthetic
experiments isolate different errors: assigning the wrong storage column,
confusing mass with molar concentration, and losing precision in the stiff
solver. The numerical implementation was qualified at revision
`4825b85fbd` with Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2 and Warp
1.11.1 on an NVIDIA GeForce RTX 5060. [Mechanism guide](../../../guide/processes/gas-chemistry.md)

## First-order conversion and external mass

For closed A → B with equal molar masses and $k=0.3$ s⁻¹, A follows
$A_0\exp(-kt)$ and B gains the missing A mass. The regression checks both
species, inert gas, and extensive mass in boxes of 1 and 2 m³. In the
worked example an independent pulse adds A at 4 s and ventilation dilutes
all gases at 0.05 s⁻¹. The pre-pulse reading is at 4 s. The first post-pulse
reading is at 4.5 s. The full 41-point trajectories used 0.25 s process
intervals and were checked against analytical concentrations with
`rtol=2e-9, atol=1e-20 kg/m³` and A+B inventories with
`rtol=1e-12, atol=1e-22 kg`.

| Backend | Maximum absolute A or B error (kg/m³) | Added mass in boxes 1 and 2 (kg) |
| --- | ---: | --- |
| NumPy | 1.7272 × 10⁻²⁰ | 3 × 10⁻⁹, 2 × 10⁻⁹ |
| CUDA | 1.7261 × 10⁻²⁰ | 3 × 10⁻⁹, 2 × 10⁻⁹ |

Restarted and uninterrupted histories and source ledgers matched bit for bit
within each backend. Each run has a prescribed intervention at 4 s. The
experiment snapshots the pre-pulse state, applies the external dose on the
host, and begins the next segment at 4 s. The restart variants resume the
pre-pulse checkpoint and another checkpoint at 4.5 s. Rate evaluations,
trial decisions and linear solves stay on the selected backend.
[Executed example and figure](../../examples/custom-processes/native_gas_chemistry.py)

## Bimolecular reaction and binding

A + B → C uses molar masses 0.01, 0.02 and 0.03 kg/mol. Initially A and B have
equal *molar* concentrations (1 and 2 mol/m³ in the respective boxes). At
298 and 318 K the rate coefficient is $2(T/298)\exp[-1000/(RT)]$ m³/mol/s.
The two reactants follow $c_0/(1+kc_0t)$, and the product gains one mole for
each mole of A lost. RK23 and ROS3 match the analytical concentrations with
relative tolerance 10⁻⁷. The inert gas retains its exact value. These tests
run on NumPy, Warp CPU and CUDA. Loading JSON and YAML into permuted gas
layouts and rebinding produces exactly matching physical concentrations.
Stale layouts, incompatible masses, duplicate bindings and failed
elemental balances have dedicated rejection tests.

## Stiffness and full-precision coefficients

For the Robertson test use normalized initial state (1, 0, 0), concentration
scale 1 mol/m³ and time scale 1 s. Declare equal 0.1 kg/mol molar masses
for the three synthetic species. The test integrates from zero independently
to 10⁻⁴, 10⁻², 1 and 100 s. The reference uses the Stage 2A right-hand side
with independent Radau and BDF integrations; both agree within
`rtol=1e-8, atol=1e-14`. The production solution must agree with each
reference at tight settings within `rtol=2e-6, atol=1e-12`, with a separate
comparison for every species. [Robertson benchmark](https://archimede.uniba.it/~testset/problems/rober.php)
· [KPP ROS3 method](https://kpp.readthedocs.io/en/stable/num_methods/rosenbrock-methods.html)

| Backend | Relative tolerance | Maximum absolute errors in A, B, C (mol/m³) | Accepted / rejected | Factorizations / solves |
| --- | ---: | --- | ---: | ---: |
| NumPy | 10⁻⁵ | 5.84 × 10⁻⁹, 1.17 × 10⁻¹¹, 5.84 × 10⁻⁹ | 1064 / 11 | 1075 / 9675 |
| CUDA | 10⁻⁵ | 5.84 × 10⁻⁹, 1.17 × 10⁻¹¹, 5.84 × 10⁻⁹ | 1064 / 11 | 1075 / 9675 |
| NumPy | 10⁻⁸ | 2.40 × 10⁻¹³, 8.04 × 10⁻¹⁵, 2.43 × 10⁻¹³ | 13582 / 11 | 13593 / 122337 |
| CUDA | 10⁻⁸ | 2.35 × 10⁻¹³, 8.04 × 10⁻¹⁵, 2.47 × 10⁻¹³ | 13582 / 11 | 13593 / 122337 |

The work counts sum the four independent integrations for the first box.
Absolute tolerance is 10⁻¹⁴ mol/m³. Every accepted endpoint is nonnegative
and normalized total concentration is conserved to relative tolerance 10⁻¹²
in this equal-mass case. Tightening the tolerance reduced error in all three
species. Using full-precision device tableau constants matters: intermediate
rounding of those constants to float32 produced an error floor near
8 × 10⁻⁹ mol/m³ for A and C during development. A dedicated device regression
checks the refined solution. This study establishes no GPU speedup or
large-network scaling claim.

## NCAR gas mechanism import

The converter tests an A → C exponential and an A + B → C bimolecular
trajectory at 298 and 318 K. The source documents use nonzero temperature
exponents, per-molecule activation energy or its kelvin equivalent, and a
different species order from the simulation. Rates from the imported and
independently authored native mechanisms meet the 10⁻¹² relative bound.
Both boxes meet the analytical trajectory and inventory checks on NumPy,
Warp CPU and an RTX 5060. Fifteen conversion cases passed. A known imbalance in reacting molecular
weights rejected before export even when an inert weight was absent. The
rejection preserved the existing destination file. The pinned NCAR full example
also rejected its unsupported emissions section.

## Reaction catalog checks

The source comparison runs all seven gas options through one CPU solver.
Starting with 1 µmol m⁻³ each of NO and O₃, the 298 K NO remaining after
60 s is 0.586070 µmol m⁻³ for WACCM, E3SM, WRF-Chem, CMAQ and PMCAMx,
0.594653 for CAMx and 0.615928 for MCM. Across all four gas species
and all three temperatures, the largest absolute concentration error was
2.47 × 10⁻⁹ µmol m⁻³ against the analytical solution. The separate SOAP comparison checks
the CG20→CG19 gain of 1.075 in the base archive and 1.000 in the alternative.
Prescribed OH, host rate inputs, yields and partitioning require additional
modeling before running SOAP as a particle chemistry process.
[Reproduce the qualification](https://github.com/uncscode/particula/blob/7bb3ad29b2056aec1245c3ab3a5d8c6db60796ef/scripts/assess_chemical_catalog.py) ·
[PMCAMx-SR source archives](https://doi.org/10.5281/zenodo.4071362)

### Catalog 1.0.0 coverage

For a specific reaction, start with the
[offline guide](../../../guide/processes/gas-chemistry.md#replay-catalog-100-offline).
For a coverage audit, use the
[tracked inputs](https://github.com/uncscode/particula/tree/74b72439b0eb9a621014a249112d51ad6e5f9ba8/chemistry_catalog)
at revision `74b72439b0eb9a621014a249112d51ad6e5f9ba8`.
The manifest SHA-256 is
`58bce746275c344ae43075fa5dbe3355ba9d3a16fe5730ac618555d9f9af2b5a`.
Count entries by pinned ID, including both overlapping MCM inventories.
Every entry was listed and locked. Species search misses the 34 PMCAMx
rows without terms. Use snapshot listing for those IDs.

The table reports the original conversion and singleton policies.
The [separate oxygen checks](#oxygen-in-omitted-gas-products) add 3,833
isolated CPU cases for entries denied under those policies.

| Configuration key | Listed and locked | Default export | Only with O₂ | Isolated binding only | Bound | Integrated on CPU | Binding denied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| camx | 234 | 5 | 1 | 1 | 7 | 7 | 227 |
| cmaq | 531 | 3 | 1 | 0 | 4 | 4 | 527 |
| e3sm | 104 | 3 | 1 | 1 | 5 | 5 | 99 |
| mcm | 881 | 94 | 1 | 0 | 95 | 95 | 786 |
| mcm-full | 16,698 | 2,152 | 1 | 0 | 2,153 | 2,153 | 14,545 |
| pmcamx | 190 | 5 | 1 | 0 | 6 | 6 | 184 |
| pmcamx-soap | 71 | 0 | 0 | 0 | 0 | 0 | 71 |
| pmcamx-soap-alt | 71 | 0 | 0 | 0 | 0 | 0 | 71 |
| waccm | 583 | 39 | 0 | 0 | 39 | 39 | 544 |
| wrf-chem | 292 | 3 | 1 | 0 | 4 | 4 | 288 |
| Total | 19,655 | 2,304 | 7 | 2 | 2,313 | 2,313 | 17,342 |

All 2,313 integrations passed an independent **numerical** comparison
for the [specified singleton inputs](#how-to-check-progress). The other
17,342 stopped before integration. Physical validation remains untested
for all 19,655 in this assessment. Separate comparisons with selected
host routines below apply only to those quantities and conditions.

Regenerate the [input report](#offline-box-checks) in `.artifacts/first`
and [singleton files](#which-single-reactions-advance-on-cpu) in
`.artifacts/singletons` from the same checkout. From the root, use the
following offline lookup with a configuration key and exact source label.
For example, change `mcm 7` to `camx 1`, `e3sm HO2NO2f`, `mcm-full 1000`
or `pmcamx-soap SOAP1`. An unknown or repeated ID fails the lookup.

```bash
python - mcm 7 <<'PY'
import json, sys
from pathlib import Path

key, label = sys.argv[1:]
manifest = json.loads(Path("chemistry_catalog/snapshots.json").read_text())
wanted = manifest[key]["id"] + "/" + label

def lookup(path):
    with Path(path).open() as rows:
        match, = (row for row in map(json.loads, rows) if row["id"] == wanted)
    return match

inputs = lookup(".artifacts/first/pathways.jsonl")
result = lookup(".artifacts/singletons/singletons.jsonl")
record = lookup(".artifacts/first/records.jsonl")
if any(record[k] != result[k] for k in ("revision", "source_id")):
    raise ValueError("different source records")
print(json.dumps({"inputs": inputs, "singleton": result}, indent=2))
PY
```

Read `conversion` before `attempts`. For MCM 7 the default binding
fails, then a new lock adds evolving O₂ and passes. CAMx 1 and E3SM
HO2NO2f retain failed exports even when isolated binding passes. Each
successful `comparison` gives inputs, solver settings, reference and
observed values. Inspect `binding_error`, `blockers`, `dependencies`
and `gaps` together on denial. Follow `owner` and `action` for the first
repair and [check the input family](#find-the-missing-inputs) for other
dependencies. The input report's earlier probes cover fewer cases.
An empty probe list says nothing about later singleton execution.

#### Where the evidence stops

The [pair screen](#which-reactions-have-a-tested-neighbor) classified
193,149,685 unordered pairs. The 2,682 frozen CPU runs tested 1,236
distinct pairs plus bounded subsets and order controls. The 17 separate
runs added three pairs and checked seven column shifts against seven
unshifted runs. Together these give 1,239 of 2,321,882 same-snapshot
candidates, leaving 2,320,643 unintegrated. Of 2,311 thermal IDs,
2,308 ran with a shared species and three had only disjoint neighbors.
The seed, held-out cases, work limits and comparison errors are in the
[replay protocol](#how-to-reproduce-the-order-checks).

The [nine CUDA controls](#how-many-closed-boxes-ran-together) are a
separate measurement at one, four and eight boxes. No full configuration
or large custom network qualified. Before scaling, the network and device
maintainers need independent trajectories for the combined operations
and measured memory and time limits on a representative device case.
The gas adapter still needs signed budgets and restart across forcing
knots on CUDA. Retain CPU execution for prescribed OH, supplied J and
the isolated pressure law.

| Question | Available comparison and limit | Component and next experiment |
| --- | --- | --- |
| Los Alamos light | [Four histories](#can-the-los-alamos-photolysis-box-run-on-cuda) check dose and loss. No calibrated site comparison. | Radiation and observations teams need quality-controlled branch J or angular actinic spectra, cross sections and yields spanning the same day. Compare withheld NO₂. |
| MCM 1000 | [Two instantaneous rates](#mcm-peroxy-pools) agree for an inclusive pool. The partner products and oxygen fate are missing. | Gas mechanism maintainers need signed partner and oxygen transfers and an elemental balance before integration. |
| Both SOAP schemes | [Isolated calls](#pmcamx-sr-organic-gas-diagnostics) cover precursor competition, NOₓ branching and bin aging. All 142 records can be exported as locks. Native export remains blocked for all 142. | Host chemistry maintainers need synchronized CB05 state and rates, oxidant and precursor debits, added oxygen, unmatched sinks and consistent CNSB masses across SOAP and AER. |
| Gas and particle inventories | [One dry section](#follow-cas3-into-aas3) checks partition, growth and composition at 300 K. Only the bulk endpoint has a host comparison. | Aerosol maintainers need two active sections with competing species, water, counts, diameters, redistribution and temperature-dependent properties. |
| Particle effects on J | [Filtered lamp](#separate-external-terms-from-feedback) checks a synthetic CPU loop. Fixed aerosol histories omit the return path. | Optics and chemistry maintainers need measured optical constants and independent J at each update. Refine both clocks and reserve coincident gas, size and composition observations for comparison. |

#### Can readers reproduce the checks?

Six independent agent readers used fresh Python 3.12 environments,
tracked source archives and cached dependencies. Three first attempts
covered the paths below. Three new readers repeated affected instructions
after edits. They received the public guide and goals without private
fixtures or reference answers. The results check usability on Linux.
They provide no additional physical validation or released-wheel coverage.

| Public replay | Observed result and stopping point |
| --- | --- |
| Selection and locks | The saved WACCM box replayed with the same checksum. NO remaining was 0.586070 µmol/m³ for WACCM and 0.615928 for MCM. The two-channel WACCM run produced 0.00019858 µmol/m³ NO₃. Missing O₂ policy, overlap and missing NO₃ each exited with status 2. The reader regenerated the MCM 7 record. |
| OH forcing | Fixed, synthetic sampled and ramped OH left (3.66427, 3.44141 and 2.00623) × 10⁸ CH₂O molecules/cm³ respectively. The restarted pulse returned to zero net target change with positive replenishment. Competing OH owners failed. |
| Photolysis | Both pulses left a fraction of 0.60653066. Irradiance units failed. The four day runs used only a lock and bound boxes. The largest absolute species error across the 291 times per run was 2.16 × 10⁻⁶ ppb or less. |
| Pool and pressure | Both MCM 1000 diagnostics gave 100800 molecules/cm³/s. Dropping a zero member failed. E3SM left 8.86182 × 10⁸ molecules/cm³ of each reactant at 100 s. Adding a separate M column failed. |
| Organic gas and particles | Both schemes lost 29.85% of CNSB2 at the stated exposure. Missing host rates and transfer at 299 K failed. The dry 20 µg/m³ control reached 6.62373 gas and 13.37627 coating in µg/m³. Refreshing lamp light reduced coating by 0.0448 µg/m³ at 600 s compared with frozen light. |

Readers initially had to inspect the CSV to see the daylight residual,
and headless plotting raised a display warning. The guide now prints
unrounded values, checks errors and runs the aerosol calculations without
opening figures. Repeat attempts also clarified which checkout to use
and why the two 298 K aging losses differ by a factor of 1000. The last
reader recovered the same fractional loss from both starting amounts
and found that J changed after 30 s of growth. The example compares
frequencies explicitly. It cannot detect a stale rate automatically.

### Offline box checks

Can a catalog entry drive a box? For catalog 1.0.0, the answer depends on
the gas inventory and the source model's treatment of missing species.
From a source checkout with the development dependencies, run the CPU
assessment twice in new directories to check reproducibility.

```bash
python -m scripts.assess_catalog_inputs --output .artifacts/first
python -m scripts.assess_catalog_inputs --output .artifacts/second
diff -r .artifacts/first .artifacts/second
```

The script rebuilds the release archive from pinned JSONL, installs it in
scratch and replays locks in an empty catalog. It leaves the user cache alone.
The reference run used NumPy on Linux with Python 3.12 and the chemistry
implementation at `8e7075ad5`. Expect identical files on a repeat there.
Floating-point endpoints can vary across platforms.

| Evidence | What the check establishes |
| --- | --- |
| `summary.json`, `records.jsonl` | All 19,655 identities in ten overlapping snapshots list and survive a snapshot lock round trip. Recompiling preserved fields and reading preconversions agree on 2,304 default successes, seven requiring O₂ closure and 17,344 rejections. Original upstream import remains untested. |
| `assessment.json` | All 71,339 species and role terms match the union of source names, product bins and native names for 19,621 identities. Separately, 110 public filters match expected IDs, including empty results. PMCAMx 157–190 have no terms. Snapshot listing and individual ID lookup recover all 34. |
| `pathways.jsonl` | Join by full `id`. Each row records source-side checks, the first diagnostic and a suggested next action. The 104 individual ID probes cover each configuration and diagnostic family, grouping unmapped names. Each probe uses separate default and oxygen locks. Of 208 exports, 25 succeeded and 183 rejected. |

The underlying inventory stops at conversion. Read `singleton_attempts` in
`pathways.jsonl` for actual export, binding, integration and comparison
results. An empty list means untested. A `filter_hit` records a positive match
in a sampled public query. Removing all E3SM terms in a disposable test
preserves snapshot listing and breaks species search.

#### Compare one reaction at a time

Use the [guide fixture](../../../guide/processes/gas-chemistry.md#export-a-selected-gas-reaction)
at 298 K for 60 s with 1 µmol/m³ each of NO and O₃ and zero NO₂ and O₂.
The gas columns use 0.030006, 0.047997, 0.046005 and 0.031998 kg/mol,
respectively. Pressure and inert particles only complete the container.
For a source rate $A\exp(-B/T)$ in cm³ molecule⁻¹ s⁻¹, multiply by
$6.02214076\times10^{23}\times10^{-6}$ to get $k$ in m³ mol⁻¹ s⁻¹.
Each reactant ends at $c_0/(1+k c_0 t)$ with $c_0=10^{-6}$ mol/m³.
Each product gains the difference. Compare this analytical prediction
(`expected_umol_m3`) with the numerical endpoints below (`actual_umol_m3`).

| Source | A | B (K) | Default lock | Explicit O₂ lock | RK23 endpoints, each reactant / each product (µmol/m³) |
| --- | ---: | ---: | --- | --- | ---: |
| WACCM `NO_O3` | 3.0 × 10⁻¹² | 1500 | passed | passed | 0.586070029 / 0.413929971 |
| MCM α-pinene `7` | 1.4 × 10⁻¹² | 1310 | export rejected | passed | 0.615927669 / 0.384072331 |

These are alternative sources. Native export rejects the combined WACCM
and MCM selection because the closed reactions overlap across snapshots.
The nine CPU runs cover eight titration records, counting WACCM under
both policies. Every run rejected a missing O₂ column before the successful
binding. RK23 used relative tolerance 10⁻⁸ and absolute tolerance 10⁻¹⁶
mol/m³. The preselected relative bounds were 2 × 10⁻⁸ per endpoint and
10⁻¹² for N, O and total gas mass separately, with zero absolute allowance.
All passed. This tests the numerical solution for these coefficients.
It does not establish which coefficient best describes observations.

#### Can these two closed reactions run on CUDA?

Yes, for the isolated inputs below. At revision `1623dd1cc86` the registered
gas process reproduced both titrations on an RTX 5060 with driver 620.85.02,
Warp 1.11.1 and float64 arithmetic. The comparison used Python 3.12.12,
NumPy 2.3.4 and SciPy 1.16.2. Run the full check offline from a checkout
with the GPU dependencies and a working `cuda:0`.

```bash
python -m scripts.assess_gas_chemistry --output closed-gas.json
python -m pytest -Werror scripts/tests/assess_gas_chemistry_test.py particula/dynamics/chemistry/tests/device_test.py
```

Use WACCM `NO_O3` with the default lock or MCM α-pinene `7` with
`close_oxygen=True`. O₂ evolves from zero in both. The 60 s case above
uses 95 kPa. The trace case uses 101325 Pa and 10¹⁰ molecules/cm³ of
each reactant at 298 K. Set the duration to 0.1 divided by the product
of the molecular rate coefficient and initial molecular concentration.
This gives 511.593 s for WACCM and 579.454 s for MCM. Trace RK23 uses
`rtol=1e-9`, `atol=1e-22` mol/m³ and at most 2,000 trials per interval.
Run each dose in one step and in two equal steps, with 0.25 m³ of air
and again with reversed columns in 3 m³. N₂ is an unchanged tracer.

The host binds the same lock and starting state for both paths. NumPy
RK23 tracks reaction extents and a compensated gas budget. The CUDA
adapter rejects that option. It uploads the closed mechanism and advances
gas concentrations on the device. After synchronization, the assessment
downloads snapshots and checkpoint counters. It checks each signed change
against the analytical extent times (−1, −1, +1, +1) in NO, O₃, NO₂, O₂
order. It independently sums N, O and active gas mass per m³ and per box,
with zero external exchange. The concentration, change and conservation
bounds above apply at every observation. This check provides no resident
budget, prescribed-gas, photolysis, falloff or graph replay support.

The table gives maximum absolute differences in mol/m³ over all active
species, boxes and saved times after matching gas names. The Robertson
row includes both Radau and BDF comparisons at tight settings, including
four successive 25 s steps. The loose runs above test refinement only.

| Closed case | CUDA vs reference | CUDA vs NumPy |
| --- | ---: | ---: |
| First-order RK23, four 0.25 s steps | 2.69 × 10⁻²⁰ | 1.12 × 10⁻²² |
| Bimolecular RK23, four 0.25 s steps | 6.39 × 10⁻⁹ | 2.00 × 10⁻¹⁵ |
| Bimolecular ROS3, same steps | 1.72 × 10⁻⁸ | 2.00 × 10⁻¹⁵ |
| Robertson ROS3 | 2.65 × 10⁻¹¹ | 4.88 × 10⁻¹⁵ |
| WACCM, both doses | 1.71 × 10⁻¹⁵ | 3.18 × 10⁻²² |
| MCM, both doses | 1.47 × 10⁻¹⁵ | 6.35 × 10⁻²² |

For each multistep run, resuming just before the last interval reproduced
the final concentrations, clock, work counts and available CPU budget
exactly on the same backend. The JSON gives work per interval by
differencing cumulative device counts. CPU counts come from each solve
or its budget report. The synthetic controls check mass only because
their species have no declared elemental compositions. A swapped column
or a millionfold unit error fails the comparison even when a total alone
could miss the problem. These small closed boxes establish neither
atmospheric accuracy nor performance on larger mechanisms.

#### How many closed boxes ran together?

One, four and eight boxes passed on the same RTX 5060 and software stack
as the closed comparison above. At revision `37d8dec0c12`, adding a fourth
WACCM channel increased the cost even at the same trial count. At eight
boxes the median time for two CUDA steps rose from 99 to 131 ms. Box count
alone cannot predict the cost of a different mechanism.

The first network combines WACCM TSMLT1 `NO_O3`, `NO_HO2` and `OH_O3`.
NO and ozone each have competing sinks. OH and HO₂ interconvert. The second
network adds `NO2_O3`, so NO₂ also feeds a trace NO₃ product. Both use
catalog 1.0.0 default oxygen policy with evolving O₂. At 298 K and 95 kPa,
start NO, ozone and HO₂ at 10⁻⁸, 10⁻⁶ and 10⁻¹⁰ mol/m³ respectively.
Multiply all three by a common factor spaced linearly from 0.5 to 1.5
across boxes (one for a single box). Other active species start at zero.
Keep N₂ at 2 × 10⁻⁶ mol/m³. Air volumes span 0.25 to 3 m³ linearly,
starting at 0.25 m³ even for one box.

Use two 10 s RK23 steps with relative tolerance 10⁻¹⁰ and absolute
tolerance 10⁻²⁴ mol/m³. For the separate stiff Robertson control use
two 0.005 s ROS3 steps at 10⁻⁸ and 10⁻¹⁴ mol/m³. Initial A spans 0.1 to
2 mol/m³ geometrically (one for a single box), with B and C zero at
298 K and 101325 Pa. Repeat each calculation with four half steps.

Before timing, compare NumPy and CUDA to each other and to Radau and BDF
at every saved time in every box. The WACCM reference evaluates the three
or four molecular rate expressions directly. Both backends met the
2 × 10⁻⁸ relative bound for each active species with no absolute allowance.
Maximum differences from either reference were 1.08 × 10⁻²⁰ mol/m³
or less. Robertson met 2 × 10⁻⁶ relative plus 10⁻¹² mol/m³ absolute.
All cases conserved active mass per m³ and per box within 10⁻¹² relative
with zero exchange. WACCM also conserved H, N and O separately and kept
N₂ unchanged. Same-device restart reproduced the last interval exactly.

Each row sums work over two steps and all boxes. Times are medians of
three warm runs with fresh owners and one CPU math thread. The CUDA range
covers those three synchronized step totals. Throughput divides twice
the box count by median CUDA step time. Preparation, snapshots and
checkpoints are timed separately.

| Case | Boxes | Accepted / rejected | Scratch / peak pool (bytes) | NumPy (ms) | CUDA (ms, range) | Box steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WACCM 3 | 1 | 1393 / 0 | 476 / 1664 | 64.07 | 79.52 (79.51–79.54) | 25.2 |
| WACCM 3 | 4 | 5414 / 2 | 1904 / 4940 | 241.37 | 98.89 (98.87–98.95) | 80.9 |
| WACCM 3 | 8 | 10904 / 3 | 3808 / 9308 | 502.28 | 98.97 (98.95–98.99) | 161.7 |
| WACCM 4 | 1 | 1393 / 0 | 556 / 1948 | 65.16 | 103.36 (103.35–103.39) | 19.3 |
| WACCM 4 | 4 | 5414 / 2 | 2224 / 5632 | 249.87 | 128.79 (128.76–128.79) | 62.1 |
| WACCM 4 | 8 | 10904 / 3 | 4448 / 10544 | 492.17 | 130.56 (130.55–130.66) | 122.5 |
| Robertson | 1 | 1011 / 5 | 396 / 1140 | 75.94 | 82.70 (82.67–82.72) | 24.2 |
| Robertson | 4 | 3752 / 22 | 1584 / 3504 | 288.37 | 101.68 (101.64–101.68) | 78.7 |
| Robertson | 8 | 7531 / 44 | 3168 / 6656 | 578.80 | 102.39 (102.38–102.43) | 156.3 |

For $n$ active species and $r$ reactions, the adapter requires
$8(9n+r+2d^2)+4d$ scratch bytes per box. RK23 uses $d=1$ and ROS3
uses $d=n$ for two dense matrices and pivots. The CUDA pool high-water
mark includes scratch, native state and mechanism allocations. Whole-device
use, including allocations outside the pool, reached 159.375 MiB at
synchronized samples. Those samples cannot bound transient driver use.

Compiling and loading the chemistry and guard modules took 0.39–0.56 s
with fresh Warp caches and a previously used driver cache. Median warm
preparation including upload took 1.27–1.80 ms across rows. Two snapshots
took 1.05–1.37 ms and two in-memory checkpoints took 1.35–1.74 ms.
The JSON separates these operations from host inputs and reference solves.
These are fixed pilot measurements. Larger mechanisms, different stiffness,
prescribed radicals, photolysis, pressure-dependent rates and coupled
particle or radiation processes need separate checks.

Run each row in a fresh process with a working CUDA memory pool. Each
interval permits 100,000 trials per box. The adapter rejects a scratch
allowance one byte below the requirement before upload.

The current pilot applies the 8 KiB scratch cap during verification,
restart and timing. The original timing study above used the default
adapter limit during verification. The JSON now records synchronized
memory samples with both the original and restored owners live. Check
`primary_live_bytes` and `refined_live_bytes` for preparation, resume,
steps, snapshots and checkpoints. The pilot stops if the pool high-water
mark exceeds 16 MiB or a whole-device sample exceeds 2 GiB. Transient
allocations outside the pool between samples may go undetected.

Each timed workflow has a 10 s limit checked at stage boundaries.
An overrun stops the next operation and closes the owner. A boundary
check cannot interrupt a hung operation. The external 180 s timeout
covers the entire process, including compilation and verification.

```bash
set -e
cache=$(mktemp -d)
trap 'rm -rf -- "$cache"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for row in waccm3-1 robertson-1 waccm3-4 robertson-4 waccm4-1 waccm4-4 waccm3-8 robertson-8 waccm4-8
do
  WARP_CACHE_PATH="$cache/$row" timeout 180 python -Werror -m scripts.assess_chemistry_cost \
    --pilot "${row%-*}" --boxes "${row#*-}" --output "$row.json"
done
python -m pytest -q -Werror scripts/tests/chemistry_capacity_test.py
```

#### Can OH be maintained on CUDA?

Only the **closed, evolving** OH case ran on CUDA. Maintaining OH requires
an exchange budget on the native CPU path. Even an evolving case with
`track_budget=True` rejected resident preparation before advancing. Removing
the prescription would change the chemical question.

The [paired gas boxes](../../../guide/processes/gas-chemistry.md#compare-evolving-and-maintained-oh)
isolate WACCM `CH2O_OH` from catalog 1.0.0. At 298 K and 95 kPa, CH₂O
and OH each start at 10⁹ molecules/cm³. Every reaction consumes one of
each and produces one CO, one H₂O and one H atom. The table shows how
the OH supply changes the amount of formaldehyde left after 120 s.

| Synthetic OH input | Final CH₂O (molecules/cm³) | Integration checked |
| --- | ---: | --- |
| Evolving | 4.99013 × 10⁸ | NumPy and CUDA |
| Held at its initial value | 3.66427 × 10⁸ | NumPy |
| Irregular pulse, previous sample | 3.44141 × 10⁸ | NumPy |
| Modeled linear ramp | 2.00623 × 10⁸ | NumPy |

In molecular units, use $k = 5.5 \times 10^{-12}\exp(125/298)$ cm³
molecule⁻¹ s⁻¹. Equal evolving concentrations give $c_0/(1+k c_0 t)$.
For a prescribed history, the answer is $c_0\exp(-k\int_0^t [\mathrm{OH}]\,dt)$.
Integrate the [pulse samples](https://raw.githubusercontent.com/uncscode/particula/197a6df430c2b9f29859a8707ac4540b770c090e/docs/data/gas-chemistry/oh-targets.json)
as left rectangles over 0, 17, 53, 91 and 120 s. For the ramp use
trapezoids on the same grid with OH rising from 10⁹ to 2.2 × 10⁹
molecules/cm³. Both histories cover only 0–120 s and allow gaps of at most
40 s. Observations used for scoring supply no OH.

At 53 s the pulse drops from 2 × 10⁹ to 2.5 × 10⁸ molecules/cm³.
The incoming interval still uses the higher concentration. The jump adds
no exposure. In 0.25 m³, cumulative chemical replacement was
+2.17977 × 10⁻¹⁰ mol and the target change **from time zero** was
−3.11351 × 10⁻¹⁰ mol. Their sum gives net OH export despite ongoing
replacement. Both terms enter the H, O and mass balances.

With library revision `197a6df430c`, float64 RK23 used `rtol=1e-9` and
`atol=1e-22` mol/m³ in 0.25 and 3 m³. On the RTX 5060 described above,
one 120 s step and two 60 s steps gave maximum closed CUDA differences
of 4.03 × 10⁻¹⁹ mol/m³ from theory and 9.31 × 10⁻²⁵ mol/m³ from NumPy.
The host checked synchronized snapshots by species name, with reversed
columns in the larger box and unchanged N₂. Only NumPy recorded extents.
Across the four cases, active concentrations met a relative bound of
2 × 10⁻⁸ with zero absolute allowance. Prescribed exposure and target
change met 10⁻¹² relative error with exact zeros. C, H, O and mass closed
within 10⁻¹² of initial inventories per m³ and per box. Same-backend
restart reproduced the closed trajectory from 60 s and the prescribed
CPU trajectories across the 53 s knot at identical stops.

Run the offline tests with a working `cuda:0`. A skipped CUDA test gives
no device evidence. The negative tests cover duplicate OH owners, unit
mismatches, excessive sample gaps, changed future targets on restart and
resident requests for each budget mode.

```bash
python -m pytest -Werror -ra scripts/tests/closed_gas_box_test.py
```

#### Can the Los Alamos photolysis box run on CUDA?

**The four prescribed light histories run on CPU only.** At library
revision `eb9c418e956`, preparation on `cuda:0` (RTX 5060, driver
620.85.02, Warp 1.11.1) stopped before upload or advancement. For a
fresh box the registered gas adapter rejected the budget. For a box
with a budget already initialized, the simulation rejected the state
before adapter planning. The arrays and any existing budget clock
stayed unchanged. Neither case produced a CUDA chemistry result.

The [Los Alamos replay](../../../guide/processes/gas-chemistry.md#replay-a-los-alamos-day)
isolates CAMx 7.20 CB6r5 row 1 for July 1, 2025, starting at 06:00 UTC.
The 0.25 m³ box starts with 20 wet ppb NO₂ at 275.154 K and 79,397.239 Pa.
The host constructs a constant and a half sine. Separately, TUV-x 0.18.0
supplies cloud-free branch frequencies with zero or fixed aerosol.
Particula reads those rates in s⁻¹, with branching already included.

Check the morning before the box runs out of NO₂. At 06:30 MDT,
fixed aerosol left 7.357 ppb NO₂ versus 6.383 ppb without aerosol.
Both ended below $10^{-8}$ ppb. Setting J to zero at geometric sunrise
and sunset omits twilight. The tests start a fresh box near sunset
to check the last 45 s of declining light while enough NO₂ remains
to detect an error.

At all 291 times in each run, integrate the linear J segments by
trapezoids to get dose $D$. Compare NO₂ with $20\exp(-D)$ ppb and
each product, NO and O, with $20(1-\exp(-D))$ ppb. The largest absolute
error across the four runs was $2.16\times10^{-6}$ ppb, below the
$2\times10^{-5}$ ppb limit. The guide uses float64 RK23 with
`rtol=1e-7` and `atol=1e-19` mol/m³. Tightening both by 100 and halving
the initial and maximum internal step to 150 s reduced the maximum
error to $3.55\times10^{-8}$ ppb. Mass, nitrogen and oxygen closed
within $10^{-10}$ of their initial values per m³ and per box, with zero
exchange. CPU disk restart at 21,436 s reproduced every subsequent
state and budget at the same stops.

To repeat the restart check in the guide's replay loop, immediately
after `run.step(21436)` save `run.checkpoint()` with
`particula.execution.cpu_restart.save_cpu_checkpoint(checkpoint, path)`.
Load the file with `load_cpu_checkpoint(path)` from the same module.
Create a fresh `GasChemistry(box.bound, solver)` and pass it with the
loaded checkpoint to `CPUSimulation.resume(checkpoint, fresh_gas)`.
Compare the clocks, snapshots and gas reports immediately, then advance
both runs to each remaining sample time and repeat the comparison.

The separate [synthetic spectrum](../../../guide/processes/gas-chemistry.md#calculate-a-synthetic-branch-frequency)
checks host arithmetic. Integrating the two bins of all-direction photon
flux with absorption and one branch yield gives a peak of 0.01 s⁻¹.
This pulse also requires CPU integration. No calibrated local branch J
or spectral actinic record was available for this comparison.
Broadband irradiance cannot supply the spectral and angular information.
The fixed aerosol case cannot respond to changing particles.

Run these offline checks with a working `cuda:0`. A skip leaves the
device boundary untested. Resident support would require the gas adapter
to preserve the forcing knots, stage rates, accepted extents and budget
clock across steps and restarts.

```bash
python -m pytest -Werror -ra examples_tests/los_alamos_photolysis_test.py \
    scripts/tests/photolysis_test.py \
    particula/dynamics/chemistry/tests/spectral_photolysis_test.py
```

#### Where other attempts stop

The first export diagnostic can hide a second dependency. The screen uses
declared compositions or the converter's reviewed table, excludes photons
and reports products minus reactants before oxygen closure.
`source_atom_delta` is empty for a balanced listed equation and null when
composition, sides or a molecular interpretation are missing. Expression
tokens and annotations are leads for review. They cannot resolve host code.

In 42 unannotated equations the same declared fixed collider `M` occurs
with equal coefficients on both sides. Its net contribution cancels for
any composition. The report marks `paired_fixed_M` and retains M as a
kinetic input. Thirteen of these equations balance and 26 still contain
other unknowns. Three have listed differences per event — WACCM `CO_OH_M`
gains two O atoms, E3SM `lco_ho2` loses one C and E3SM `uci4` loses two O.
E3SM `uci8` balances but still requires collider review. Unpaired or
annotated M remains unresolved, including WRF-Chem J001, T002 and T017
and CMAQ R038. Fixed species can participate in material exchange.

Across the catalog, 13,454 listed equations have a nonzero atom residual.
Of 2,650 entries mentioning RO₂ in expressions or definitions, 2,647
belong to this group. The other three balance as listed.

The catalog reports missing photolysis first for 3,086 entries. Of these,
1,431 have a nonzero listed atom residual. These counts describe diagnostics.
They do not establish how many reactions require J. For example, the reader
matches `hv` inside `HVMK` in MCM full 16371. The expression is `7.04E-11`
with no J call or standalone photon in the equation. The report preserves
the rejection and flags `photolysis_conflict` for importer and host review.
The listed products also gain two O atoms per event.

`raw_expression` and `raw_rate_model` preserve catalog fields. Parsed
tuples and units reflect the importer's interpretation. Verify the
effective rates and units against host code even when `rate_review` is
empty. A zero prefactor alone establishes neither inactivity nor a usable
rate. Of 70 zeros in the two gas decks, 57 accompany a photolysis
diagnostic.
`rate_review` distinguishes these placeholders from the 13 zeros whose
host meaning remains unresolved, including PMCAMx 157.

For WRF-Chem, `provisional_fixed` collects clues from annotations and
concentration references. T015 mentions M in braces and `C_M` in the rate.
J002 mentions O₂ in braces. These clues add no active species to the
listed budget, so J002 still shows a deficit of two O atoms per event.

#### Check host adjustments before using a rate

For E3SM v3.0.0, `rate_review.host_adjustment` points to comments in
[the pinned mechanism](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/chem_mech.in#L173-L225)
(SHA-256 `88b6ede893374e17da718e56d1cc8f2a0b20e1dec1e6c0a611d184bab6e37514`).
The offline assessment uses these curated references without fetching
the file. They identify questions for the host developer.

| Entries | Comment lines | What to verify in the matching host code |
| --- | --- | --- |
| `uci1`–`uci3` | 177–182 | Check J(jo1d) scaling and quenching by N₂, O₂ and H₂O. Resolve the conflicting temperature signs for `uci1` on lines 174 and 180. |
| `uci4`, `uci5` | 199, 201 | Check water enhancement, including the H₂O concentration basis. |
| `uci6` | 213–215 | Trace the custom coefficients and collider dependence in the named routine. The comments describe a build requirement for the populated field. |
| `uci7`–`uci9` | 221, 223, 225 | The comments describe dividing a forward rate by the listed quantity. Check the forward reaction mapping, dimensions and collider treatment. |

For example, multiplying the parsed `uci8` coefficient by [M] cannot
establish the N₂O₅ decomposition rate. The comments alone establish
neither solver behavior nor the units of the divisor.

#### Other selected cases

| Selection | Last result and what the researcher still needs |
| --- | --- |
| WACCM `CH2O_OH` | Binds CH₂O, OH, CO, H₂O and H. No exposure was specified. Supply initial inventories and decide whether OH evolves or is replenished externally. |
| CAMx 1 and 12 | Both reject. Row 1 needs a channel photolysis frequency in s⁻¹. Row 12 has kinetics but loses two listed O atoms per event. The titration option cannot close that budget. |
| MCM α-pinene 101 | The rate references J. BIACETOH supplies three O atoms and the products contain seven. Even a known frequency leaves four O atoms to account for per event. |
| E3SM `HO2NO2f` | Generic export rejects. See the separate [isolated binding](#e3sm-forward-association) for the resolved collider and product. |
| MCM full 1000 | The [RO₂ pool](https://mcm.york.ac.uk/MCM/reaction_category?category=The+permutation+reactions+of+RO2&reactionid=507) needs member concentrations. The listed C66O2 → C66O also loses one O atom per event. |
| PMCAMx 157 | Obtain matching numbered stoichiometry and resolve the zero prefactor with the host. No species can be assigned from this row alone. |
| Both PMCAMx `SOAP1` records | Supply PAR and OH, NOₓ interpolation and density scaling. Raw low/high CAS3 yields are 0.0046/0.0023 ppm/ppm. Predicting particle mass also requires partitioning. |

#### Find the missing inputs

Look up each row's `family` in `assessment.json` under `family_inputs`.
Check `rate_review` and `action` before applying general guidance. Each
row's top-level `unit_evidence` lists locations (`raw_rate_model`,
`input_metadata` or both) or marks the units unknown. The nested
`input_metadata.unit_evidence`, where present, records provenance such
as the archived SOAP routine. Of 7,063 entries without a `raw_rate_model`,
216 retain
units in `input_metadata` (142 SOAP records and 74 gas deck entries).
The other 6,847 need source verification. Even explicit deck units do
not settle the meaning of a placeholder or a host rate parameter.

| Family | Input, basis and provider |
| --- | --- |
| `default`, `oxygen_only` | Supply measured or prescribed gas columns in kg/m³, masses in kg/mol and temperature in K. Justify evolving O₂ for the second group. |
| `budget`, `open` | Recover missing sides and signed boundary exchanges from the host equations. Verify source units before converting tendencies. |
| `expression`, `routine` | Trace referenced rates, member concentrations and forcing through companion definitions or the host routine. Verify each argument's units. |
| `photolysis` | Resolve conflicts such as HVMK first. For confirmed branches obtain channel J in s⁻¹ from measurements or a radiation model. |
| `identity`, `annotation` | Use the source species table and active code to establish kg/mol or lumped pool definitions. For paired M check the collider law and remaining unknowns. |
| `orders`, `reservoir` | Check kinetic orders against the host. Supply measured or modeled fixed concentrations in verified host units and account for signed replenishment or removal. |
| `falloff` | Recover the host pressure law, collider number density [M] in source units and efficiencies. Derive density from temperature (K) and pressure (Pa) only with an appropriate equation of state. |
| `CAMx rate`, `CMAQ rate`, `listing` | Match the deck type, special operator or numbered listing to the host driver. Verify concentration, time and parameter units there. |
| `yield`, `SOAP` | Check molecular, mass or carbon basis against source tables. For SOAP supply precursor and oxidant profiles and apply host interpolation and density scaling to ppm/ppm yields. |
| `aging` | Obtain the host bin inventory, OH in ppm, elapsed time in hours and aging coefficient in ppm⁻¹ h⁻¹. |

For material budgets and reservoirs, convert signed molecular tendencies
from verified host units to mol/m³/s using the appropriate density and
dry or moist air basis when needed. Preserve explicit lumped pool bases.
Native gas columns store mass concentrations in kg/m³.

### Which single reactions advance on CPU?

Of the 19,655 catalog 1.0.0 entries, **2,313** advanced in separate
synthetic gas boxes. For the other **17,342**, the check reproduced the
binding rejection and recorded the missing inputs. No integration was
attempted for those entries. Configurations overlap.

| Route | Entries | What the box requires |
| --- | ---: | --- |
| Default native conversion | 2,304 | A balanced gas law and explicit inventories |
| Explicit oxygen | 7 | A second NO + O₃ lock with evolving O₂ after default rejection |
| CAMx CB6r5 1 | 1 | The [guide's triangular branch frequency](../../../guide/processes/gas-chemistry.md#run-an-isolated-photolysis-box) |
| E3SM HO2NO2f | 1 | The [isolated forward law](#e3sm-forward-association) with total air density included once |

The last two still reject generic export. The original audit's 17,344
conversion rejections therefore stand. Comparing by full ID found no
additions, removals, changed revisions or changed conversion diagnostics.

From a development checkout, choose new output directories. The first
command reproduces the original inventory. The second requires its exact
SHA-256, rebuilds the release offline and checks every singleton lock,
requirements report and default export. It retries the seven eligible
oxygen exports explicitly. Use the focused tests for routine changes.

```bash
python -Werror -m scripts.audit_chemistry_catalog --output .artifacts/conversion
python -Werror -m scripts.assess_catalog_singletons \
  --baseline .artifacts/conversion/records.jsonl --output .artifacts/singletons
python -m pytest -Werror --no-cov scripts/tests/catalog_singletons_test.py
python -m pytest -Werror --no-cov scripts/tests/catalog_reservoir_test.py
```

Read `summary.json` by configuration, stage and comparison basis.
In `singletons.jsonl`, find the full `id` and follow `attempts` in order.
Each attempt records the lock digest, blockers, external inputs and
overlapping review questions in `gaps`. For example, complete MCM 1000
needs an inclusive peroxy pool **and** signed partner and oxygen transfers.
A light flag can indicate conflicting evidence. A feedback flag asks
what would be needed if particles controlled light. Neither establishes
atmospheric coupling. Use the [source inventory](#source-rate-families)
for rate provenance and the [binding guide](../../../guide/processes/gas-chemistry.md#bind-and-replay-a-closed-gas-box)
to replace a test state with study inputs.

For CAMx CB6r5 and PMCAMx CB05, check each light flag's
`deck_photolysis` annotation before looking for measurements. The
assessment identifies 42 primary channels and 15 secondary channels
from the pinned parameter decks. It records the file hash, header
lines, full primary ID and each secondary's dimensionless scale.
CAMx 156 uses 0.07 times the frequency for CAMx 1. PMCAMx 97 has a
zero scale on PMCAMx 65. Verify that switch with the host before
assigning any frequency. Neither secondary needs an independent
measurement under its listed relation. These annotations leave the
release requirements and locks intact and supply no forcing to the box.

The check reconstructs each expected binding error from the selection
report, including required external inputs and any explicit atom deficit
for an external material budget. A missing requirement or wrong error
field fails the check even if binding still rejects the channel.

Export and binding share a report. To catch omissions in both paths,
the full sweep also compares four SHA-256 digests against reviewed
1.0.0 evidence by full channel ID and oxygen policy. Every row must
contain exactly one default attempt. Only the seven oxygen cases
require a second attempt, with explicit oxygen, in that order.
The digests cover required external inputs by quantity, provider,
species, units, role and channel list, signed source atom differences,
blocker keys and review flags. Unknown and balanced inventories stay
distinct.
Diagnostic wording and input order are excluded. Investigate any
change against the pinned equations and host requirements before
updating a digest.

Of 211 particle exchange review flags, 13 also carry a light flag.
Those E3SM and WACCM modal SOA rows list photolysis without products.
Check the fate of that material. Eleven CMAQ rows list ASOATJ, ATRPNJ,
AHONITJ or AHOMJ, and four WRF-Chem rows call humidity-dependent
routines. Verify phase ownership and host rates before interpreting
these terms as uptake. The other flags cover 142 SOAP entries, 11 CMAQ
operators, 13 provisional WACCM routine names with an uptake blocker
and 17 WACCM labels alone. All 211 remain blocked. The union with
the light flags gives 3,288 conditional feedback questions.

#### How to check progress

The reference run used Python 3.12 on Linux with the chemistry at
`be212052f0d`. Each 0.25 m³ box ran one budgeted `GasChemistry` cycle in
`CPUSimulation`. Reactants started at equal trace concentrations
$c=10^{10}$ molecules/cm³, with zero product-only concentrations,
298 K and 101,325 Pa. This isolates the kinetic order without evaluating
an atmospheric mixture. Masses use the binding's CIAAW 2024 convention.
A nonreacting N₂ column stayed exactly unchanged wherever the binding
allowed it. E3SM requires exactly three gases and uses its separate
300 K, 100,000 Pa, $10^9$ molecules/cm³, 100 s control.

For the ordinary conversions, evaluate the preserved molecular tuple
$k=A(T/T_{ref})^b\exp(C/T)$ in s⁻¹ or cm³ molecule⁻¹ s⁻¹.
Choose the shorter of one day and the time for $x=k c^{n-1}t$ to reach
0.1, where $n$ is the kinetic order. This limits depletion while keeping
the change measurable. Compare the accepted extent with these independent
solutions in molecules/cm³ before converting to mol/m³.

| Source law | Entries | Expected extent |
| --- | ---: | --- |
| First order | 237 | $c(1-\exp(-x))$ |
| Two distinct consumed reactants | 2,061 | $cx/(1+x)$ |
| One reactant regenerated unchanged | 12 | $c(1-\exp(-x))$ with $n=2$ |
| Two OH per event | 1 | $cx/(1+2x)$ |

For CAMx use the integrated pulse dose of 0.5 in place of $x$ in the
first-order solution. For E3SM use the two-reactant solution with
$k=1.2843700625542213\times10^{-12}$ cm³ molecule⁻¹ s⁻¹.
Multiply each extent by signed stoichiometry to predict each gas change.

RK23 used relative tolerance 10⁻⁹, absolute tolerance 10⁻²² mol/m³,
an initial step of one tenth the duration and a 2,000-trial limit.
The largest relative error across extents, nonzero changes and endpoints
was 1.61 × 10⁻¹⁰ or less against 2 × 10⁻⁸, with zero absolute allowance.
The maximum relative change in active mass or any elemental inventory
was below 4.5 × 10⁻¹⁶. The checks require closure within 10⁻¹² per m³
and per box. Replacement, target change and other process contributions
must each be zero in mol/m³ and mol. Removing a flux, changing its
unit scale or reporting a missing channel fails the assessment.

These comparisons check execution given the pinned interpretation of each
law. They leave the original import, full host chemistry, field accuracy,
combined mechanisms and device execution untested.

### Oxygen in omitted gas products

The [singleton sweep](#which-single-reactions-advance-on-cpu) also writes
`oxygen.jsonl`. Join on the full `id` to see each entry's default blockers
beside its reviewed `reservoir` declaration and lock digest, if available.
The sweep records the option. The separate reservoir tests above run it.

Of 8,946 entries whose first conversion failure was an external material
budget, 4,005 had only oxygen in the listed atom difference and no other
review flags in `gaps`. Products minus reactants counts atoms per event.
Neither sign identifies a molecule or establishes a rate law.

| Listed oxygen difference | Entries | Reviewed O₂ options | No reservoir option |
| --- | ---: | ---: | ---: |
| Negative | 2,420 | 2,369 producing O₂ | 51 |
| Positive | 1,585 | 1,464 consuming O₂ | 121 |

The remaining 172 entries have no reservoir option for the original
equation. They are 171 MCM rows and E3SM `uci5`, which also needs a host
water enhancement. The options include
[WACCM CH4_OH](../../../guide/processes/gas-chemistry.md#supply-oxygen-for-waccm-methane-oxidation),
the eight ozone alternatives below, 32 [host model rows](#oxygen-in-host-model-reactions),
2,278 [peroxy branches](#mcm-peroxy-products),
62 [other MCM oxygen products](#mcm-oxygen-production)
and 1,452 [MCM uptake channels](#mcm-oxygen-uptake).
Combining the 2,313 original singleton runs with the 3,833 reservoir
runs gives 6,146 distinct IDs integrated on CPU. The other 13,509 IDs
were outside those successful runs. This count excludes tests of
[proposed MCM corrections](../../../guide/processes/gas-chemistry.md#inspect-a-proposed-mcm-product-correction).
The 2,304 default exports are unchanged.

The [OH evaluation](https://iupac-aeris.ipsl.fr/datasheets/pdf/HOx13.pdf)
and [HO₂ evaluation](https://iupac-aeris.ipsl.fr/datasheets/pdf/HOx15.pdf)
identify the products. In each case ozone and the radical have order
one. Use the source coefficient in cm³ molecule⁻¹ s⁻¹ with temperature
`T` in kelvin. Multiply by the Avogadro constant and 10⁻⁶ once for
m³ mol⁻¹ s⁻¹.

| Source and label | Products including reviewed oxygen | Source coefficient |
| --- | --- | --- |
| MCM α-pinene 14, MCM complete 14, CAMx 12, PMCAMx 12, CMAQ R034 | HO₂ + O₂ | `1.70e-12 exp(-940/T)` |
| CAMx 13 | OH + 2 O₂ | `2.03e-16 (T/300)^4.57 exp(693/T)` |
| PMCAMx 13, CMAQ R035 | OH + 2 O₂ | `1.00e-14 exp(-490/T)` |

The MCM KPP files list reaction 14 on lines 409 and 6259. CAMx CB6r5
lines 161–162 and [PMCAMx CB05](https://doi.org/10.5281/zenodo.4071362)
lines 200–201 supply type 3 parameters. The corresponding `lsrxn` and
`lsrate` files give the reactants and species tendencies. Both decks
use molecular units. The [CAMx evaluator](https://github.com/wcd940816/camx7.2modified/blob/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CAMx/exptbl.f#L162-L169)
negates the deck energy parameter, giving a positive exponent for row 13.
[CMAQ R034 and R035](https://github.com/USEPA/CMAQ/blob/5.5/CCTM/src/MECHS/cracmm2/mech_cracmm2.def#L210-L211)
use [HO for OH](https://github.com/USEPA/CMAQ/blob/5.5/CCTM/src/MECHS/cracmm2/cracmm2_speciesdescription.csv#L56-L57).
The [generated laws](https://github.com/USEPA/CMAQ/blob/5.5/CCTM/src/MECHS/cracmm2/RXNS_FUNC_MODULE.F90#L381-L384)
confirm both negative exponents.

The other eight matches stay separate. WACCM `OH_O3` and `HO2_O3`
already include O₂. E3SM `lo3_oh` and `lo3_ho2` list fixed O₂.
WRF-Chem T009 and T010 retain their KPP annotation blockers. Both MCM
18 rows retain their source expression without compiled kinetics.
Neither SOAP configuration contains either reaction.

The [guide examples](../../../guide/processes/gas-chemistry.md#choose-a-radical-and-ozone-source)
show how to select one row. For each ozone production lock, the tests compare
equal-dose depletion with the analytical second-order solution in 0.25
and 3 m³ boxes. They check signed species, atom and mass budgets with
evolving, constant and time-varying O₂. These are isolated numerical
checks. They establish neither host simulation parity nor field accuracy.

### Oxygen in host model reactions

Which transport model rows omit O₂ from a known reaction? The 32 rows
below cover 16 distinct reactions. Each deck supplies its own rate and
products. The added O₂ has kinetic order zero.

| Net reaction with O₂ | Rows | Evidence |
| --- | --- | --- |
| O + HO₂ → OH + O₂ | CAMx 15, PMCAMx 44 | [IUPAC][iupac-i] 16 |
| NO₂ + O → NO + O₂ | CAMx 5, PMCAMx 4, CMAQ R054 | [IUPAC][iupac-i] 32 |
| NO₃ + O → NO₂ + O₂ | CAMx 31, PMCAMx 46 | [IUPAC][iupac-i] 34 |
| NO₂ + O₃ → NO₃ + O₂ | CAMx 26, PMCAMx 7, CMAQ R037 | [IUPAC][iupac-i] 58 |
| 2 NO₃ → 2 NO₂ + O₂ | CAMx 35, PMCAMx 50, CMAQ R062 | [JPL 15-10](https://jpldataeval.jpl.nasa.gov/) C25 |
| NO₂ + NO₃ → NO + NO₂ + O₂ | CAMx 30, PMCAMx 17, CMAQ R061 | JPL 15-10 C24, [JPL 92-20](https://ntrs.nasa.gov/citations/19930013935) C21 |
| NO₃ + HO₂ → OH + NO₂ + O₂ | CAMx 33, WRF-Chem T022 | [IUPAC][iupac-i] 48 |
| NO₃ + HO₂ → HNO₃ + O₂ | PMCAMx 48 | [IUPAC][iupac-i] 48 |
| NO₃ + O₃ → NO₂ + 2 O₂ | CAMx 34, PMCAMx 49 | Inferred, see below |
| CH₂O + NO₃ + O₂ → CO + HO₂ + HNO₃ | CMAQ R148, WACCM `CH2O_NO3`, WRF-Chem T041 | [IUPAC][iupac-ii] 71, 95 |
| CH₂O + O + O₂ → CO + HO₂ + OH | WACCM `CH2O_O` | JPL 92-20 D22, [IUPAC][iupac-ii] 95 |
| CH₃O₂ + NO + O₂ → CH₂O + HO₂ + NO₂ | WACCM `CH3O2_NO`, E3SM `lch3o2_no` | [IUPAC][iupac-ii] 120, 100 |
| 2 CH₃O₂ + O₂ → 2 CH₂O + 2 HO₂ | WACCM `CH3O2_CH3O2a`, E3SM `lch3o2` | [IUPAC][iupac-ii] 139, 100 |
| O(¹D) + CH₄ + O₂ → CH₃O₂ + OH | WACCM `O1D_CH4a` | [IUPAC][iupac-ii] II.A1.2, 86 |
| O(¹D) + CH₄ + O₂ → CH₂O + H + HO₂ | WACCM `O1D_CH4b` | [IUPAC][iupac-ii] II.A1.2, 97, 100 |
| O(¹D) + H₂ + O₂ → HO₂ + OH | WRF-Chem T005 | [IUPAC][iupac-i] 18, 14 |

[iupac-i]: https://doi.org/10.5194/acp-4-1461-2004
[iupac-ii]: https://doi.org/10.5194/acp-6-3625-2006

Closing the oxygen budget does not settle the source chemistry. Each lock
carries the relevant limit in `applicability`. A native mechanism file has no
place for it, so `chem export` prints the limit. Share the lock with the file.

- **NO₃ + O₃** has no evaluated product study that we could find. Given
  the listed NO₂, two O₂ are the only exothermic home for the other four
  oxygen atoms. The [CB05 report](https://www.camx.com/Files/CB05_Final_Report_120805.pdf)
  attributes the rate to [Hjorth et al.](https://doi.org/10.1002/kin.550240107)
  [CB7](https://www.tceq.texas.gov/downloads/air-quality/research/reports/photochemical/5822121802020-20210630-ramboll-cb7.pdf)
  removed the reaction as uncompetitive.
- **NO₂ + NO₃** was described in JPL 92-20 as not firmly established. Its
  rate is inferred from N₂O₅ studies.
- **NO₃ + HO₂** appears with two sets of products. IUPAC recommends no
  branching ratio. The most direct study it cites found almost entirely
  OH + NO₂ + O₂, so treat PMCAMx 48 as a source convention.
- **E3SM `lch3o2`** assigns the total CH₃O₂ self-reaction rate to the
  radical branch. IUPAC gives that branch a 0.37 share at 298 K.
- **WACCM `CH2O_O`** excludes a possible 30% H + HCO₂ channel, which JPL
  92-20 reports as unconfirmed.

The 11 uptake rows need excess O₂ throughout. The slowest capture step at
298 K and 1 atm is CH₃O + O₂, about 0.1 ms. It outpaces CH₃O + NO by only
about 12 to 1 at 1 ppm NO. Excess O₂ alone does not guarantee rapid capture.
H + O₂ and CH₃ + O₂ also need a third body, so at low pressure they slow
with pressure squared. In air at 1 Pa, H capture takes about 30 minutes.
Check that every capture step stays much shorter than the run.

**E3SM `uci5` requires a separate [water-dependent binding](#water-dependent-ho2-loss).** The [host routine](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/mozart/llnl_O1D_to_2OH_adj.F90#L166-L173)
multiplies HO₂ + HO₂ by $1 + 1.4 \times 10^{-21}[\mathrm{H_2O}]\exp(2200/T)$
with water in molecules cm⁻³. At 298 K and 50% relative humidity the
factor is 1.86, so the listed law alone would be 46% too slow.

Run `python -m pytest -Werror --no-cov scripts/tests/catalog_host_oxygen_test.py`
to compare all 32 rows with analytical extents at 275 K while O₂ evolves,
stays fixed or follows a target. The tests check species, atom and mass
budgets. They establish neither host simulation parity nor field accuracy.

### Compare the two MCM inventories

Start with the 4,005 entries in [the oxygen ledger](#oxygen-in-omitted-gas-products).
Keep the two MCM configurations and set aside reaction 14 in each,
already counted in the ozone comparison. This leaves **3,963 IDs**.
An earlier failure to convert the rate, as for MCM 18, keeps a reaction
outside this set even if the listed atoms also disagree.

| Configuration | Produces O₂ | Consumes O₂ | Blocked deficit | Blocked surplus |
| --- | ---: | ---: | ---: | ---: |
| Complete | 2,217 | 1,388 | 48 | 121 |
| α-pinene | 123 | 64 | 2 | 0 |

All 189 α-pinene entries match complete entries by equation and rate
expression, including the two blocked deficits. The 3,963 IDs represent
3,774 distinct equation and rate pairs. Keep both full IDs when checking
provenance. Choose one source for a calculation. Each reservoir lock
covers just one reaction.

Across both configurations, the 2,340 producers comprise 2,278
[peroxy branches](#mcm-peroxy-products) and 62 [other pathways](#mcm-oxygen-production).
Of the 1,452 consumers, 1,341 take one O₂ and 111 take two.
See the [guide comparison](../../../guide/processes/gas-chemistry.md#check-an-mcm-oxygen-budget)
and the evidence needed for the [50 deficits](#why-50-entries-remain-blocked)
and [121 surpluses](#why-121-candidates-stay-blocked) that remain blocked.

From a development checkout, run the first command to count atoms from
the listed equations, compare the two sources and check all 171 denials.
Run the longer second command to integrate each supported ID individually
at 285 K, including the slow cases.

```bash
python -m pytest -Werror --no-cov scripts/tests/catalog_singletons_test.py -k mcm_oxygen_partition
python -m pytest -Werror --no-cov scripts/tests/catalog_peroxy_test.py scripts/tests/catalog_uptake_test.py
```

Before adding 9456, 14940 and the 32 host model rows, the [offline sweep](#which-single-reactions-advance-on-cpu)
on Linux with Python 3.12 at `3cd4ed9d4e4`
reproduced the original conversion and singleton files byte for byte.
The SHA-256 of `oxygen.jsonl`, including declarations and lock hashes,
was `e48acf3dea5fe5b2a0291e65d43443be7a9603362f9c34fc93f330a44f92f1f2`.
All 3,963 default bindings failed. With explicit O₂, the 3,790 supported
IDs advanced in separate synthetic CPU boxes.

An independent replay of those IDs at 301 K and 97 kPa used 0.4 m³ and
evolving O₂ initially at 1 µmol/m³. Start the first listed reactant at
120 nmol/m³ and the second, if present, at 70 nmol/m³. Start product-only
gases at zero. For two consumed gases with initial concentrations $a>b$,
choose $kat=0.18$ in consistent molar units. With $E=\exp((a-b)kt)$,
the extent per volume is $ab(E-1)/(aE-b)$. For one consumed gas, set
the loss frequency times duration to 0.18, including the concentration
of any regenerated reactant in the frequency. The expected fractional
loss is $1-\exp(-0.18)$.

With the [uptake solver settings](#reproduce-the-uptake-checks), the
largest absolute component error divided by analytical extent was below
3.75 × 10⁻¹¹. These checks cover source kinetics and material accounting.
They leave oxygen sufficiency in air, combined mechanisms and GPU
execution untested.

### MCM peroxy products

Which branches release one O₂? The [MCM v3.3.1 construction protocols](https://mcm.york.ac.uk/MCM/about/construction)
for [non-aromatic](https://doi.org/10.5194/acp-3-161-2003) (§§4.6.3–4)
and [aromatic](https://doi.org/10.5194/acp-3-181-2003) chemistry
identify the pathways. See also the [original protocol](https://doi.org/10.1016/S1352-2310%2896%2900105-7)
and [aromatic updates](https://doi.org/10.5194/acp-5-641-2005). The older
NO₃ equation omits O₂.
[Jenkin et al. (2019), R4, R6a and R6d](https://doi.org/10.5194/acp-19-7691-2019)
give the explicit coproducts. Each row below has unit O₂ yield and zero
O₂ kinetic order. Counts are catalog IDs, including overlapping snapshots.

| Branch | Product test | Complete | α-pinene |
| --- | --- | ---: | ---: |
| R4, NO₃ | Corresponding oxy radical and NO₂ | 947 | 50 |
| R6a, HO₂ | Hydroperoxide, including peracid | 1,192 | 67 |
| R6d, HO₂ | Corresponding oxy radical and OH | 20 | 2 |

Compare the three [York](https://mcm.york.ac.uk/MCM/about/archive)
files in each catalog 1.0.0 snapshot with the manifest digests. For
each ID, check the KPP line and expression, the peroxy list and the
species table's peroxy flag. Locate the unpaired electron on the
terminal oxygen of the O–O group in the SMILES. For R6a, add H there.
For R4 and R6d, remove the terminal O and check the resulting radical
and its coproduct. Compare the full molecular graph, including the
carbon skeleton, substituent positions and other peroxide groups.
An acyl peroxy radical can form a peracid or an acyloxy radical.
For example, α-pinene 725 and 854 have these respective products.
The competing acid plus O₃ branch 726 has no omitted O₂.

The review retained these specific source conventions.

- [Isoprene chemistry](https://doi.org/10.5194/acp-15-11433-2015)
  includes rapid ISOPCO to CISOPCO isomerisation (p. 11438).
  Complete 4049 lists CISOPCO. Complete 3942, 4050, 16684 and 16689
  use shared hydroperoxide products with unspecified double-bond geometry.
- York treats [CH3SOO2](https://mcm.york.ac.uk/MCM/species/CH3SOO2)
  and [CH3SO2O2](https://mcm.york.ac.uk/MCM/species/CH3SO2O2) as peroxy
  radicals. Apply the peroxy analogy only to the six listed branches
  corresponding to [Jacob et al. (2024), reactions 73, 74, 78, 91, 92 and 96](https://doi.org/10.5194/acp-24-3329-2024).
  The first radical's propagating branches give sulfur-centred CH3SO2,
  the second's give CH3SO3. These are model assignments.
- Shared InChIKeys do not authorize substituting species. Complete 8050
  and 13847 retain CHOMOHCO3 and COHM2CO3 respectively, their own product
  IDs and different factors (0.56 and 0.41).

Of the remaining 3,963 MCM oxygen-only first failures after the two
ozone locks, 1,573 had positive oxygen differences and 89 deficits
had neither partner. Four inorganic pairs and four nonperoxy radicals
also fall outside these branches. Complete 9883, 10237, 10585, 13174,
13189 and 13222 list fragments including CO and HO₂. Complete 9220
retains the peroxy radical and 13832 and 14916 list acid structures.
All nine leave odd oxygen differences. Six further two-oxygen deficits
fail the graph comparison. Complete 7750 and 7761 move a methyl group,
10271 and 10631 interchange straight and branched substituents, and
9376 and 11208 change aromatic substitution positions. No fractional
oxygen, corrected structure or alternative kinetic law was supplied.

Another 23 RO₂ + HO₂ entries have a two-oxygen deficit but fall outside
the 3,963 because rate conversion fails first. The CH₃O₂ branch in
α-pinene 52 and complete 53 has a temperature-dependent branching
fraction. The other 21 complete entries multiply `KRO2HO2` by two
numeric factors, as in 5513 and 13303. Catalog 1.0.0 retains those
expressions without compiled rates. Selecting an O₂ reservoir cannot
resolve that missing rate law.

Keep the actual KPP multipliers and literal rates. In cm³ molecule⁻¹ s⁻¹,
`constants_mcm.f90` lines 67, 75 and 77 give
`KAPHO2 = 5.2e-13 exp(980/T)`, `KRO2HO2 = 2.91e-13 exp(1300/T)`
and `KRO2NO3 = 2.3e-12`. Here `T` is in K. For α-pinene 722 the factor
1.74 gives 4.002 × 10⁻¹². The [guide example](../../../guide/processes/gas-chemistry.md#track-oxygen-from-one-mcm-peroxy-branch)
uses the literal `1.36e-13 exp(1250/T) × 0.15`. Convert once by
multiplying by 6.02214076 × 10¹⁷ for mol/m³ inputs.

Run `python -m pytest scripts/tests/catalog_peroxy_test.py` offline
from the source checkout, including the slow test. Each line of
`mcm_peroxy.tsv` gives the configuration, label, branch and SHA-256 of
the installed record. Verify the digest on sorted, compact JSON including
the full ID. The inventory checks the snapshot pins and source coefficient
at 265 and 310 K. The CPU test compares each lock with equal-dose
extent $c_0^2 k t / (1 + c_0 k t)$ at 285 K, alternating oxygen ownership
and box volume. Separate unequal-dose checks at 310 K used 150 and
80 nmol/m³ for the peroxy radical and its partner, respectively.
For each ID, compare one second in 0.25 and 3 m³ with evolving, fixed and
linearly interpolated O₂. Start at 40 nmol/m³ and use targets of 50 and
20 nmol/m³ at 0.4 and 1 s for the varying case. Chemical production must equal the extent.
Replacement cancels production only for maintained O₂. Account for
target changes separately in atom and mass budgets. These tests address
isolated CPU integration. They leave branch yields in air, network
behavior and GPU execution unvalidated.

### MCM oxygen production

Which of the other 112 MCM entries with a negative oxygen difference
can release molecular oxygen? The two exports overlap, so the 112 IDs
represent 106 distinct equation and rate pairs. For **62 IDs**, the
model assigns one O₂ molecule per event with kinetic order zero for
O₂. The [NO₂ example](../../../guide/processes/gas-chemistry.md#keep-no2-in-the-rate-for-mcm-11)
shows why a gas with **zero net change** can still control the rate.

Use the [York archive](https://mcm.york.ac.uk/MCM/about/archive) and the
[construction protocols](https://mcm.york.ac.uk/MCM/about/construction)
with the corresponding KPP, species and constants files. Each line of
`mcm_products.tsv` pins a configuration, label, pathway and complete
catalog record digest. The snapshot digest also has to match. For these
entries the rates are literal in KPP. The FACSIMILE and Fortran exports
agree on the listed products and rates. These comparisons check source
transcription. The table gives the basis for each O₂ assignment.

| MCM v3.3.1 entries | IDs | Evidence for one O₂ per event |
| --- | ---: | --- |
| Both exports, 4, 8 and 27 | 6 | [Atkinson et al. (2004)](https://doi.org/10.5194/acp-4-1461-2004), reactions 32 and 58 give NO from O(³P) + NO₂ and NO₃ from NO₂ + O₃. Reaction 48 channel (2) gives OH and NO₂ from HO₂ + NO₃. York assigns the full rate to this last channel. The evaluation also discusses HNO₃ formation. |
| Both exports, 11 | 2 | [Cantrell et al. (1990)](https://doi.org/10.1029/JD095iD12p20531) inferred a rate coefficient ratio from NO and NO₂ measurements. The [NASA/JPL evaluation](https://science.jpl.nasa.gov/media/documents/JPL_Publication_15-10.pdf#page=94) finds evidence for net NO₃ loss to NO and O₂ but leaves the specific NO₂ + NO₃ pathway uncertain. We retain the MCM rate for that pathway, separate from N₂O₅ formation in 12. |
| Complete, phenoxy + ozone | 37 | [Jenkin et al. (2003), Eq. 4](https://doi.org/10.5194/acp-3-181-2003) describes O transfer to phenoxy. Adding terminal O at the radical site must reproduce the aryl peroxy graph, including substituent positions. York uses the phenoxy rate of 2.86 × 10⁻¹³ for these analogues. |
| Complete, 9188, 11702 and 11898 | 3 | The trialkyl radicals regenerate their phenols by H transfer from HO₂. See [Jenkin et al., p. 188](https://doi.org/10.5194/acp-3-181-2003) and [Carter et al. (2025), §6.1](https://doi.org/10.5194/acp-25-199-2025) for the product channel. Retain York's rate of 1.00 × 10⁻¹³. |
| Complete, 14942, 14952 and 14966 | 3 | Each sulfur peroxy radical loses its O–O group to recover CH3S, CH3SO or CH3SO2. Compare the O₂ association immediately preceding each row and [Jacob et al. (2024), Table A1](https://doi.org/10.5194/acp-24-3329-2024), pairs 39/56, 52/79 and 70/97. |
| Complete, 14944, 14964 and 14980 | 3 | Jacob et al. 38, 68 and 82 give the named products. Ozone transfers one O to [CH3S](https://doi.org/10.5194/acp-11-293-2011) or [CH3SO2](https://doi.org/10.5194/acp-3-487-2003). CH3SO3 takes H from HO₂ to form [methanesulfonic acid](https://doi.org/10.1021/cr020529+). |
| Complete, 16326–16333 | 8 | [Jenkin et al. (2015), Fig. 1 and Table S1](https://doi.org/10.5194/acp-15-11433-2015) explicitly give the reverse of O₂ addition to the allylic radicals. The source SMILES and supplementary scheme distinguish CISOPA from TISOPA and CISOPC from TISOPC even where York's InChIKeys coincide. |

The earlier [aromatic update](https://doi.org/10.5194/acp-5-641-2005)
also discusses phenoxy capture by NO₂. The isolated ozone channel
does not describe competition among those sinks. Likewise, the sulfur
assignments retain York's coefficients, including the original CH3SOO
dissociation and CH3S + O₃ rates. Jacob et al. revised both. Neither
a unit branch yield in air nor a modern rate recommendation follows
from replaying the source.

#### Why 50 entries remain blocked

Of 77 two-atom deficits, 15 lack support for an O₂ term.

- The six [peroxy connectivity mismatches](#mcm-peroxy-products) remain.
  Adding O to TM124O (9374) or MET1O (11206) also changes the ring
  positions relative to the listed peroxy product. These assignments
  need independent structural evidence.
- The peroxyacyl nitrate reactions 12249, 14461 and 14552 need a
  specific fragmentation budget. The generic [Saunders et al. (2003),
  Eqs. 27–28](https://doi.org/10.5194/acp-3-161-2003) do not establish
  O₂ release with the listed acetone and dialdehyde fragments or the
  two hydroxymethyl products.
- Jacob et al. reaction 102 repeats MSIA and NO₂ for 14963. It leaves
  the oxygen fate unspecified. The neighboring thermal dissociation
  uses a different reaction and cannot establish this OH pathway.
- Complete 16284–16286 would convert the carbonyl oxide BCKBOO back
  to the cyclic alkene BCKET. [Jenkin et al. (2012), Fig. 6](https://doi.org/10.5194/acp-12-5275-2012)
  shows BCKET as the ozonolysis precursor. Simple oxygen transfer
  would leave a carbonyl. Ring reconstruction needs separate evidence.

The other 35 entries lose one or three O atoms. They include nitrate,
hydroperoxide and peroxyacyl nitrate fragments, acid products, an
unchanged peroxy radical and incomplete alkoxy channels. They need
resolved products or partner budgets. A fractional O₂ term cannot
establish molecular identity.

Two of these entries in the complete mechanism also need a rate check.
Reaction 14131 converts `C818O2` to `C818O` and 14548 converts `C626O2`
to `C626O`. Both use `1.30E-12*0.6`.
Each lists one reactant and leaves one oxygen atom unaccounted for.
Neither expression specifies a partner or an RO₂ pool. Confirm the
intended rate order and units before supplying any missing partner.

#### Check isolated CPU extents

Run `python -m pytest scripts/tests/catalog_peroxy_test.py -k oxygen_products`
including the slow cases. Start each reactant at 10 nmol/m³ and each
product-only gas at zero. At 285 K use the literal first-order rate in
s⁻¹ or multiply the bimolecular rate in cm³ molecule⁻¹ s⁻¹ by
6.02214076 × 10¹⁷ for mol/m³ inputs. For a dose $c$ and rate $k$,
choose the duration so that $kt=0.3$ for dissociation or $kct=0.3$ for
bimolecular reactions. The expected extent per volume is
$c(1-\exp(-kt))$ for dissociation and $c^2kt/(1+ckt)$ for equal doses
of two consumed gases. For 11 use
$[\mathrm{NO_3}]_0(1-\exp(-k[\mathrm{NO_2}]_0 t))$ because NO₂ returns.

For slow reactions the test interval can exceed 100,000 s. The default
one-second step limit would exhaust the 100,000 trials in one call.
The 285 K tests set `max_step=max(1, duration_s)` in `ChemistrySolver`
and keep adaptive error control with `rtol=1e-10` and `atol=1e-22`.

Each ID runs in 0.25 and 3 m³ with evolving, prescribed and linearly
interpolated O₂. In the last case the O₂ target reaches 20 nmol/m³
halfway and ends at 10 nmol/m³. Production equals the extent.
Replacement cancels production only when a target is maintained.
The independent target change enters the atom and mass budgets.

A second 372 runs at 310 K and 95 kPa used 150 nmol/m³ of the first
listed reactant and 80 nmol/m³ of the second where present. The
dimensionless duration was 0.25 using the first dose. O₂ started at
40 nmol/m³ with history targets of 50 and 20 nmol/m³ at 40% and 100%
of the duration. The largest component error divided by extent was
1.74 × 10⁻¹¹. The largest atom or mass residual relative to its initial
inventory was 3.19 × 10⁻¹⁶. These tests cover isolated CPU bookkeeping
and kinetics. They leave atmospheric yields, host concentrations,
networks and GPU execution untested.

### MCM oxygen uptake

Which entries can consume O₂ without adding a concentration factor to
the source rate? Of **1,573** MCM candidates with excess O atoms on
the product side, **1,452** have an identified pathway under an explicit
excess-O₂ assumption. All 64 α-pinene entries also occur in the complete
export. This leaves 1,388 supported equation and rate pairs out of 1,509.
Select just one full ID as in the [returned OH example](../../../guide/processes/gas-chemistry.md#supply-oxygen-when-oh-returns-in-mcm-16373).

For each line of `mcm_uptake.tsv`, use the configuration and label to
retrieve the original row from catalog 1.0.0. Compare the complete row
SHA-256 and snapshot pin. Check the [York v3.3.1 files](https://mcm.york.ac.uk/MCM/about/archive)
against the listed equation, kinetic expression, species structures and
constant definitions. The complete FACSIMILE and Fortran exports agree
on each channel, including repeated products. Match equations and rates
across formats because numbering differs.

#### How many O₂ molecules enter each event?

Start with the [construction protocol](https://mcm.york.ac.uk/MCM/about/construction).
Trace the radical site and its fate using the source structures, including
the positions of substituents and any specified alkene geometry. For example,
after NO₃ abstraction from an aldehyde, check for HNO₃ and for O₂ capture
at the acyl site. If the channel expels CO first, follow the remaining
radical instead. Verify the entire product set and then the elemental
balance. The atom difference alone cannot identify a donor.

| Pathways in the two exports | IDs | O₂ per event | Basis |
| --- | ---: | ---: | --- |
| Abstraction, addition to C=C, enols and the hydroxy fragment in 3891 | 462 | 1 | [Saunders et al.](https://doi.org/10.5194/acp-3-161-2003), §§4.1, 4.3 and 4.5. Include the allyl and pinene alternatives before radical capture. |
| Alkoxy cleavage, H shifts, oxidation to HO₂ and CO losses, including after NO₃ abstraction | 654 | 1 | Saunders reactions 2, 3, 6, 8 and 21–26. A ring can open without splitting the carbon skeleton. The aldehyde H shifts include the [β-caryophyllene analogy](https://doi.org/10.5194/acp-12-5275-2012). For 5748, 5984 and 12155 retain the rapid lumped `KDEC` law. |
| Excited carbonyl oxides and furanone ozonolysis | 78 | 1 | Separate the vinyl hydroperoxide route (Saunders 18–20), [CH₂OO to HCO](https://doi.org/10.1039/D3EA00094J) and [OH + CO + radical cleavage, pathway B′](https://intra.engr.ucr.edu/~carter/pubs/s99txt.pdf#page=144). Follow oxygen capture by the radical or oxidation to HO₂. |
| Hydroxyarenes, peroxide bridge cleavage and anhydrides | 122 | 1 | [Jenkin et al.](https://doi.org/10.5194/acp-3-181-2003), §4.5.3, and [Bloss et al.](https://doi.org/10.5194/acp-5-641-2005), §§2.1–2.4. Check both fragments for each representative alkoxy split. Anhydride closure releases H or alkyl for O₂ capture. |
| Epoxide opening, methyl formate, methylfuran and sulfur fragments | 14 | 1 | Apply alkoxy scission and trapping to epoxyalkyl radicals and to ETHOXO₂ after NO propagation. See [ester rearrangement to HCO](https://doi.org/10.1021/jp0041398), [3-methylfuran to dialdehyde](https://doi.org/10.1016/j.atmosenv.2013.05.033) and [Jacob et al., Table A1](https://doi.org/10.5194/acp-24-3329-2024), rows 33, 49, 55, 69 and 83 for CH₃ capture. Keep the York coefficients. |
| HODMSO2 + NO | 1 | 1 | [Sulfone formation](#two-oxygen-budgets-for-hydroperoxyl-formation) after NO₂ release. |
| Selected isoprene, vinylperoxy and hydroperoxyaldehyde branches | 10 | 1 | [Jenkin et al.](https://doi.org/10.5194/acp-15-11433-2015), Table S1 and Figs. 6 and 9. For 16375 and 16399, NO₃ abstracts the aldehydic H to give HNO₃ and the corresponding acyl radical. Follow each isomer separately through O₂ addition to its peracid and OH. |
| Bicyclic peroxy and epoxy-oxy routes | 107 | 2 | In 91 bicyclic channels the first O₂ forms the bridge and the second forms the peroxy group. In 16 epoxy-oxy channels the opened radical reacts with a second O₂ to yield HO₂ (Jenkin §4.5.3). |
| CISOPAO and CISOPCO to hydroperoxy peroxy radicals | 2 | 2 | Follow **both** O₂ arrows in [Figs. S1 and S2](https://acp.copernicus.org/articles/15/11433/2015/acp-15-11433-2015-supplement.zip) for 16350 and 16353. A 1,6 H shift after the first capture leaves the –OOH group and a second site for capture. Table S1 abbreviates the sequence as (+O₂). |
| ACROOA and MACROOA fragmentation | 2 | 2 | In 3902 and 4187 the B′ analogy leaves a vinyl or isopropenyl radical. Its O₂ reaction gives HCHO and formyl or acetyl (Saunders 7). Another O₂ gives CO and HO₂ or acetylperoxy (3 or 2). Count both CO molecules in 3902. |

Group the entries by the fate of oxygen. For example, NO₃ abstraction
from formaldehyde in 170 and 4281 leaves HCO, which reacts with O₂
to form CO and HO₂. Count these two with the 20 other NO₃ abstractions
followed by CO loss in the second row.

For 3914, 3924 and 4251, [Carter, Table 40](https://intra.engr.ucr.edu/~carter/pubs/s99txt.pdf#page=147)
gives a possible cleavage of excited HCO–CHOO to OH, CO and HCO.
Oxidation of HCO accounts for the second CO and the single O₂ consumed.
For [MGLYOOA](https://www.mcm.york.ac.uk/MCM/species/MGLYOOA) and
[MGLYOOB](https://www.mcm.york.ac.uk/MCM/species/MGLYOOB) in 4222 and
4266, the listed acetylperoxy product retains the methyl group. Model
the oxygen uptake by analogy to Saunders (8), in which CH₃C(O)CO
loses CO and the remaining acetyl radical captures one O₂. The preceding
steps that release OH remain uncertain. Neither case establishes the
vinyl hydroperoxide sequence. Use the MCM branch factors throughout.
In particular, B′ is a general cleavage analogy for 3902 and 4187.
Carter's Table 40 assigns other fates to those unsaturated species.
It also assumes an oxygen shift in R–C(O)–CHOO when that shift forms a
more substituted carbonyl oxide. For 4237, 6677, 7701, 8039, 9848, 10352,
11651 and 11938, follow the listed MCM products. The B′ analogy accounts
for the CO and OH losses and leaves an acyl radical to capture O₂.

For furanone ozonolysis, 8385, 8698 and 11941 release CO. In 9042 and
9593 the peroxy product retains all the carbon. For these two, use the
hydroperoxide analogy (Saunders 18–20) after ring opening. The OH loss
and O₂ addition preserve the carbon skeleton of the opened ring.

For 16533, the MCM assigns one dialdehyde and one HO₂ per OH reaction
with 3-methylfuran. [Jenkin et al. (2015), §2.2.6](https://acp.copernicus.org/articles/15/11433/2015/acp-15-11433-2015.pdf#page=14)
report a dialdehyde yield of only (38 ± 2)% in experiments near 5 ppm
NO. Treat the unit yield as a model assumption that may depend on NO.

The representative hydroxyarene products in Bloss §2.4 cover several
positions of the phenolic OH on the same alkyl skeleton. Similarly,
Jenkin §4.5.3 assigns alternative dicarbonyl and furanone pairs to a
single bicyclic radical. The check allows these documented groups and
retains each original name, branch and rate. It does not identify an
individual isomer yield in air.

#### Two oxygen budgets for hydroperoxyl formation

For [9456](https://mcm.york.ac.uk/MCM/species/TM123B), number the ring
of 1,2,3-trimethylbenzene with methyls at C1, C2 and C3. OH addition at
C2 (ipso) and peroxy formation at C3 allow a C3–O–O–C1 bridge.
Rearrangement gives the C3–C4 epoxide and an alkoxy radical at C1.
Cleaving C1–C2 gives a ketone at C1 and an α-hydroxy radical at C2.
A second O₂ takes the **hydroxyl** H, forming HO₂ and the second ketone.
Neither carbon needs a C–H bond. The C5=C6 bond and all three methyl
attachments match [TM123OXMUC](https://mcm.york.ac.uk/MCM/species/TM123OXMUC).
This is a site assignment for the [representative epoxy-oxy pathway](https://acp.copernicus.org/articles/3/181/2003/acp-3-181-2003.pdf#page=6).
[Bloss et al., Table 1](https://acp.copernicus.org/articles/5/641/2005/acp-5-641-2005.pdf#page=3)
assign the remaining 0.21 of the OH rate to this pathway. That fraction
does not measure the probability of attack at C2.
[Bohn and Zetzsch, §3.3.1](https://doi.org/10.1039/C2CP42434G)
discuss ortho and ipso adducts for this isomer without resolving a
yield for this particular site.

For [14940](https://mcm.york.ac.uk/MCM/species/HODMSO2), NO removes
the terminal peroxy oxygen as NO₂. The remaining (CH₃)₂S(OH)O radical
reacts with one O₂ to give dimethyl sulfone and HO₂.
[Chen and Jang, Tables S2 and S1](https://acp.copernicus.org/articles/12/10257/2012/acp-12-10257-2012-supplement.pdf)
connect reactions 79 and 6. Reaction 5 competes by forming methyl and
methanesulfinic acid. With their coefficients at 298 K and an illustrative
5 × 10¹⁸ O₂ molecules cm⁻³, these two losses alone give a sulfone fraction
of 6 × 10⁶ / (6 × 10⁶ + 1.5 × 10⁷), about 0.29.
The selected York channel assigns **one sulfone per event** and keeps
`KRO2NO`. [Jacob et al., Table A1, reaction 24](https://doi.org/10.5194/acp-24-3329-2024)
use the same net products with a different NO coefficient of
5 × 10⁻¹² cm³ molecule⁻¹ s⁻¹. The oxygen term accounts for the York
products without resolving this competition.

#### Why 121 candidates stay blocked

- 69 have one extra oxygen atom and three have three. An O₂-only budget
  cannot account for them. Check the complete coproducts and identities.
- 47 lack a supported structural mapping, including 13 nitroarene
  additions and 13 nitrocatechol fragmentations. Other cases need
  resolution of oxygen and nitrate positions, the epoxide cleavage
  site or the carbon skeleton. For example, 11918 and 11919 list the
  ortho product ETOLO2 for meta and para parents.
- For 12559 and 16275 the acid formation and CO loss sequences,
  respectively, need independent support.

#### Reproduce the uptake checks

Run `python -m pytest scripts/tests/catalog_uptake_test.py` including
the slow test. Of the 817 first-order and 635 bimolecular entries,
655 use `KDEC` (10⁶ s⁻¹), 187 use `KNO3AL`
($1.44 \times 10^{-12}\exp(-1862/T)$) and two use `KRO2NO`
($2.7 \times 10^{-12}\exp(360/T)$). The other 608 use literal rates.
Retain each source multiplier. Multiply cm³ molecule⁻¹ s⁻¹ by
6.02214076 × 10¹⁷ once for m³ mol⁻¹ s⁻¹. Oxygen has order zero in
every uptake channel.

At 285 K use 10 nmol/m³ per source reactant and 40 nmol/m³ of O₂.
For first-order decay set $kt=0.25$ and for bimolecular reactions
$kct=0.25$ with initial dose $c$. The extent per volume is
$c(1-\exp(-0.25))$ for first-order loss or regenerated OH and
$c\,0.25/1.25$ for two consumed reactants. Compare chemical change,
replacement and target drift separately in 0.25 and 3 m³ boxes with
evolving, fixed and linearly varying O₂. The varying targets reach
50 nmol/m³ halfway and finish at 1 nmol/m³. Replacement offsets the
chemical loss even as the target falls.

The finite bound is $m\min_i(c_i/(-\nu_i))$ for uptake of $m$ O₂
per event, using **only other gases with negative net coefficients**
$\nu_i$. For 16373, $k=5.20\times10^{-11}\times0.359$ in molecular
units and the loss frequency is $k[\mathrm{OH}]$ in consistent units.
C5HPALD1 alone limits extent. Keep O₂ strictly above this bound at
binding and throughout evolving runs. Maintained targets must stay
positive and have one owner. These checks cannot determine whether
oxygen is sufficiently abundant for the source approximation.

For the original 1,450 uptake channels, a second 8,700 runs at
310 K and 95 kPa used 150 and 80 nmol/m³ in
source reactant order where present. O₂ started at 400 nmol/m³ with
history targets of 500 and 200 nmol/m³ at 40% and 100% of the interval.
The largest component error divided by extent was below 4.91 × 10⁻¹¹
against analytical solutions. The largest relative mass or element
residual was below 3.68 × 10⁻¹⁶. Both matrices use adaptive RK23 with
`rtol=1e-10`, `atol=1e-22` and `max_step=max(1, duration_s)`.
These are isolated CPU tests with synthetic concentrations. They leave
atmospheric branching, competing reactions and device execution untested.

### Which reactions have a tested neighbor?

Every one of the **2,311 thermal conversions** advanced with at least
one other channel from its own configuration on CPU. The frozen study
covers **1,236 distinct pairs**. Both tables exclude supplemental runs.
Choosing two arbitrary entries still requires
a joint requirements check and a new binding. For example, CAMx CB6r5
reaction 3 and WACCM `NO_O3` can each describe ozone titration.
Adding both would count the same pathway twice.

The offline screen joins the [singleton results](#which-single-reactions-advance-on-cpu)
to catalog 1.0.0 by full ID, source ID and revision. It keeps the seven
explicit oxygen cases. The 17,342 denied entries and the two isolated
bindings for J and falloff cannot enter this thermal test.

| First applicable condition | Unordered pairs | Disposition |
| --- | ---: | --- |
| At least one entry outside the thermal set | 190,480,480 | Excluded |
| Thermal pair with a structural conflict | 319 | Flagged before binding |
| Other thermal pair spanning snapshots | 347,004 | Held for source review |
| Thermal pair within one snapshot | 2,321,882 | 1,236 advanced, 2,320,646 unintegrated |
| Total | 193,149,685 | Each pair of distinct IDs counted once |

For each channel, the screen intersects sets of IDs sharing species,
pathways, rate laws or source claims. It counts only later IDs. A second
pass over the same pair is unnecessary even if multiple warnings apply.
For example, 1,621 pairs across the whole catalog share a pathway across
snapshots and 5,041 mix SOAP schemes. Those counts can overlap.
Reviewed aliases share a column. A local name alone cannot establish
identity across snapshots. Identical IDs collapse in the lock, repeated
laws under different IDs need review, and distinct same-source parallel
laws keep separate extents. The tests compare grouped counts with
individual requirements reports on small released and synthetic sets.
As a separate check, stream the 2,669,205 thermal pairs from the
singleton references. Compare reactant orders and reconstructed products,
then look for the same locally declared name in different snapshots.
The two checks flag 201 and 209 pairs respectively, with 91 in common.

| Configuration | Entries | Thermal IDs | Candidate pairs | Pairs advanced |
| --- | ---: | ---: | ---: | ---: |
| CAMx | 234 | 6 | 15 | 8 |
| CMAQ | 531 | 4 | 6 | 4 |
| E3SM | 104 | 4 | 6 | 4 |
| MCM α-pinene | 881 | 95 | 4,465 | 63 |
| Complete MCM inventory | 16,698 | 2,153 | 2,316,628 | 1,107 |
| PMCAMx | 190 | 6 | 15 | 9 |
| SOAP, original | 71 | 0 | 0 | 0 |
| SOAP, alternative | 71 | 0 | 0 | 0 |
| WACCM | 583 | 39 | 741 | 37 |
| WRF-Chem | 292 | 4 | 6 | 4 |

The search favors a shared species. Only complete MCM 3322, 3929 and
10709 had no such thermal neighbor in their configuration. Each ran
beside a disjoint channel. Another three (1448, 1938 and 5510) had already
been paired with those isolated entries. In the frozen study, 2,305 IDs
advanced with a shared-species neighbor.

The graph uses the first applicable topology
after checking parallel laws. There were 2,319 two-way dependencies,
136,623 one-way chains, 969,096 pairs sharing a reactant, 135,700
sharing only products and 1,078,144 disjoint pairs. A dependency can
include a regenerated reactant.

#### How to reproduce the order checks

Use a source checkout and the singleton file above. Choose a fresh output
directory. Keep the six shards in order so the 16 held-out pairings run
last. A changed design, failed assembly or numerical mismatch stops the
replay. On Linux the following limits each stage to 120 seconds and
1,536 MiB of virtual memory. These are offline limits.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=.artifacts/networks
(
  ulimit -v 1572864
  timeout 120 python -Werror -m scripts.assess_catalog_networks \
    --singletons .artifacts/singletons/singletons.jsonl --output "$out"
  for i in 0 1 2 3 4 5
  do
    timeout 120 python -Werror -m scripts.assess_catalog_networks \
      --output "$out" --shard "$i"
  done
)
python -m pytest -Werror --no-cov scripts/tests/catalog_networks_test.py \
  particula/dynamics/chemistry/tests/catalog_network_test.py \
  -k 'not test_connected_alternatives and not test_shifted_subsets'
(
  ulimit -v 1572864
  timeout 60 python -Werror -m pytest -q -x --no-cov \
    scripts/tests/catalog_networks_test.py::test_connected_alternatives \
    scripts/tests/catalog_networks_test.py::test_shifted_subsets
)
```

Read `plan.json` for the ID lists, degrees, profile counts and shard
assignments. Seed 20261221 orders IDs by SHA-256. The design covers
all 85 observed combinations of configuration, source law class pair,
topology and oxygen policy. A greedy covering array selects the row
adding the most unseen factor pairs, breaking ties in generation order.
It includes closed, constant-reservoir and stepped-reservoir controls,
then fills any missing structural profiles. The 89 rows cover all 183
feasible pairs of factor levels across these five factors.

Shard 0 also exhausts the seven nonempty subsets of WACCM `NO_O3`,
`NO_HO2` and `OH_O3`. All 15 ordered selections ran with sorted and
reversed gas columns. Each array row also ran both selection orders
and both layouts. Shards 1–4 add 283 pairs each. These and shard 5
use both layouts and compare the lock with a reversed selection
containing a repeated ID. Every run binds the complete selection.
Reordering IDs leaves the physical process sequence unchanged.

Inspect `shard-*.jsonl` for each lock digest, inputs, references and
native ledger. The 0.25 m³ box starts at 298 K and 101,325 Pa with
10¹⁰ molecules/cm³ per reactant and inert N₂, and zero for product-only
gases. Run for one tenth of the shortest singleton duration. For open
controls, maintain the alphabetically first net reactant of any channel.
The stepped target doubles halfway through and holds its new value.
Separate the jump from the signed replacement needed to maintain the
target. Check both against the change in active material, excluding N₂.
Check cumulative exposure in mol s/m³ at both samples to 10⁻¹² relative.
For initial prescribed concentration C and duration T, expect CT/2 at
the midpoint, then CT for constant forcing or 3CT/2 for the step.
Only the prescribed species has an exposure entry. Closed boxes have none.

The independent DOP853 solution integrates extents scaled by each
initial molecular rate times duration, restarting at the midpoint
(relative tolerance 10⁻¹², absolute 10⁻¹⁵). It reconstructs gas amounts
by species ID from source stoichiometry. Native RK23 uses 10⁻¹⁰ relative,
10⁻³² mol/m³ absolute, steps no longer than one sixteenth of the duration
and at most 2,000 accepted plus rejected trials per half-duration.
Check the solver settings, interval boundaries and rate calls. Each
interval requires at least eight accepted steps.

The component error covers final concentrations, channel extents, signed
replacement and target jumps at each sample. Require agreement within
2 × 10⁻⁸ relative with zero absolute allowance. For net chemistry, sum
signed stoichiometric contributions separately. Bound the discrepancy by
the sum of their absolute values times 10⁻¹² for native extents or
2 × 10⁻⁸ for independent extents. This checks changes smaller than the
spacing between representable concentrations even when the gas appears
unchanged.

For each species, compare final minus initial concentration with the sum
of chemistry, replacement and target change. Allow 10⁻¹² times the sum
of the three absolute contributions plus one floating-point spacing at
each ledger endpoint. Use two spacings per endpoint for the independent
check against inputs and state to account for conversion through kg/m³.
Check mass and each element per m³ and per box to 10⁻¹² relative using
weights keyed by species.

All 1,244 cases passed in 2,682 runs (386, four groups of 566 and 32).
There were no skips or unexpected denials. The aligned observations
matched exactly across the tested orders. The smallest positive active
concentration was 8.65 × 10⁻²⁵ mol/m³. Maximum relative component error
was 1.90 × 10⁻¹² or less and maximum relative inventory residual was
below 3.2 × 10⁻¹⁶. A 12-run pilot took about 18–46 ms per integration
and check. The full screen and replay took about one minute on Linux
with Python 3.12.12, NumPy 2.3.4 and SciPy 1.16.2.

The final command above separately tested 17 closed CPU runs under a
60-second, 1,536 MiB cap with the same tolerances. Complete MCM 10
advanced once with each of 1448, 1938 and 5510, all sharing NO. For
each of the seven WACCM subsets, one selection order ran with sorted
columns and again with a cyclic shift one place left, including N₂.
This moves even the middle column of an odd-width layout. All three
pairs passed and all seven shifted results agreed by species ID.

Five adverse extensions of a WACCM pair failed binding in all six
orders as expected. They cover competing titration, isolated J and
falloff, unresolved RO₂ transfers and SOAP yields. The dry transfer
control rejects a competing CAS3 owner in either process order.
The filtered lamp distinguishes a stale frequency from one recomputed
after growth. Field light, interactive atmospheric feedback, closed SOAP
budgets and wet multisection transfer remain unverified.

The [nine CUDA fixtures](#how-many-closed-boxes-ran-together) reproduced
their primary and refined results on RTX 5060 `cuda:0` at engine revision
`18d907c`. Those limits apply only to the specified WACCM and synthetic
stiff controls. New layouts ran only on CPU. No full configuration
or larger custom mechanism was qualified or run on either backend.

### Source rate families

From the checkout, run
`python -m scripts.catalog_rate_families --output .artifacts/rates`
in a new destination. This offline screen checks release 1.0.0 against
the audit manifest. It reads each snapshot separately, preserving competing
mechanisms. In `rates.jsonl`, find the full ID, equation, expression,
line, revision, order evidence and review action. Match `snapshot` to
`snapshot.id` under `matrix.json` → `snapshots`. The row's `inputs` are
zero-based indices into that snapshot's input list with quantities, units,
basis and status. The snapshot includes the source URLs, hashes and owning
component. Null units require investigation. The separate `isolated`
report describes the only falloff binding checked here.

These overlapping counts are leads. For example, `third_body` marks
explicit M, CMC orders and kinetic dependence on air density in traced
operators or routines. A named constant can hide further density terms.
`falloff` includes candidate coefficient pairs and references.
`compound` includes unresolved expressions outside identified photolysis,
including pool and bin expressions. A zero means no match in this screen.
No expression text is evaluated.

| Snapshot | Falloff | Third body | Compound | Named | Heterogeneous | Routine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E3SM v3.0.0 | 8 | 13 | 7 | 0 | 0 | 2 |
| WACCM TSMLT1 405a3f2 | 31 | 37 | 35 | 0 | 30 | 53 |
| MCM 3.3.1 α-pinene | 48 | 3 | 201 | 368 | 0 | 0 |
| MCM 3.3.1 complete | 582 | 3 | 3461 | 6455 | 0 | 0 |
| WRF-Chem v4.6.1 | 17 | 33 | 36 | 0 | 0 | 31 |
| CMAQ 5.5 CRACMM2 | 11 | 22 | 36 | 0 | 11 | 0 |
| CAMx 7.20 CB6r5 | 19 | 29 | 57 | 0 | 0 | 0 |
| PMCAMx-SR 1.0 CB05 | 13 | 19 | 17 | 0 | 0 | 0 |
| SOAP SR-1.0 | 0 | 0 | 71 | 48 | 0 | 0 |
| SOAP SR-1.0a | 0 | 0 | 71 | 48 | 0 | 0 |

The two MOZART mechanisms list 30 five-field tuples and 55 empty host
rates. They have 42 paired fixed M listings (10 E3SM, 32 WACCM).
Both include `usr_SO2_OH`, where
[EAM](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/mozart/mo_usrrxt.F90#L683-L697)
and [CAM](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L844-L858)
already use M. The WRF routine column counts explicit calls such as
`TROEE`, `Keff` and `usr9`. Recover the KPP argument definitions,
including water and air concentrations for `usr9`. Check CMAQ reverse
references against forward rates and CAMx table references against the
separate CMC orders. See [input specifications](../../../guide/processes/gas-chemistry.md#interpret-input-specifications).

The inventory tags two traced TSMLT1 level adjustments as `adjusted`.
For each column `i` and time, compare the one-based model level `k`
with the [boundary index for that reaction](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_gas_phase_chemdr.F90#L351-L352).

- [Reaction 528](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/mo_setrxt.F90#L141)
  (`usr_NH4_strat_tau`) retains 6.34 × 10⁻⁸ s⁻¹ for `k <= troplevchem(i)`.
  CAM [passes the chemistry boundary](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_gas_phase_chemdr.F90#L770-L772)
  as `tropchemlev(i)` and [zeros the rate at larger indices](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L1397-L1407).
  NH4 and NHDEP remain unmapped and block export.
- [Reaction 583](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/mo_setrxt.F90#L159)
  (`ST80_25_tau`) has [zero loss for `k <= troplev(i)`](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_gas_phase_chemdr.F90#L899-L905)
  and retains 4.63 × 10⁻⁷ s⁻¹ for `k > troplev(i)`. Separately, CAM
  [resets the tracer volume mixing ratio](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_gas_phase_chemdr.F90#L555-L561)
  to 200 ppbv only when midpoint pressure `pmid < 8000 Pa`. At 8000 Pa
  this reset does not apply. ST80_25 remains unmapped and the
  [deck omits the product side](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/chem_mech.in#L1215).
  Both issues block export.

In WACCM the `review` field also records dependencies hidden by blank
expressions. These channels remain blocked. Use neutral temperature in K
and total air density M in molecules/cm³.

- [CO + OH branch b](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L723-L743)
  uses M inside a broadened pressure law alongside the separate
  `CO_OH_M` channel. [HNO₃ + OH](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L690-L697)
  adds a thermal term to an unbroadened saturating term.
  [Acetone + OH](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L834-L839)
  combines an exponential with a constant.
- The two `water_density` rows use gas-phase water in molecules/cm³.
  [TSMLT1 includes H₂O in the solution](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/chem_mech.in#L243-L250),
  so the [driver](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_gas_phase_chemdr.F90#L770-L796)
  supplies `h2ovmr` (mol/mol) for conversion with M. The fallback for
  mechanisms without solution H₂O reads invariant water density directly.
  [SO₃ hydration](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L641-L655)
  uses M only for this conversion and includes another water reactant in
  the deck. [HO₂ self-reaction](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L749-L762)
  also has a separate M-dependent term. The [heating routine](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L1414-L1470)
  uses neutral temperature and `h2ovmr*M` through level `kbot`.
- Each of six `reverse` rows links to its required `forward_id` before
  [density adjustment](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/pp_waccm_tsmlt_mam4/mo_adjrxt.F90#L25-L50).
  Five reference falloff tuples. [MPAN](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L769-L804)
  reads `usr_MCO3_NO2`, whose coefficient already divides by M. An
  absent forward index makes CAM write zero. The inventory retains the
  missing dependency.

For WACCM `usr_NO2_aer`, reproduce the missing inputs with a single ID
requirements report. The [CAM driver](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L884-L935)
passes aerosol surface and diameter arrays, gas diffusivity, molecular
speed and uptake probability to [hetrxtrate](https://github.com/ESCOMP/CAM/blob/405a3f21446439d8f952660f0300332d9b860279/src/chemistry/mozart/mo_usrrxt.F90#L1525-L1548).
The first-order loss in s⁻¹ is $\sum_i S_i/[d_i/(2D)+4/(v\gamma)]$
with surface density $S_i$ in cm²/cm³, diameter $d_i$ in cm,
diffusivity $D$ in cm²/s, speed $v$ in cm/s and uptake probability
$\gamma$. Supply one matched wet
aerosol state per mode and time, verify the switches and account for the
listed gain of one H and half an O per event. This interface and material
exchange remain unavailable in the gas box.

### MCM peroxy pools

Use the [peroxy diagnostic](../../../guide/processes/gas-chemistry.md#diagnose-an-mcm-peroxy-branch)
to compare instantaneous rates. In the offline inventory, the `pool` tag
counts affected IDs. Read `dependencies.ro2_pool` against the corresponding
snapshot's `RO2` list. The separate `ro2` report in `matrix.json` describes
the single supported diagnostic selection.

| MCM v3.3.1 configuration | KPP pool lines | Members | Pool rows | Rows with a listed atom imbalance |
| --- | --- | ---: | ---: | ---: |
| α-pinene, inorganic and generic | 374–391 | 68 | 125 | 125 |
| Complete | 5893–6241 | 1,228 | 2,525 | 2,522 |

All 125 subset equations and expressions have complete counterparts.
For example, subset 114 and complete 2741 have different revisions and
different pool inputs. Keep both variants separate. Complete 12775 mentions
the pool twice in one sum of terms. Complete 998 uses the named constant
`KRO2NO3` (line 77 of `constants_mcm.f90`) with no pool dependency.
In the complete pool rows, 23 reference `KCH3O2` (line 69), including
68–70 where the temperature dependence is implicit. Another 15 reference
`K298CH3O2` (line 66), a fixed value. The subset counts are three each.
These links identify inputs without evaluating source text.

The [York archive](https://mcm.york.ac.uk/MCM/about/archive) identifies
the September 2023 export. Compare its PC archive digests with the
snapshot files, including the species table and rate constants. Check
the following against the complete export before using another generation.

- KPP line 7245 and FACSIMILE line 2284 assign 60% of the collective
  rate to C66O. KPP 1001 and 1002 each take 20%. The Fortran export uses
  reaction **11215** for this branch. Lines 42329 and 70931 connect
  indices 4115 and 3739 to its coefficient on line 18511. The sum includes
  4115 once on line 6674. KPP includes the same slot on line 5914.
- Both KPP lists match their species tables' peroxy flags. All 1,228
  complete slots also match the FACSIMILE and Fortran sums. Only 1,219
  occur as reactants in pool rows. Retain the other nine in the sum.
  Shared InChIKeys, for example for CHOMOHCO3 and COHM2CO3, require
  identity review before combining inventories. Both KPP generators warn
  about absent structures for NA and SA. Membership here reproduces
  the exported lists without inferring additional chemistry.
- Species table lines 1542–1543 and KPP lines 456–457 give C₆H₁₁O₃
  for C66O and C₆H₁₁O₄ for C66O2. The listed products minus reactants
  give −1 O atom per extent. At reaction progress $r$ in molecules cm⁻³ s⁻¹,
  the oxygen tendency is $-r$ O atoms per cm³ per second.
  [Saunders et al. (2003), section 4.6.5](https://doi.org/10.5194/acp-3-161-2003)
  describe a collective approximation to self and cross reactions.
  Assigning a particular partner or adding half an O₂ would require
  independent transfer evidence. Even the three balanced listings
  (9885, 10239 and 10587) lack partner accounting.

For an independent arithmetic check, set C66O2, CH3O2 and C2H5O2 to
$(2,3,5)$ then $(2,7,5)$ in units of $10^8$ molecules cm⁻³. Explicitly
zero the other slots. Progress rises from 100800 to 141120 molecules
cm⁻³ s⁻¹. For each dynamic member $j$, the derivatives of coefficient
and progress are $b$ and $bx+k\,\mathbf{1}_{j=\mathrm{C66O2}}$.
For prescribed $P$, the derivatives with respect to $x$ are zero and
$k$, and those with respect to $P$ are $b$ and $bx$. These formulas
remain finite at zero. The tests compare decimal arithmetic to relative
tolerance $2\times10^{-15}$ with exact zeros and centered differences
at positive densities to $10^{-9}$. This checks the branch calculation
only. It supplies no integrated trajectory or atmospheric validation.

Follow [York's citation guidance](https://mcm.york.ac.uk/MCM/about/cite),
including [Jenkin et al. (1997)](https://doi.org/10.1016/S1352-2310(96)00105-7)
and Saunders et al. for non-aromatic schemes. Check
[York's reuse terms](https://www.york.ac.uk/about/legal-statements/)
and obtain permission before redistributing source material.

### Water-dependent HO2 loss

The [CPU box](../../../guide/processes/gas-chemistry.md#run-the-e3sm-ho2-self-reaction)
uses the **catalog 1.0.0** selection of `uci4`, `uci5` or both. It leaves
the generic export and reservoir audits unchanged. The EAM v3.0.0
[generated rates](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/mo_setrxt.F90#L87-L89)
are reactions 41 and 42. The [air-density multipliers](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/mo_adjrxt.F90#L47-L85)
apply one factor of M to both terms for mixing-ratio tendencies and one
extra factor to reaction 41 for the collider. The [water adjustment](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/mozart/llnl_O1D_to_2OH_adj.F90#L166-L173)
acts on both rates in the full mechanism. Isolating one term keeps that
adjustment. With T in K and M and water in molecules/cm³, define
F = 1 + 1.4 × 10⁻²¹ [H₂O] exp(2200/T). The effective coefficients in
cm³ molecule⁻¹ s⁻¹ are

- `uci4` gives 2.1 × 10⁻³³ exp(920/T) M F, with M = 10⁻⁶ P/(kᵦ T)
  for P in Pa and the host value kᵦ = 1.38065 × 10⁻²³ J/K.
- `uci5` gives 3.0 × 10⁻¹³ exp(460/T) F.

The [generated tendencies](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/mo_prod_loss.F90#L163-L175)
consume two HO₂ per H₂O₂ formed. Particula also tracks one evolving O₂
per event to close the oxygen budget. At constant conditions the HO₂
number density is $n_0/(1+2 k n_0 t)$ for the sum of the selected
coefficients. Each term contributes its share of k to the total extent.

Run `python -m pytest scripts/tests/catalog_ho2_self_test.py` to compare
individual and paired CPU RK23 trajectories with that solution and check
the channel budgets. The temperature and pressure limits are numerical
test bounds. The comparison does not establish atmospheric accuracy.

### E3SM forward association

In E3SM v3.0.0, [line 217](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/chem_mech.in#L217)
maps to [reaction 54](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/m_rxt_id.F90#L70).
The [preprocessor](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/chem_proc/src/cam_chempp/mozpp.main.f#L558-L567)
uses [element counts](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/chem_proc/src/cam_chempp/mozpp.mods.f#L149-L215)
for the unaliased solution species. The [generated table](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/mo_sim_dat.F90#L34-L53)
gives HO₂, NO₂ and HO₂NO₂ masses of 33.00620, 46.00554 and
79.01174 g/mol. The [tendencies](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/mo_prod_loss.F90#L164-L211)
consume one of each reactant per product, consistent with
[association channel 1a](https://doi.org/10.1021/acs.jpca.2c04601).
The box assigns H₁N₁O₄ only to this product in this selection. It uses
Particula's mass convention consistently for all three gases.

For temperature $T$ in K and total pressure $P$ in Pa, the
[host density](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/mozart/mo_setinv.F90#L95-L109)
is $M=10^{-6}P/(k_B T)$ molecules/cm³ with the
[host value](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/share/util/shr_const_mod.F90#L24)
$k_B=1.38065\times10^{-23}$ J/K. Water is part of total air. There is no
separate water enhancement or species-specific efficiency in this channel.
When using mixing ratios, the box still converts initial inventory with
Particula's SI gas constant. Use number densities for direct comparison.

[Generated limits](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/mo_setrxt.F90#L128-L148)
are $k_0=1.90\times10^{-31}(300/T)^{3.4}$ cm⁶ molecule⁻² s⁻¹ and
$k_\infty=4.00\times10^{-12}(300/T)^{0.3}$ cm³ molecule⁻¹ s⁻¹.
With $x=k_0M/k_\infty$, [mo_jpl](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/mozart/mo_jpl.F90#L33-L37)
returns $b=k_0\,0.6^{1/(1+\log_{10}^2 x)}/(1+x)$.
[mo_adjrxt](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/pp_chemuci_linozv3_mam5_vbs/mo_adjrxt.F90#L50-L97)
multiplies by invariant 1 (M) and again by air density for the
[mixing-ratio solver](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/mozart/mo_gas_phase_chemdr.F90#L985).
Thus the host tendency is $bM^2 x_{\rm NO_2}x_{\rm HO_2}$ for mole
fractions. In number densities the coefficient is $bM$. Multiply that
by $10^{-6}N_A$ for m³ mol⁻¹ s⁻¹. The [reverse adjustment](https://github.com/E3SM-Project/E3SM/blob/v3.0.0/components/eam/src/chemistry/mozart/llnl_O1D_to_2OH_adj.F90#L183-L190)
reads the forward rate and writes only `uci7` for this pair.

Run `python -m pytest -qs scripts/tests/catalog_rate_families_test.py`.
At 220, 270, 300 and 320 K, compare 100 Pa, $x=1$, 100000 Pa and
10⁷ Pa. These are numerical stress tests. A 50-digit decimal calculation
in cgs and mole fractions gives the reference. The maximum relative
difference across limits, density, reduced pressure, broadening, both
effective coefficients and unequal-dose progress was below 5 × 10⁻¹⁶
on Linux with Python 3.12. The concentration Jacobian at fixed T and P,
including zero HO₂, also met the 3 × 10⁻¹⁴ relative bound with zero
absolute tolerance. A separate sign check uses reaction 46, where
$\exp(270/T)$ means negative activation energy.

For the [equal-dose box](../../../guide/processes/gas-chemistry.md#check-e3sm-peroxynitric-acid-formation)
the two reactants follow $c_0/(1+bMc_0t)$ in molecules/cm³ and product
equals the loss. At 10, 50 and 100 s the largest absolute error over all
species and conditions was below 1.37 × 10⁻²⁰ mol/m³. CPU RK23 used
relative tolerance 10⁻¹⁰ and absolute tolerance 10⁻²⁴ mol/m³.
Each concentration met the independent comparison limits of 3 × 10⁻⁸
relative and 10⁻²⁴ mol/m³ absolute. Agreement checks the implementation
of the pinned equations. No host execution, CUDA comparison or atmospheric
validation was performed for this law.

#### Can falloff or the peroxy diagnostic run on CUDA?

**Use CPU integration for the isolated E3SM association.** On Linux at
`a67af95bd53` (Python 3.12.12, Warp 1.11.1, RTX 5060, driver 620.85.02),
the native adapter rejected a fresh `HO2NO2f` request during planning.
After 10 s of CPU chemistry, the stored gas budget caused rejection at
state preflight. We synchronized `cuda:0` before and after each
`prepare` call and verified that state and clock stayed unchanged. Neither request reached upload.
There is no device trajectory, restart or graph comparison. The gas
kinetics adapter would need to evaluate the pressure law with total air
once and preserve accepted extents and the budget clock across restart.

To reproduce the CPU comparison, use 300 K and total pressures of 100 Pa,
$k_0 M/k_\infty=1$ (about 87,199 Pa) and 10⁷ Pa. In separate 0.25 and
3 m³ boxes start NO₂, HO₂ and HO₂NO₂ at $(10^9,10^9,0)$ or
$(2\times10^9,3\times10^8,5\times10^7)$ molecules cm⁻³. For unequal
reactant doses $A_0>B_0$, their difference stays constant and their ratio
$B/A$ follows $(B_0/A_0)\exp[-(A_0-B_0)bMt]$.
The common loss gives the cumulative extent and the gain over the
initial product.

At 10, 50 and 100 s, the largest absolute error across the three gases
and extent was below $1.13\times10^{-20}$ mol/m³ with the RK23 tolerances
above. Tightening both tolerances by 100 and reducing the maximum step
from 1 to 0.5 s brought it below $1.14\times10^{-22}$ mol/m³. Nitrogen,
hydrogen, oxygen and mass closed within $2\times10^{-13}$ of their initial
inventories per m³ and per box, with zero external exchange. A CPU disk
restart at 50 s reproduced the uninterrupted final state, clock and
budget exactly at the same stops.

**Complete MCM 1000 remains a host diagnostic.** Even with all 1,228
inputs, `diagnose_c66o2` returns instantaneous quantities only. An arithmetic
stress test sets C66O2 to $2^{53}$ and each other member to 0.125
molecules cm⁻³. Summing the small contributions first or last gave
the same rounded decimal total. Separately, a prescribed total of $2^{53}$
failed for $2^{53}+1$ reactant molecules cm⁻³ despite identical
floating-point representations. At the first
[three-member control](#mcm-peroxy-pools), the listed oxygen tendency
is −100,800 atoms cm⁻³ s⁻¹. York's Fortran reaction 11215 debits only C66O2 and
credits only C66O. The pool supplies no partner debit or oxygen transfer.
Native export and box binding remain blocked. Catalog maintainers need
independent evidence for balanced partner products and signed exchanges
before integration. A device diagnostic would separately require a
pool reduction and derivative checks on CUDA.

Run both tests with Warp and a working `cuda:0`. A skipped device test
leaves the rejection boundary unverified.

```bash
python -m pytest -Werror -ra scripts/tests/catalog_rate_families_test.py \
    scripts/tests/catalog_ro2_test.py
```

### Unit evidence for CAMx and PMCAMx imports

Both model readers select one unit system for the entire gas rate deck.
For CAMx 7.20, `readchm.f` counts rows of absolute type 2 or 3. A first
parameter above 1 counts toward ppm, and a value at or below 1 counts toward
molecular units. The archived PMCAMx-SR reader applies the same comparison
to positive types 2 and 3. Both select ppm only when it has more votes, choose
molecular on a nonempty tie, and report failure when there are no votes.
This reconstructs the host's interpretation. The physical provenance of an
unlabelled local or reduced deck can still be ambiguous.
[CAMx 7.20 reader](https://github.com/wcd940816/camx7.2modified/blob/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CAMx/readchm.f#L1306-L1346) ·
[PMCAMx-SR archive, `PMCAMx-SR-CB05/readchm.f`, lines 1047–1096](https://doi.org/10.5281/zenodo.4071362)

| Exact input pinned in the catalog | Molecular / ppm votes | Independent check for NO + O₃ at 298 K |
| --- | ---: | --- |
| EPA CAMx 7.20 CB6r5_CF2E | 96 / 3 | Row 3 gives 1.887 × 10⁻¹⁴ cm³ molecule⁻¹ s⁻¹ from the IUPAC expression reported by Silvern et al. |
| PMCAMx-SR v1.0 CB05 | 73 / 2 | The header explicitly declares molecular units. Row 3 gives 1.955 × 10⁻¹⁴ cm³ molecule⁻¹ s⁻¹ from the JPL expression reported in the same study. |

For reaction order *n*, the molecular system uses
(cm³ molecule⁻¹)ⁿ⁻¹ s⁻¹ and the mixing-ratio system uses ppm¹⁻ⁿ min⁻¹.
For type 3, the source activation parameter and reference temperature are in
kelvin. The host builds an internal table in ppm¹⁻ⁿ h⁻¹. Its conversion uses
order and temperature/pressure scaling, with a reference state of 298 K and
1013 mb. The catalog retains the original input parameters. Its native
compiler accepts verified molecular inputs and reports an explicit conversion
requirement for declared ppm inputs. The literature comparison checks one
channel independently of the deck-level evidence.
[CAMx 7.20 guide, §3.1, Table 3-3b](https://www.camx.com/Files/CAMxUsersGuide_v7.20.pdf) ·
[CAMx rate-table implementation](https://github.com/wcd940816/camx7.2modified/blob/dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CAMx/exptbl.f#L53-L115) ·
[Silvern et al. (2018)](https://doi.org/10.1029/2018GL077728)

The PMCAMx-SR aerosol module has its own unit contract. In both archived
`SOAP/soachem.f` files, the precursor prefactor is cm³ molecule⁻¹ s⁻¹ and
the exponential parameter is in kelvin. The module uses pressure (mb) and
temperature (K) to convert the precursor rate to ppm⁻¹ h⁻¹ before multiplying
by oxidant mixing ratio (ppm) and integrating in hours. It labels the raw
low/high-NOₓ yields ppm/ppm and applies density scaling during production.
The aging rate argument has units ppm⁻¹ h⁻¹ at the call site, as follows
from its product with OH in ppm and elapsed time in hours. Records from the
two verified files expose these distinctions.
[PMCAMx-SR base and alternative sources](https://doi.org/10.5281/zenodo.4071362) ·
[Model and VBS study](https://gmd.copernicus.org/articles/14/2041/2021/)

### PMCAMx-SR organic gas diagnostics

The [worked boxes](../../examples/custom-processes/soap_yields.py) test
the gas calculation at the entrance to SOAP. The upstream gas solve,
transport and atmospheric performance remain untested. A separate
[one-bin comparison](#follow-cas3-into-aas3) checks bulk partitioning.
The [input guide](../../../guide/processes/gas-chemistry.md#inspect-organic-gas-production)
describes the offline matrix and all call arguments.

#### Identify the active source

Use Theodoritsi, Ciarelli and Pandis'
[versioned deposit](https://doi.org/10.5281/zenodo.4071362). The record
states CC BY 4.0. Both source trees also include the ENVIRON CAMx
`LICENSE` covering use, public availability of derivatives at zero cost
and transmission of the agreement with redistributed software. Consult
both before reuse. This comparison uses the existing converted tables
and cites the routines by location.

Verify the SHA-256 values in
[the source recipes](https://github.com/uncscode/particula/blob/78343734a153ed3f97719a0c507038865d8cd47f/particula/dynamics/chemistry/catalog/sources.json#L139-L199).
The base tar contains `PMCAMx-SR-CB05/` directly. Unpack the additional
`PMCAMx-SR-CB05.tar` and `runfiles.tar` for v1.0a. Both top-level
`CAMx4.chemparam.7.CB5` files match the `pmcamx` digest
`d0a18f9beff7538e20238220e7f57dbc3a49e7ceb134001db6d49b6b4cd1fec9`.
The base and alternative `SOAP/soachem.f` hashes start with
`44562cee761c` and `e169b11c01b1`, respectively.

The archived `runfiles/CAMx_daily` scripts select CMC, chemistry on,
the top-level deck and LADCO executable (base lines 177–211, alternative
178–212). The bundled input paths refer to external directories, so this
establishes a configuration, not a historical run. Ignore older decks
under the code and July directories and the mechanism-5 `CAMx.in`.
The Makefile links CB5 EBI and `SOAP/soachem.o` (301–308, 416–419).
`soachem1.f` and `soachem2.f` do not set the law. Choose LADCO explicitly
when rebuilding. Its `Inc/camx.prm.ladco` matches the archived include
link, while the Makefile defaults to OTAG.

The mechanism-7 deck has 103 gases, 67 aerosol entries and 190 reactions.
`readchm.f` 642–673, 902–919 and 1053–1096 check counts, map names
and load rates by position. Check all 190 numbers in order. Every gas
bin maps through `Inc/chmstry.com` 491–513 to the selected deck.
`chemdriv.f` 235–253 skips covered cells and divides gas µmol/m³ by
`44.9 (273/T) (P/1013)` to obtain ppm (`chmdat.f` 35). The CMC,
mechanism-7 branch (428, 707, 746–880) calls SOAP even between aerosol
updates. The chemistry interval is dt in seconds divided by 3600 (168).
Only the 58 gas bins return from SOAP (905–969). The separate
`laero_upd` switch gates `fullaero` later (1022–1027).

#### Reconstruct the source terms

1. **Oxidants and precursors.** Despite the name `avgox`, lines 771–789
   use the returned radical and gas arrays. `CMC/CB5/ebisolv.f` 403–413
   computes separate midpoint fields, while 472–477 returns floored final
   concentrations. O and OH have a 10⁻²⁵ ppm floor (`chmdat.f` 26),
   O₃ and NO₃ have 10⁻⁹ and 10⁻¹² ppm floors (deck lines 18 and 20).
   Use returned gases including their own floors, e.g. PAR at 10⁻⁴ ppm.
   The diagnostic takes arguments directly at the call boundary.
2. **Regime.** With integrated reaction rate analysis off, use the last
   rates at the solver iterate `yh` (`ebisolv.f` 253–254, 385–447,
   `ebirxn7.f` 106–122). The three NO reactions of XO2, XO2N and MEO2
   give H = R54 + R55 + R68. The high fraction B is H divided by
   H + R56 + R58 + R57 + R59 + R60 + R69 + R70
   (`chemdriv.f` 791–795). Count each flux once, even self-reactions.
   The host has no zero-denominator guard. Reject that case and totals
   outside positive normal single precision. The IRR call at line 435
   passes an extra rate argument relative to `ebirxn7.f` line 1.
   Its behavior is outside this comparison.
3. **Competing reactions.** Use the data arrays in `SOAP/soachem.f`
   132–253, including `mox`, `idox` and `idrxn`, over header examples.
   Lines 255–329 use k = A exp(−E/T) in cm³ molecule⁻¹ s⁻¹, E in K.
   Multiply by 2.608 × 10¹⁴ (100 P/T) for ppm⁻¹ h⁻¹ with P in mb.
   Each frequency f is this coefficient times its oxidant in ppm.
   For each precursor slot with total frequency F > 0, the temporary loss
   is D = C [1 − exp(−F Δt)]. Skip D below 10⁻¹² ppm. Each channel
   contributes D (f/F) × 1.4 × [(1 − B) L + B Hᵧ] to each indexed gas
   bin. L and Hᵧ are the low and high ppm/ppm yields. The organic density
   adjustment from 1 to 1.4 g/cm³ is applied once. SOAP13 and SOAP16
   contribute to F even though all four yields vanish.
4. **Gas ownership.** The parallel CB05 reactions for SOAP1–20 are
   115, 134, 131, 141, 119–122, 127–130, 144–147 and 153–156, in order
   (`ebirxn7.f` 167–208). SOAP does not consume their integrated
   extents. PAR also has signed production terms in `ebirate7.f` 272–280.
   For SOAP21–23, deck SQT exists but the assignment at line 788 is
   commented out. Line 789 loads TERP again into slot nine. This gives
   two independent temporary pools from one gas. Neither temporary loss
   nor oxidant consumption is written back.

#### Age the gas inventory once

For each scheme, 23 precursor rows and 48 gain rows cover 71 distinct
IDs. Each aging loss uses the inventory **after** production and **before**
any aging gain. Multiply that inventory by 1 − exp(−k OH Δt).
`soachem.f` 344–417 disables losses at CG1, 6, 11, 19, 27, 34, 43 and
50. The other 50 positions include two losses without a destination.

| SOACHEM gas slots | Aging source → destination | Count | Effective host rule |
| --- | --- | ---: | --- |
| 1–5 CAS | 2–5 → preceding bin | 4 | Row 179, factor 1.075 |
| 6–10 CBS | 7–10 → preceding bin | 4 | Row 174 is zero, despite factor 1.075 |
| 11–18 CNS | 12–18 → preceding bin | 7 | Row 158, factor 1.075 |
| 19–26 CNSB | 20–26 → preceding bin | 7 | Row 158, factor 1.075 or 1.000 |
| 27–34 CPO and 35–42 COO | 28–33 → 35–40 and 36–42 → 35–41 | 13 | Row 158, factor 1.075 |
| 43–50 CPOB and 51–58 COOB | 44–49 → 51–56 and 52–58 → 51–57 | 13 | Row 158, factor 1.075 or 1.000 |

The first factor is the base value. The alternative changes only the
CNSB and COOB gains (lines 391 and 415). CG35 and CG51 lose gas even
though no gain points back to either loss. Track that loss separately.
The net change across bins in ppm equals external first-generation
production plus aging gains in excess of paired losses minus these two
unpaired losses. This balance cannot establish atom or mass conservation.

The driver selects 179, 174 and 158 (lines 767–769), even though
`ebirxn7.f` stops at 156. These are table coefficients, not EBI progress
rates. In both top-level decks their type-1, order-2 molecular values are
10⁻¹¹, zero and 4 × 10⁻¹¹ respectively (lines 367, 362 and 346).
None is a photolysis override. `exptbl.f` 53–90 multiplies by
3600 × 2.462 × 10¹³ × (298/T) × (P/1013) at table nodes.
`ktherm.f` 36–72 interpolates those values. Pressure dependence here
is linear. Interpolate 1/T on LADCO's 2.4 K steps beginning at 102.4 K,
extending the first segment down toward 100 K. Do not apply the precursor
conversion again.

#### Check the isolated routine and the material gap

For an independent CPU comparison, compile each archived `soachem.f`
with `Inc/soap.com`, extended fixed lines (132 columns) and default
four-byte real. Use `exptbl.f` and `ktherm.f` with the LADCO include
and only the three type-1 rows enabled. GNU Fortran 16.2 rejected the
inconsistent `arren` return types at lines 53 and 140. Compiling lines
1–134 separately from the remaining function preserves the source and
avoids calling that function for these rows. Do not infer correctness of
other rate types. Supply four oxidants, nine precursor slots and 58 bins.

At 298 K, 1013 mb and 1 h, set all ten fluxes to 1 ppm/h, PAR and
CG20 to 1 ppm each, OH to 10⁻⁷ ppm and everything else to zero. B = 0.3
gives CAS3 raw yield 0.00391 between 0.0046 and 0.0023, or 0.005474
after scaling. The isolated routines returned CAS2 and CAS3 at
3.571365596 × 10⁻⁶ and 3.584590741 × 10⁻⁵ ppm, respectively.
CG20 ended at 0.7015004158 ppm and CG19 at 0.3208870590 or
0.2984995842 ppm. Run `pytest scripts/tests/catalog_soap_test.py` to
compare these values and the independent competition and balance checks.
The diagnostic checks temperature and pressure against the strict
`ktherm.f` limits (36–49) after rounding to single precision. It also
checks the denominator with each flux and each addition rounded to single
precision in the order above. These checks leave the Python float inputs
unchanged for the rate and branching calculations. The diagnostic rounds
the remaining exponential to single precision before subtraction to
preserve weak-exposure cancellation. Expect rounding differences near
the loss cutoff.

The [model study, section 2](https://doi.org/10.5194/gmd-14-2041-2021)
attributes base growth to added oxygen. The SOAP call supplies no matching
reservoir debit. Before using gas mass, reconcile the property arrays.
`Inc/dynamic.inc` 139–203 and `fullaero.f` 517–574 order the families as
CPO, COO, CPOB, COOB, CBS, CAS, CNS, CNSB. `SOAP/soapdat.f` 34–47
initializes `mwsoap`. Saturation concentrations begin at line 48. The mass
table assigns 150 g/mol to CAS, 180 to CBS and 250 to the other base gases.
For alternative CNSB2 → CNSB1 it gives 144 → 149 g/mol even at unit
mixing-ratio gain. Yet `AER/block.f` 61–76 retains 250 for both gases
in both schemes, and `AER/eqparto.f` 38–61 converts with that array.
Keep both conventions distinct. A particle calculation still needs an
explicit species map and material budget, volatility and temperature
dependence, absorbing material, transfer law and coupling time. No
particle yield, growth or radiation feedback follows from this comparison.

### Follow CAS3 into AAS3

The [CPU example](../../examples/coupled-populations/radiation/soap_transfer.py)
asks how much of **one** imported gas remains above a dry organic seed.
Both archived versions give the same answer in these boxes. A separate
lamp experiment shows how the resulting particle composition and size
can affect a subsequent gas reaction.

#### Match the two configurations

Use the [deposit and terms above](#identify-the-active-source). SHA-256
prefixes below distinguish the files in the two verified archives.
All routine paths are relative to `PMCAMx-SR-CB05/`. The Makefile links
`SOAP/soapdat.f`, `soap.f`, `spfcn.f`, `AER/block.f`, `eqpart.f` and
`eqparto.f` (416–419, 435, 446–447). The lookup and alternate versions
of the routines are outside this path.

| Input or decision | v1.0, pmcamx-soap | v1.0a, pmcamx-soap-alt |
| --- | --- | --- |
| Tar SHA-256 prefix | `2fb6d35f0a57` | `ff5d5dd0eb41` |
| SOAP/soapdat.f | `25805ec7694b` | `5426d83951b4` |
| SOAP/soap.f and AER/eqparto.f | `11d9060a3bfb`, `d146772db81d` | Same |
| AER/block.f and fullaero.f | `a896eef677fa`, `848d19280774` | Same |
| PAR yield and CAS4 → CAS3 → CAS2 | Supplied post-CB05 diagnostic, B = 0.3, gains ×1.075 | Same |
| CAS3 gas, AAS3 material, POC seed | 150, 150, 220 g/mol | Same |
| CNSB2 → CNSB1 | 250 → 250 g/mol, ×1.075 with no oxygen debit | 144 → 149 in SOAP, 250 → 250 in AER, ×1 |
| Native export | All 71 denied | All 71 denied |
| Qualified comparison | Isolated CAS3 bulk equilibrium | Same |
| Coupled run | Synthetic lamp only | Same CAS3 import, shared lamp calculation |

The mechanism-7 deck requests ten sections and a nominal 15 min aerosol
interval (lines 5–6). `aeroset.f` 43–74 selects EQUI and OVSR, enables
aerosols, aqueous chemistry and gas chemistry, and adjusts that interval
to hit output boundaries. `chemdriv.f` 168–186 and 1022–1027 accumulate
chemistry intervals and gate the aerosol call. In a dry cell,
`fullaero.f` 110–154, 411–429 and 583–602 select mode 2.
`AER/aerchem.f` 85–100 sends all sections to `eqpart`, which calls
`eqparto` after water and wet diameter updates (84–86). After an OVSR
aqueous call, mode 1 reaches `eqparto` directly. The old `lsoap` check
at `fullaero.f` 507–508 is commented out. Neither the hybrid nor the
dynamic organic pressure routine sets this equilibrium.

Trace the indices before moving mass. The deck names gas 85 CAS3, aerosol
40 AAS3 and aerosol 59 POC (100, 159, 178). `chemdriv.f` 799 and 908
use CG3. `Inc/chmstry.com` 506 and 648–651 and `aeroset.f` 181, 243 and
263 connect CAS3, the ten AAS3 sections and the POC seed to the driver.
`fullaero.f` 476, 503, 556, 648, 676 and 720 read and return those lanes.
In `Inc/dynamic.inc` 31–34, 78, 100, 139 and 183 the organic offset is
40, so gas index 44 and material index 46 refer to the same pair. The
seed is material 65. `AER/block.f` 44–76 supplies both mass arrays.
Deck densities of 1.5 and 1.0 g/cm³ become 1500 and 1000 kg/m³ for the
example (`readchm.f` 854–867 and `Inc/chmstry.com` 806). These differ
from the gas yield multiplier 1.4. The host's dry section moment uses
mass divided by diameter cubed (`AER/aerchem.f` 49–57). It does not
establish the example's particle counts.

#### Reproduce the host endpoint

1. Use the isolated SOACHEM procedure above at 300 K, 1013.25 mb and
   1 h. Supply PAR = 1 ppm, OH = 10⁻⁷ ppm, each flux = 1 ppm/h, and
   CAS4, COO1 and COOB1 each at 0.001 ppm. Zero the other inputs. Both
   hosts return CAS3 = 0.000126257044 ppm. Retain just this bin.
2. Compile the two AER files `block.f` and `eqparto.f` with the three
   linked SOAP partition files and their original includes (GNU Fortran
   16.2, default real, `-std=legacy -ffixed-line-length-132 -O0
   -fcheck=bounds -ffpe-trap=invalid,zero,overflow`). Supply a diagnostic
   `get_param` returning unit 6 and cell indices 1 and a fatal `camxerr`.
   Set `nsecx2=nsec=10`, temperature 300 K, pressure 1 atm, time zero.
   Use one occupied test section (first slot, diameter 0.2 µm, dry
   moment as above) with 10 µg/m³ POC. Set other moments and all other
   aerosol masses to zero. Use positive placeholder diameters of 0.2 µm
   throughout. Set the other 57 organic gases to 10⁻¹² ppm to avoid a
   zero weight sum for empty species. They fall below the solution cutoff.
3. Load the test gas in ppm at `naer+44` and coating in µg/m³ at 46.
   Call `eqparto` once and read those same entries. For gas, multiply
   ppm by 101325 × 150 / (8.3144 × 300) for µg/m³. This follows
   `fullaero.f` 113–115 and `AER/eqparto.f` 38–63 with `lppm=false`
   inside SOAP. It differs slightly from the driver conversion back to
   transported gas. Do not apply both. The isolated comparison ends
   before diameter changes, redistribution, floors and transport.

`Inc/soap.com` 18–22 enables pre-existing organics. In both versions
`SOAP/soapdat.f` 48–97 sets C* = 10 µg/m³ at 300 K, ΔH = 30000 J/mol,
solution group 1 and `lae3=false`. The J/mol interpretation follows
the active exponent with R = 8.314, despite the kJ/mol include comment.
`SOAP/soap.f` 159–181 uses
$C^*(T) = 10 (300/T) \exp[(30000/8.314)(1/300 - 1/T)]$ in µg/m³.
Lines 241–279 and 337–347 select the single-solute solution above
10⁻⁶ µg/m³ and seed threshold 1.01 × 10⁻⁹ µg/m³. For AAS3 mass A and
seed S in µg/m³, gas $G = C^*(T) (A/150)/(A/150 + S/220)$ and $G + A$
is fixed. Multiple solutes would require the shared mole balance in
`SOAP/spfcn.f` 22–27. `AER/eqparto.f` 65–165 distributes the bulk
change using section moments, diameters, accommodation and deviations
from surface equilibrium. Only one section has weight in these tests.

| Initial gas / coating (µg/m³) | Isolated host gas / coating (both versions) | Native CPU gas / coating after 10,800 s |
| --- | --- | --- |
| 20 / 0 | 6.62373447 / 13.37626553 | 6.62373440 / 13.37626560 |
| 0 / 20 | 6.62373447 / 13.37626553 | 6.62373440 / 13.37626560 |
| Imported CAS3 / 0 | 0.44888544 / 0.32044217 | 0.44888526 / 0.32044232 |

The comparison allows 0.000002 µg/m³ per phase for single-precision
rounding. The transient is a separate
[kinetic model](../../../theory/dynamics/condensation-equations.md#condensation-isothermal).
It uses the initial diffusivity and accommodation entries from
`AER/block.f` 82–85 as sensitivity inputs. With the vapor path $3D/\bar c$,
10 s steps from the vapor start leave 6.62554 µg/m³ in the gas after
one hour. Extending the calculation to three hours brings both starts
within the same comparison tolerance. This duration and step size are
independent of the host's aerosol clock.
The dry native radius increases from 106.078 to 131.194 nm for the
20 µg/m³ vapor start. The final AAS3 mass fraction is 0.57222.

#### Separate external terms from feedback

The 58-gas diagnostic gives 0.237138 µg/m³ of first-generation CAS3,
0.552180 from CAS4 aging and a 0.019990 loss to CAS2. The resulting
0.769328 µg/m³ is the only import. Across all bins the additional
aging gain is 6.568387 × 10⁻⁶ ppm. The two unmatched sinks each remove
0.0002969002 ppm. The conditional gas totals use AER's 250 g/mol for
both sinks. Alternative SOAP assigns 194 to COOB1, so only the ppm
loss is unambiguous there. No sink supplies coating. No elemental
closure follows from the gas conversion.

In the lamp calculation X, imported CAS3 and coating share a conserved
manufactured mass of 20.769328 µg/m³ in addition to the inert seed.
The dry composition sets a Lorentz–Lorenz mixture for spherical Mie
optics. Each optical interval uses the current direct beam through a
homogeneous copy of the aerosol, with no gas attenuation or diffuse light
in the reaction cell. The optical path adds no inventory. Use the
[branch integral](../../../guide/processes/gas-chemistry.md#calculate-a-synthetic-branch-frequency)
with the invented cross sections and yields, once per band. Gas chemistry
uses the resulting constant rate over that interval. The final J is a
diagnostic. A native gas budget records chemical conversion and exchange
separately within each interval. Compare X with its initial value times
exp(−Σ J Δt) using the left endpoints.

| Light update (s) | Chemistry then transfer (s) | X at 600 s (µg/m³) | Coating at 600 s (µg/m³) |
| ---: | ---: | ---: | ---: |
| 60 | 5 | 6.22724 | 4.72418 |
| 30 | 5 | 6.23725 | 4.72058 |
| 15 | 5 | 6.24232 | 4.71868 |
| 15 | 2.5 | 6.24116 | 4.69867 |
| 15 | 1.25 | 6.24058 | 4.68867 |

At 30 s and 5 s, freezing the initial seeded light gives 4.76540 µg/m³
of coating. Updating light reduces that by 0.04482 µg/m³, more than
the changes on either refinement. The corresponding transparent and
double-depth controls give 5.0444 and 4.4126 µg/m³. Run
`pytest examples_tests/soap_transfer_test.py scripts/tests/catalog_soap_test.py`
to check each phase, the two volume scales, empty and disabled controls,
mapping failure and rollback, beam attenuation and both refinements.

| Remaining gap | Decision and next experiment |
| --- | --- |
| Full gas yield and material supply | Keep the catalog selections diagnostic. Compare synchronized CB05 rates, precursor and oxidant debits, added oxygen and missing products with an instrumented cell. Resolve the alternative mass tables before extending the map. |
| Multiple materials and sizes | Restrict exchange to CAS3 at 300 K. Compare two active sections with observed counts, water, component densities, temperature-dependent volatility and activity against the actual redistribution and diameter routines. |
| Atmospheric feedback | The lamp establishes a synthetic return path only. Measure component indices and compare a full angular actinic spectrum or independent branch J at each update. Couple that to a qualified precursor mechanism and repeat both refinements against simultaneous gas, composition and size measurements. |

## Warp compatibility

The ROS3 back substitution uses an explicit read, divide and store for its
three-dimensional work array. Warp 1.19.0 rejected the earlier in-place
division during kernel compilation. All 32 chemistry and chamber tests
passed with Warp 1.11.1 and again with 1.19.0 on the RTX 5060 host,
including the Warp CPU and CUDA cases.

The sparse resident update at revision `b90bab07a9` reproduced all four
Robertson refinement rows and both chamber errors reported above.
[Stiff ensemble timing and workspace](resolved-chemistry.md#worked-chamber-and-full-workload-cost)

## Reproduce

From the checked-out repository in a CUDA-capable environment:

```bash
python -m pytest particula/dynamics/chemistry/tests examples_tests/native_gas_chemistry_test.py -q -Werror --no-cov
python -m scripts.assess_gas_chemistry
python scripts/docs_examples.py refresh native-gas-chemistry
```

The assessment prints the component errors and work counts. CUDA
qualification requires an actual device; check the device selection and
pytest skip summary. The pulse example saves its figure and numerical data.
