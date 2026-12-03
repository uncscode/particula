# Particle exposure, removal and dispersion between EAMxx exchanges

A particle can arrive at the correct position with the wrong mass, and a model can reproduce single-particle displacement while spreading nearby particles too far apart. The tests below measure both effects. The live case used the CPU EAMxx CASS doubly periodic fixture on a 50 km square with 10 × 10 columns, 72 levels, 1,408 weighted particles, SHOC vertical mixing with seed 11, and 61 exchanges at 100 s intervals. The release to final exchange covers 100 minutes. EAMxx transported vapor and received CCN and optics every exchange. The additional mechanisms were exercised as separate numerical experiments.

## 1. Vapor exposure and donor cells

A particle moved through five layers in 200 s. The analytic residence times were 34, 50, 36, 32 and 48 s. The second layer held the largest vapor reservoir. Each occupied layer lost vapor by first-order uptake at 0.012 s⁻¹. We compared the loss in each layer and the weighted particle gain against the exact finite-reservoir solution.

| Exchange interval | Growth bias using the destination cell | Relative L1 error in donor-cell losses |
| ---: | ---: | ---: |
| 100 s | −90.54% | 98.00% |
| 50 s | −1.74% | 2.79% |
| 25 s | −0.42% | 1.02% |

Splitting the same path at layer faces recovered growth and all five donor losses to floating-point precision at each interval. All six runs conserved total transferred material. The live split still applies uptake at the destination. The next implementation should accumulate residence by donor cell during trajectory integration, combine competing particles’ exposure before exhausting a finite reservoir, and return one conservative debit per donor. Moving interfaces, stochastic vertical paths and simultaneous particles sharing vapor need independent tests before enabling this in the live callback.

## 2. Cloud encounters and feedback to P3

In a 1 km periodic domain, particles crossed a 150 m supersaturated strip at 4 m/s. At 290 K, κ = 0.3 and 0.1% supersaturation, the 150 nm dry-radius seeds met the equilibrium activation threshold and the 30 nm seeds did not. Every eligible seed spent 37.5 s in the cloud. With evenly spaced release positions, 50 s endpoint sampling missed 256 of 1,024 eligible seeds even though its total of 38,400 eligible particle-seconds was exact. Randomizing the initial position once within each equal-width stratum missed 257. At 25 and 10 s, midpoint-stratified releases detected every encounter, but the per-particle RMS time errors were still 12.50 and 4.33 s. The prescribed strip measures threshold eligibility and encounter duration under instantaneous equilibrium.

In the live broken-cloud case we reconstructed CCN per kg dry air by summing the eligible particles’ number weights in each cell. The result matched the EAMxx history at all 61 exchanges to its output precision. A companion run kept the same optical calculation and suppressed only prescribed CCN. The first recorded P3 droplet-number difference occurred 200 s after release. The largest cellwise absolute differences over the run were **2.59 million droplets/kg** and **1.07 × 10⁻⁵ kg/kg cloud liquid**. Later differences include atmospheric feedback.

The atmosphere supplied a liquid-cloud fraction. Two diagnostic constructions placed that area on opposite sides of each cell. At 100 s sampling, 7.57% and 8.29% of represented particles encountered cloud, respectively. Individual residence estimates differed by a number-weighted mean absolute 13.78 s. Fractional weighting gave 8.71 s of mean exposure over the 6,000 s trajectory. These placements illustrate the uncertainty in subcell cloud geometry. P3 received the cell CCN diagnostic in the coupled run. Assigning cloud-droplet identity or a cloud-borne aerosol inventory would require an additional model. The live release used regular subcell samples and the strip tested both regular and randomized placement.

## 3. Size-dependent settling, surface deposition and rain capture

A still 50 m column held 8,192 particles in each dry-radius class. In one hour the slip-corrected settling distances for 0.1 and 8 µm radii were 0.0123 and 42.24 m. With a perfectly collecting surface, 0.0244% of the fine particles and 84.48% of the coarse particles deposited. Predicted fall speeds agreed with an independent drag–buoyancy balance. Both 100 and 25 s integrations matched the analytic first-contact and survival solutions.

| Process | Airborne, fine / coarse | Surface, fine / coarse | Rain, fine / coarse |
| --- | ---: | ---: | ---: |
| Settling only | 99.98% / 15.52% | 0.024% / 84.48% | 0 / 0 |
| Rain only | 86.07% / 0.96% | 0 / 0 | 13.93% / 99.04% |
| Combined | 86.04% / 0.15% | 0.023% / 18.06% | 13.93% / 81.79% |

The removal accounts closed for represented number in each size class and for both material species. Rain collection used a prescribed, steady 5 mm/h shower of 1 mm drops falling at 4 m/s, with illustrative collision efficiencies of 0.02 and 0.6. Wet removal stopped at surface contact. This tests the competition between sinks. Atmospheric collection efficiencies and EAMxx precipitation coupling still require qualification.

## 4. Processor crossings and restart

A distributed replay assigned each particle row to an owning rank and migrated ID, position, number weight, dry mass and an inert composition tag together. It used the saved live winds, interfaces, vertical diffusivity and vapor. The two-rank replay used the actual EAMxx column-owner map and made 984 handoffs. At exchange 14, it saved per-rank shards after motion with 20 handoffs pending, before applying uptake. We resumed the checkpoint on one rank and on three ranks with a new stripe partition. All IDs appeared exactly once, all positions and weights matched exactly, and the largest relative per-particle mass difference was 8.89 × 10⁻¹⁶. The three-rank run exposed a datatype error in the uptake reduction when a rank contained zero particles. Explicit floating-point accumulation passed all three layouts.

The live coupled atmosphere also restarted at exchange 14. On two ranks all saved particle and forcing fields matched the uninterrupted run exactly over 47 further exchanges. On one rank the restored particle state matched at the checkpoint, then the host forcing changed. Replaying each step on its own forcing reproduced every subsequent position exactly. By the final exchange 66 of 1,408 particles occupied a different cell from the two-rank run. Maximum differences over the run reached 757 m northward and 445 Pa vertically. The distributed handoff runs used frozen, globally available fields. The live callback still replicates the particle array. Global-grid halo exchange and scalability remain open.

## 5. Horizontal turbulence and neighboring particles

We filtered a known alternating-shear flow onto the CASS 5 km horizontal grid. Its 250 m wavelength averaged to zero in every coarse cell, leaving uniform resolved wind of (2, 0.5) m/s. A separate set of fine fields supplied the fluctuation amplitude and wavelength. We compared three closures on 96 independent flow realizations, each with 256 initially 2 m-separated background pairs and a compact plume of 128 additional pairs. The independent and spatially correlated closures had the same one-particle increment distribution and independent phase draws from the reference. In comoving coordinates each 10 s shear interval has an exact trajectory. Refining the transverse profile from 6,400 to 12,800 samples reduced the maximum RMS diagnostic error against that analytic solution from 1.05% to 0.32%.

| Motion at 300 s | RMS displacement from mean wind | RMS separation of initially neighboring particles | RMS plume radius about its own center |
| --- | ---: | ---: | ---: |
| Fine-grid reference | 117.20 m | 15.04 m | 61.04 m |
| Resolved wind only | 0 m | 2.00 m | 14.22 m |
| Independent kicks | 116.29 m | 164.27 m | 117.15 m |
| Spatially correlated motion | 116.77 m | 16.09 m | 59.25 m |

![Absolute dispersion, pair separation and plume width over 300 seconds](capability-dispersion.png)

The first 10 s already distinguish the models. The analytic RMS pair separation is 2.27 m, while the independent-kick prediction is 30.07 m. At 300 s independent kicks matched absolute dispersion to within 1% but overpredicted pair separation by a factor of 10.9. The correlated closure uses the known class of shear fields, so this is a controlled mechanism test. Selecting an atmospheric horizontal closure requires a measured spatial and temporal covariance, ideally from coarse-grained large-eddy simulation winds. The native tracer remains a useful host transport comparison.

## Repeat the experiments

From this Particula worktree, use the local EAMxx CPU build described in the [fixture instructions](README.md). Select a fresh results directory for a full rerun. The first command runs the active and suppressed-CCN atmospheres plus two live restarts. The second launches real MPI processes on the saved fields. The third also runs the controlled experiments and checks the numerical references.

```bash
case_dir=/work/results/cass-five-new
scripts/eamxx/container.sh cpu bash /src/particula/scripts/eamxx/qualify-capabilities.sh "$case_dir"
scripts/eamxx/container.sh cpu bash /src/particula/scripts/eamxx/qualify-migration.sh "$case_dir"
scripts/eamxx/container.sh cpu env PYTHONPATH=/src/particula OPENBLAS_NUM_THREADS=1 \
  python /src/particula/scripts/eamxx/measure_capabilities.py "$case_dir" > capability-results-rerun.json
```

This workstation run used the local E3SM checkout at `133ed82653`. Histories, checkpoint shards and case settings are under `/home/kyle/Code/eamxx-local/results/cass-five-capabilities`. The final MPI rerun used its `mpi-verified` subdirectory, selectable with the measurement option `--migration`. The [compact measurements](capability-results.json) include individual donor losses, material sinks, sampled cloud response and horizontal-dispersion uncertainty. The [plot script](plot_capabilities.py) redraws the figure from those measurements.
