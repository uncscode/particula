# Particle density and cloud exposure in the turbulent CASS release

The four-seed ensemble approaches a stable particle solution as density increases. Doubling the finest vertical sampling from 101,376 to 202,752 particles changed the final cell inventories by 2.13% relative L1 and the cloud-weighted cell inventories over the run by 1.69%. The ensemble's difference from the native EAMxx tracer persisted at 23.87% in final cells and 15.53% in cloud-weighted cells.

![Convergence of host-cell number, cloud-weighted discrepancies and domain cloud exposure](density-convergence.png)

| Samples per initially occupied cell | Particles per seed | Final cell L1 vs native | Change in cells vs prior layout | Cloud-cell L1 vs native | Mean cloud overlap per 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 × 2 × 2 | 1,408 | 32.68% | — | 25.72% | 4.405 |
| 4 × 4 × 2 | 5,632 | 25.74% | 18.50% | 18.58% | 4.347 |
| 8 × 8 × 2 | 22,528 | 24.85% | 8.04% | 16.44% | 4.325 |
| 8 × 8 × 4 | 45,056 | 24.33% | 4.63% | 15.91% | 4.317 |
| 12 × 12 × 4 | 101,376 | 24.02% | 3.06% | 15.77% | 4.313 |
| 12 × 12 × 8 | 202,752 | 23.87% | 2.13% | 15.53% | 4.308 |

**What still differs.** The mean pairwise cell discrepancy between individual seeds dropped from 30.69% at 1,408 particles to 3.32% at 202,752. At the finest sampling, summing over all columns gave a vertical profile within 0.48% of native. Summing over height still left a 20.41% difference between horizontal column totals. The comparison points to horizontal transport or the representation of the initial plume inside each cell. It cannot establish the physical accuracy of either transport scheme.

**How much density matters for exposure.** The native time-mean overlap was 4.360 equivalent particles per 10,000 released. With 202,752 particles, the ensemble mean was 4.308, or 1.19% lower. The four members spanned 4.296–4.325. Doubling the last density changed the mean by only 0.125% relative to the preceding mean. In this weak-cloud-overlap case, 45,056 particles and four seeds put integrated exposure within 0.23% of the finest ensemble. The change in individual cell concentrations was larger. For diagnosing differences between the horizontal transport schemes, 101,376 particles per seed provides a measured 2.13% cell-refinement difference against the next density at 50 minutes. These values describe this release, forcing and timestep.

## Experiment

The passive 50-minute release covers 10 × 10 EAMxx columns and 72 layers. All layouts start with the same represented number and aerosol material in the same 176 host cells. Within each occupied cell, the release uses midpoint samples along east, north and pressure coordinates. Refining these samples measures both initial-position quadrature and stochastic sampling. Four realizations per layout use seeds 11, 29, 47 and 83. The timestep, SHOC vertical diffusivity, surface and top reflection, resolved winds and EAMxx grid remain fixed. Holding uptake and aerosol feedback off keeps the atmosphere common to all realizations.

A new two-rank live EAMxx run with 22,528 particles saved pressure interfaces and pressure diffusivity at every exchange. We replayed the release and both motion operators from those fields. At all 31 exchanges, the replay reproduced positions, weights and cell IDs exactly for the new live case and for all four earlier live runs with 5,632 particles. The native reference used HOMME and SHOC transport on the same initial cell totals. Its horizontal winds, midlevel pressures and liquid-cloud fractions agreed exactly with the live forcing. Layer air masses agreed to double precision. Every replay checked number conservation at every exchange.

## What the metrics measure

- **Cell L1** sums the absolute differences in cell particle number at 50 minutes and divides by the reference domain number. It also measures air-mass-weighted concentration differences because the cell air masses match. Summing inventories vertically or horizontally before taking differences gives column or vertical-profile L1.
- **Cloud overlap** weights the particle inventory in each host cell by the cell's EAMxx liquid-cloud fraction. Sum over cells and average over the 50 minutes using the trapezoidal rule at 100 s intervals, then divide by the initial represented number. This estimates exposure assuming uniform aerosol–cloud overlap inside each host cell. EAMxx provides a fractional cloud cover without the subcell locations of clouds. Activation, individual cloud encounters and radiative feedback require additional information or active runs.
- **Cloud-cell L1** weights each absolute cell discrepancy by cloud fraction before integrating across space and time. Its denominator is the corresponding integrated reference cloud overlap. Aggregate overlap can agree while different cells carry the aerosol.
- **Refinement and seed spread** compare each four-seed mean with the preceding layout and each pair of individual runs at the same density. For the first metric the denominator is the preceding layout. For a seed pair the denominator is the pair's mean. The saved results also include each member's native comparison and the standard error across four exposure estimates. Cross-products of differences from distinct seeds estimate squared systematic L2 discrepancy independently of within-seed variance. A negative estimate for a small refinement change is possible with four seeds.

The [horizontal transport experiments](horizontal-transport.md) test release placement, per-source spreading and the first native transfer at shorter timesteps.

## Reproduce

Use the [local EAMxx setup](README.md) and the [SHOC qualification](vertical-dispersion.md). The latter supplies the four live 5,632-particle checks and the independent native mixed tracer. The commands below use the existing reference directory and a new output directory. Local companion E3SM revision is `133ed82653f5505db0f6ccccddecbb2e52f25278`. The study reuses the pressure walk qualified at Particula revision `58a5a6b0abc0a5c96f0d5a108cd29df4308fbe26`.

```bash
base=/work/results/shoc-vertical-dispersion
run=/work/results/my-particle-density
scripts/eamxx/container.sh cpu python /src/particula/scripts/eamxx/run_case.py dp split \
  "$run/live" --exchange "$run/state-live" --steps 31 --rate 0 --feedback off \
  --refinement 8 --vertical-mixing-seed 11 --grid-mean-cloud --trace
scripts/eamxx/container.sh cpu env PYTHONPATH=/src/particula OPENBLAS_NUM_THREADS=1 \
  python /src/particula/scripts/eamxx/density_replay.py "$run" "$base" "$run/replays" --workers 4
scripts/eamxx/container.sh cpu env PYTHONPATH=/src/particula OPENBLAS_NUM_THREADS=1 \
  python /src/particula/scripts/eamxx/measure_density.py "$run" "$base" "$run/replays" > /tmp/density.json
python scripts/eamxx/plot_density.py /tmp/density.json /tmp/density.png
```

[Compact results and figure values](density-results.json)
