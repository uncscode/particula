# Horizontal aerosol transport and within-cell placement in CASS

After 50 minutes, the EAMxx and Particula plume centres differed by **17 m east–west and 112 m north–south** on a 5 km grid. The native plume was **0.78 km wider east–west and 0.88 km wider north–south** than the uniform particle release. Alternative within-cell source distributions changed the result appreciably. Uniform placement gave the closest agreement among the four tested.

![Horizontal plume maps, placement comparisons and first-transfer wind bounds](horizontal-transport.png)

| Within-cell particle distribution | Final horizontal L1 vs native | Change from uniform particle columns | Cloud-weighted cell L1 over 50 min |
| --- | ---: | ---: | ---: |
| Uniform | 20.47% | — | 15.77% |
| Known source Gaussian | 27.82% | 7.44% | 23.95% |
| Limited linear reconstruction | 27.16% | 7.18% | 23.78% |
| Central half-width stress test | 23.34% | 5.28% | 26.12% |

Suppressing all vertical particle motion changed the final horizontal inventories by 1.53% relative to the uniform full-motion ensemble. Its difference from native was still 20.22%. Disabling SHOC mixing of the native aerosol tracer changed native horizontal totals by 1.30%. In the separate constant-wind benchmark, the terminal particle column inventories matched exact translation to 1.1 × 10⁻¹⁵ relative L1. Finite horizontal sampling produced up to 3.84% L1 at intermediate, unaligned displacements.

### Where the native tracer spreads

Across all 16 isolated sources, 50.77% of native tracer number lay outside its starting column after 100 s, compared with 12.40% of represented particles for uniform placement. At 50 minutes the two methods' source-weighted centroids differed by only −22 m east and +54 m north on average. The source-weighted widths were 6.33 km east and 5.28 km north for native transport, versus 4.06 km and 2.35 km for Particula. Sharp native pulses have a different aggregate response from a smooth release. Summing the 16 isolated native plumes differed from the same initial inventory transported as one plume by **17.82%** horizontal L1. Treat isolated sources as sensitivity probes. A fixed transfer matrix inferred from them would misrepresent the whole native plume.

| First interval after injection | Native fraction outside source 03 | Native fraction outside source 95 | Uniform-particle upper bound from measured winds |
| --- | ---: | ---: | ---: |
| 1 s | 37.26% | 36.29% | 0.38% |
| 10 s | 38.90% | 38.03% | 3.78% |
| 100 s | 50.63% | 50.78% | 34.55% |

The largest recorded horizontal wind component in the 1 s runs was 7.43 m/s. Even so, 0.46–0.49% of the native number appeared beyond the eight adjacent columns in that first second. With zero pre-release number in the source-03 control, 34.50% still appeared outside the source. Following a single injection in column 03 gave **50.38%, 50.41% and 50.63%** outside at a common elapsed time of 100 s with 1 s, 10 s and 100 s exchanges, respectively. This shows a large initial grid-scale adjustment followed by much slower spreading. The first-step fraction is a sharp-source result, not a fraction that the host moves anew every step.

For the coupling, uniform placement is a defensible default when the input supplies only cell totals. The native first-transfer excess is evidence of numerical redistribution on the host pathway. Using it to tune a physical horizontal eddy diffusivity would mix those effects. A physical diffusivity would need an independent turbulence or dispersion reference.

## How the comparisons work

The reference is the same 50 km doubly periodic CASS case, with 5 km physics columns, 72 pressure layers, native HOMME transport and SHOC vertical mixing. The 50-minute runs release passive aerosol, disable uptake and feedback, and compare extensive particle number after summing over height. Relative L1 sums absolute differences across columns and divides by native domain number. Periodic first moments give the centroid and circular width on each axis. Both models use the same column centres for these diagnostics.

**Placement.** We used 101,376 particle quadrature points per realization, four seeds, and the exact velocity and pressure-diffusivity frames from the [density study](density-convergence.md). Each source cell retained its initial number and vertical sampling. The uniform placement uses equally weighted horizontal sites. The source Gaussian samples the known 6 km release profile within each cell. The limited-linear placement reconstructs gradients from neighboring host mixing ratios with a periodic minmod slope. Each reconstruction is normalized independently to preserve its parent cell total. A central half-width stress test concentrates the same inventory in the middle quarter of each horizontal cell's area. Reweighting the same trajectories pairs the turbulent draws exactly across placements. Uniform inventories matched the previous density sweep at all 31 times for all four seeds.

**Horizontal motion.** A control keeps each particle at its initial absolute pressure, suppressing omega and the SHOC walk while retaining horizontally and vertically varying, time-interpolated horizontal winds. The independent native dynamics-only and SHOC-mixed references quantify sensitivity to mixing on the EAMxx side. For each of the 16 occupied source columns we also ran a separate two-rank EAMxx tracer from that column's exact initial profile, verifying winds, midpoint pressures and layer pressure thickness against the whole-plume case at every exchange. We compare each tracer to particles from the same origin and separately check the sum of those native runs against the original native plume. An isolated pulse presents sharper gradients to the native transport and limiter.

**Short steps.** We released a tracer in one 5 km column and measured its first transfer at 100 s, 10 s and 1 s for two source locations. Each test starts from the same atmosphere input and releases after its first model step, so the atmosphere has advanced for a different duration before release. The ratio of host to HOMME timesteps stays at 12. A separate pair changes the background number before injection from 10⁸/kg to zero. Each result uses its own actual initial inventory. Two further runs release once and continue for 100 s using repeated 1 s or 10 s steps.

For a uniformly filled square, the measured winds bound the area from which particles could leave during one interval. For each horizontal axis, the accessible edge strips occupy at most the sum of the opposite-signed maximum excursions divided by cell width. The union of the east–west and north–south strips gives the escape bound. We use all columns and levels from both endpoint frames, consistent with the interpolation in the particle solver. The bound applies to resolved particle advection. Native dynamics has its own internal grid and stages.

The EAMxx finite-volume physics coupling computes the difference between the physics-grid tracer and the old dynamics tracer projected onto that grid. It maps this increment back to the dynamics grid, applies bounds, and later projects the advanced state onto the physics grid. A compact injected source can therefore change shape across an exchange even when the resolved travel distance is small. The experiments measure the complete pathway. They do not apportion spreading among projection, limiting and internal transport. [EAMxx grid exchange](https://github.com/E3SM-Project/E3SM/blob/d5d5a0d7438a95c67a43e58121d4def7d328b1e4/components/eamxx/src/dynamics/homme/eamxx_homme_fv_phys.cpp) · [HOMME tracer increment and limiter](https://github.com/E3SM-Project/E3SM/blob/d5d5a0d7438a95c67a43e58121d4def7d328b1e4/components/homme/src/share/cxx/GllFvRemapImpl.cpp#L820-L872)

**Constant-wind control.** We translated the uniform initial column inventories by 11.25 km east and 6⅔ km north in 3,000 s, using the production midpoint trajectory integrator. Exact overlap of periodic rectangular cells gives a reference independent of particle integration. The terminal shifts align with the 12-point subcell quadrature on each axis. Intermediate times generally do not align.

## Reproduce on the workstation

Use the [local setup](README.md), [particle-density sweep](density-convergence.md), and dynamics-only native control from the [split validation](split-validation.md). The commands below use their existing result directories and create a fresh tag directory. The local E3SM companion is `133ed82653f5505db0f6ccccddecbb2e52f25278`.

```bash
tags=/work/results/my-horizontal-tags
density=/work/results/particle-density-cass
mixed=/work/results/shoc-vertical-dispersion
dynamics=/work/results/split-surface-validation
run=(scripts/eamxx/container.sh cpu env PYTHONPATH=/src/particula OPENBLAS_NUM_THREADS=1 python)
"${run[@]}" /src/particula/scripts/eamxx/horizontal_tags.py \
  "$density/state-live/split-2000-07-24-61200.npz" "$tags"
"${run[@]}" /src/particula/scripts/eamxx/horizontal_replay.py "$density" "$tags/particles"
"${run[@]}" /src/particula/scripts/eamxx/horizontal_short_step.py "$tags"
"${run[@]}" /src/particula/scripts/eamxx/measure_horizontal.py \
  "$tags" "$density" "$mixed" "$dynamics" > /tmp/horizontal.json
python scripts/eamxx/plot_horizontal.py /tmp/horizontal.json /tmp/horizontal.png
```

[Per-source metrics and figure values](horizontal-results.json)
