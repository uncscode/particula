# How EAMxx should communicate transport to Particula

Use EAMxx's transported particle number, particulate mass and vapor mass as the authoritative totals for each host layer. Keep the fine distribution in Particula. In the 50 km CASS case, the best of the tested update intervals was one atmosphere step (100 s). The prototype ran this exchange through 30 consecutive transport intervals with vapor uptake on a persistent nested grid. Its incoming host fields tracked an independently run host-grid reactive control within 4.6 × 10⁻¹⁵ relative L1 for each inventory and timestamp. This agreement tests the return trip for spatially uniform first-order uptake. The experiments below quantify the accuracy of the prediction *before* seeing the next host totals.

![Transport errors across grid refinement and inventory update frequency](transport-accuracy.png)

## Field exchange at each accepted transport interval

1. EAMxx supplies interval bounds, owned column IDs and levels, layer pressure thickness (Pa), horizontal winds (m/s), and one transported mixing ratio per independent inventory. Number is expressed in particles per kg of moist air. Particle material and vapor use kg per kg of moist air. HOMME transports them and SHOC supplies turbulent mixing in the reference case. Cell air mass is area × pressure thickness / gravity.
2. Particula predicts motion of its existing fine inventories. In the tested geometry each 5 km host cell contains four 2.5 km children at the same vertical levels. Match each parent-layer inventory by allocating the native extensive amount in proportion to its predicted child amounts. When an entire child group has zero of a species, use its child air masses as the weights. Record prediction error and the signed and absolute adjustments. This operation preserves positivity and each inventory's existing child shares when that inventory is present.
3. Particula applies local processes to the reconciled state. Return the sum of each updated child inventory divided by the host air mass. EAMxx transports these updated ratios on its next interval. The reactive probe used uniform uptake of 0.0002 s⁻¹, transferred gas mass into particle material and conserved particle number. The four transport experiments kept CCN and aerosol optical depth at zero to isolate changes in carriers. The separate [feedback qualification](README.md) exercises P3 and radiation.

## What the native traces showed

Four live CPU runs used the same pinned EAMxx executable, two MPI ranks, 10 × 10 horizontal cells, 72 levels and 31 exchange timestamps. The first call seeded separate number, material and vapor pulses centred at 850, 920 and 650 hPa. Their horizontal locations and widths also differed. A small positive background kept particle number and material co-located. The first two runs used passive tracers with dynamics only or with dynamics and SHOC. The other two used uptake, first on host cells and then on nested Particula cells with live two-way exchange.

The two passive traces drove 32 replay configurations. Relative L1 is the sum of absolute differences in cell-layer inventory divided by the native domain inventory for that species, including background. Fine amounts are restricted to native footprints for comparison. All percentages in the table use the SHOC reference, aligned 2.5 km cells, 100 s wind/pressure samples and the same 3,000 s integration. Each entry is particle number / particle material / vapor.

| Native inventories supplied | Final spatial error before update | Worst spatial error immediately before any update |
| --- | ---: | ---: |
| Wind and pressure alone | 18.77% / 25.47% / 9.14% | — |
| All three every 100 s | 0.72% / 0.96% / 0.34% | 4.50% / 5.30% / 2.29% |
| All three every 300 s | 2.14% / 2.83% / 1.01% | 6.14% / 8.07% / 2.45% |
| All three every 600 s | 4.19% / 5.56% / 1.98% | 8.26% / 11.88% / 3.24% |
| Number alone every 600 s | 4.19% / 25.47% / 9.14% | — |

- **Mixing and vertical placement.** The passive runs had identical winds and pressure thickness at every timestamp. Switching on SHOC tracer mixing changed the final native distributions by 7.85%, 20.36% and 0.19%, respectively. With wind and pressure alone, the final vertical particle-material profile differed by 16.71%. It differed by 0.22% immediately before the final 100 s inventory update. This profile metric sums horizontally first, then takes the absolute error at each level.
- **Motion and spreading.** Wind-only particle number ended 522 m behind its native periodic x centroid and 907 m too wide. With 100 s inventory updates those final pre-update differences were 16 m behind and 21 m too wide. Width here is circular standard deviation. Refining the wind-only grid to 1.25 km still left a 22.16% particle-material error. Shifting the 2.5 km grid by half a fine cell in both directions introduced a 15.66% material error on the initial round trip through cell overlaps, before any time integration. The simple parent adjustment applies only to nested footprints.
- **Conservation and correction size.** All replay configurations kept inventories nonnegative. The largest stepwise uniform-ratio error was below 4.5 × 10⁻¹⁶. The maximum relative inventory budget residual was below 8 × 10⁻¹⁶ after accounting for the reconstructed lower-boundary exchange and synchronization adjustments. In the 100 s SHOC replay, the sum over time and space of the absolute material adjustments was 49.94% of the initial material inventory. Their signed sum was about −0.03%. A small domain residual can coexist with substantial redistribution.
- **Live chemistry write-back.** After 30 transport intervals the reactive native vapor inventory was 54.881163608% of the passive inventory, compared with 54.881163609% from exponential decay. The maximum relative difference in domain particle-plus-vapor mass between the reactive and passive runs was below 3.6 × 10⁻¹⁰. The nested live run matched the host-only reactive run across the next calls. Its worst *pre-reconciliation* errors were 4.50%, 5.02% and 2.29%. Agreement immediately after fitting host totals is a consequence of the construction.

## What timing and markers can recover

For an offline wind-driven replay, sending six ordered 100 s reconstructed transfer maps and their associated layer air masses in one 600 s packet reproduced the full fine field bit-for-bit at the packet boundary. Summing all six maps or using one pair of endpoint winds changed the numerical solution. In this flow a single 600 s midpoint estimate happened to reduce final material error from 25.47% to 24.26%. These are reconstructed transfers. The study did not instrument HOMME's transport operator. A live driver must deliver updated carriers and feedback in time for the next process that consumes them.

Two simulations with exact solutions distinguish time sampling from unresolved spatial information.

- A smooth periodic wind gust was zero at both ends of a 600 s window and translated a tracer by exactly 3,000 m. Endpoint winds predicted zero motion. Supplying the integrated displacement to the donor scheme on 80 cells gave 3,000.36 m and 0.24% field error. This is direct evidence for transferring time-integrated motion when motion itself must cross the interface.
- A tracer varying with a wavelength of one host cell shifted exactly 1,250 m. Every parent-cell mean stayed the same to roundoff. Holding the fine field stationary gave a **50.93%** fine-cell error. Even exact native totals cannot diagnose this error. A synthetic weighted-marker trial used perfect trajectories, 4 fine cells per parent in one dimension, equal initial mass per parent and 32 random realizations. With 16, 64, 256 and 1,024 markers per parent the mean fine-cell errors were **34.67%, 17.62%, 8.56% and 4.12%**, respectively. The saved results include 95th percentiles. These figures describe this histogram estimator on this wave. They support using markers to check displacement and subcell redistribution. No EAMxx Lagrangian particle service was used.

For the next coupled case, retain a transported number and material inventory for each independently evolving size class and a separate inventory for each coupled vapor. The three-carrier case does not establish the payload needed for a full size distribution. A useful next accuracy gate is an independently resolved fine-grid reference with localized or nonlinear uptake, simultaneous gas and particle gradients, and size-dependent settling. It can test subcell chemistry, particle size and returned CCN/optics where a match of host totals alone is insufficient. Sparse size bins also need a joint number–material allocation that preserves co-occupancy when a previously empty child gains particles. For nonnested cells, a conservative overlap-constrained fit needs its own positivity and local-closure tests.

## Reproduce

From this Particula worktree, with the [local EAMxx build and inputs](README.md) available, use a new destination.

```bash
scripts/eamxx/container.sh cpu bash /src/particula/scripts/eamxx/qualify-transport.sh \
    /work/results/transport-new
```

The runner writes four input decks, logs, native histories, per-rank snapshots and a JSON summary under the specified directory. The compact [measured results](transport-results.json) contain independent before-update and held-out errors, centroid and width errors, pressure-profile metrics, boundary and reconciliation budgets, and the analytic and marker checks. To render the figure from a saved summary in a Python environment with Matplotlib, run the following command.

```bash
python scripts/eamxx/plot_transport.py scripts/eamxx/transport-results.json transport-accuracy.png
```
