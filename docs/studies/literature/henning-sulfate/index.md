# Uneven sulfate uptake can explain easier activation downwind of a hill cloud

![At 0.20% supersaturation the measured midpoint fell from 122.9 to 101.5 nm. The sulfate-only fit also gave 101.5 nm to this precision.](../../../images/henning-sulfate/toc.svg)

After air crossed a hill cloud in Germany, smaller dry particles could form droplets. In a Particula simulation we added only ammonium sulfate and minimized the number of particles with large sulfate gains. The simulated downwind activation diameters came within 0.35 nm of all three measurements. In that fit, 8.5% of particles gained more than 72% of their starting sulfate. Maximizing the nitrate addition instead put 40.1% above that threshold. **The activation measurements alone cannot tell us how unevenly particles gained sulfate or how much nitrate they retained.**

## Smaller particles activated at all three settings

During the Hill Cap Cloud Thuringia experiment in 2010, [Henning et al.](https://doi.org/10.5194/acp-14-7859-2014) sampled air at valley stations on either side of a cloudy ridge. Each station dried the particles, sorted them by electrical mobility and counted how many formed droplets at a set water vapor supersaturation. The midpoint is the dry diameter at which half the selected particles activated.

The largest decrease occurred at 0.20% supersaturation. There the midpoint fell by 21.43 nm along the direction of travel. The decrease was smaller at 0.10% than at either neighboring setting.

| Supersaturation | Scan pairs | Upwind (nm) | Downwind (nm) | Decrease (nm) |
|---|---:|---:|---:|---:|
| 0.07% | 8 | 194.31 ± 17.45 | 173.88 ± 11.95 | 20.43 |
| 0.10% | 18 | 150.58 ± 12.24 | 137.98 ± 10.15 | 12.60 |
| 0.20% | 16 | 122.89 ± 10.57 | 101.46 ± 6.16 | 21.43 |

*Table 1. Henning et al., Table 2. The spreads are standard deviations among scans pooled across cloud passages. They include changes in the air sampled. The paired uncertainties cannot be recovered from those spreads alone.*

In clear air the flow reversed and the midpoint rose by 1.83, 1.80 and 7.01 nm. Henning et al. found no significant clear-air change at their 1% criterion. If a fixed station bias accounted for the entire clear-air difference, the 0.20% cloud decrease would shrink to 14.42 nm. The [station comparison](contrast.py) shows why reversing the flow changes the sign of that correction.

## The same sulfate addition can hide extra nitrate

A particle that gains salt can grow into a different size range before it reaches the second counter. We therefore moved each simulated particle to its new dry size and fitted the resulting activation curves. We first looked for the largest ammonium nitrate addition the model could accommodate, up to 12% of incoming dry volume. We selected a population that matched the upwind means and could reproduce the downwind means under two histories. Both began with nitrate. One gained only ammonium sulfate. The other gained the same sulfate plus ammonium nitrate equal to 11.8% of the incoming dry volume.

The two predictions differ by less than 0.5 nm at every setting. Extra nitrate even moves the fitted midpoint slightly upward at 0.10% because growth changes which particles the counter selects.

| Setting | Simulated upwind | Measured downwind | Sulfate added | Both salts added |
|---|---:|---:|---:|---:|
| 0.07% | 194.22 | 173.88 | 174.52 | 174.04 |
| 0.10% | 150.51 | 137.98 | 138.37 | 138.63 |
| 0.20% | 122.84 | 101.46 | 101.82 | 101.79 |

*Table 2. Dry midpoints in nm. We used all six measured means to select the population. A 2 nm tolerance defined a close fit. It does not quantify measurement uncertainty.*

Why does the sulfate column miss the 0.20% measurement by 0.36 nm when the opening fit came closer? Table 2 holds the population fixed so we can isolate what happens when we add nitrate. Its sulfate-only midpoint is 101.82 nm. The [search for the fewest large sulfate gains](#how-many-particles-need-a-large-sulfate-gain) chose a different population and gave 101.47 nm. To estimate the effect of adding nitrate for a given population, compare the last two columns of Table 2.

## One sulfur measurement leaves room for very uneven uptake

[Harris et al.](https://doi.org/10.5194/acp-14-4219-2014) used sulfur isotopes to estimate a 23–72% increase in sulfate for fine mixed particles during event 11.3. The endpoints depend on which sources supplied the sulfate. They describe a particle class, so they give no upper limit for a single particle.

How well does that sample represent the activation scans? The filter covered 330 of the 3,260 minutes in the five cloud periods. For event 11.2, Harris et al. estimated a gain above 40% with no upper bound. That filter overlapped the activation window for 280 minutes and continued for 140 minutes afterward. Neither overlap tells us how many scans sampled the same air.

We applied the event 11.3 range to the simulated population as a sensitivity test. The field class spanned roughly 50–600 nm. The simulation starts at 55–270 nm. The pooled measurements supply no sulfate budget for that narrower group.

The nitrate-maximizing model added ammonium sulfate equal to 14.0% of initial dry volume. That raised total sulfate by 49.3%, inside the published range. In the right panel, the hatched bars show the 16.3% of particles that gained 150% and the 23.8% that gained 300%.

![Measured and simulated decreases agree within a nanometre at all three settings. In the simulation 40% of particles gained either 150% or 300% of their original sulfate.](../../../images/henning-sulfate/activation.webp)

*Figure 1. Left, upwind minus downwind midpoints using each history’s own upwind value. Right, the fraction of particles assigned to each sulfate gain in both simulations. Each gain uses the particle’s initial sulfate as its denominator.*

## How many particles need a large sulfate gain?

The 40.1% in Figure 1 reflects the decision to maximize nitrate addition. We repeated the search with a different goal. This time we minimized the number of particles gaining more than 72% sulfate. We kept the same size bins, salt mixtures, counter settings and curve constraints, but let the model choose new weights for the mixtures and growth paths.

With zero additional nitrate, the smallest share on this grid was 8.5%. The predicted downwind midpoints were 174.22, 138.21 and 101.47 nm. Even at essentially the same added nitrate volume as in Figure 1, another fit lowered the share from 40.1% to 26.6%.

| Search goal | Added ammonium nitrate | Particles gaining over 72% sulfate | Largest midpoint error |
|---|---:|---:|---:|
| Maximize added nitrate | 11.792% | 40.1% | 1.00 nm |
| Minimize large gains | 11.790% | 26.6% | 1.03 nm |
| Minimize large gains | 11.700% | 18.3% | 1.06 nm |
| Minimize large gains | 11.000% | 11.6% | 0.91 nm |
| Minimize large gains | 0% | 8.5% | 0.83 nm |

*Table 3. Nitrate additions use incoming dry volume. Each row fits a different population. Within a row the two histories share the same sulfate gains. The last column includes both stations, both histories and alternative counter fits. Extra digits distinguish nearby model inputs. The percentages apply only to this search grid.*

The two extreme rows also put the new sulfate on different particles. In the first row, particles above the threshold began with 14.3% of all sulfate and received 63.0% of the new sulfate. In the last row, they began with 1.3% and received only 8.9%. A large percentage gain on a sulfate-poor particle can represent very little added mass.

Could the model fit the scans with every gain at or below 72%? **All 16 searches with a 72% individual cap failed** at the nominal settings. They allowed zero additional nitrate, so a sulfate-only solution would have qualified. They also required specific activation curve shapes that the six measured means alone do not establish. The failures apply only to those model choices.

A different population met the individual cap when we allowed more mixtures, relaxed the curve constraints and shifted the downwind settings by half the offset inferred from clear air. The highest setting then reached 0.2106%. Restoring the nominal settings alone made this search infeasible again. No independent calibration confirms the shift. With those changes, both zero additional nitrate and an 11.5% addition by dry volume fit the observations.

## Nitrate could also move between particles

The counter fits allow zero net nitrate uptake. The 11.8% alternative shows how much added ammonium nitrate one selected population can conceal under a 12% model limit. Neither value estimates how much the cloud actually left behind.

The same campaign offers a reason to question large net uptake. [Van Pinxteren et al. (2016, p. 3198)](https://doi.org/10.5194/acp-16-3185-2016) reported no indication of increased downwind nitrate across events or during event 11.2. They cited an analysis then in preparation. A bulk comparison cannot resolve what happened in each dry size range.

[Schneider et al. (2017, pp. 1588–1589)](https://doi.org/10.5194/acp-17-1571-2017) proposed a third explanation for Henning’s result. As droplets evaporate, the same total ammonium nitrate could spread across more particles if temperature and humidity return to their initial values. All the simulations leave each particle’s original nitrate in place, so they do not test redistribution.

To distinguish these histories, measure total particulate nitrate and the fraction of nitrate-bearing particles in each dry size range at both ends of a connected passage. A rise in that fraction at constant total nitrate would favor redistribution. An increase in total nitrate would favor net uptake. Either comparison needs calibrated counters, a gas budget and corrections for dilution, drying, particle loss and growth between size ranges. The activation scans alone cannot establish when uptake occurred or how many droplets would form in another cloud.

[Reconstruct the simulations, inspect the cap searches and download the data](reproducibility.md)
