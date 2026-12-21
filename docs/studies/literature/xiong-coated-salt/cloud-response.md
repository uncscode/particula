# How a coating changes cloud droplet number, radius and optical depth

In a rising parcel, particles compete for water vapor. The greater the fraction of the dry size distribution that can activate, the more droplets share the water. At 70% organic dry volume on ammonium sulfate, applying the measured four-size κ means to every dry diameter places the dry activation cutoff near 76 nm for C2, 87 nm for C7 and 84 nm for C8 in our reference ascent. This cloud response depends on how many particles lie near those sizes. [Study overview and Figure 5](index.md) · [Laboratory activation inputs](https://doi.org/10.5281/zenodo.13922548)

## One common population and ascent

The reference parcel starts at 298.15 K, 1000 hPa and 99.5% RH. It rises 100 m at 0.50 m/s with 600 particles/cm³ in a lognormal dry number distribution of median diameter 75 nm and geometric standard deviation 1.5, normalized over 24–360 nm. All particles initially carry the specified coating. We assign one measured mixture-mean κ to every dry size for each compound. We rerun our parcel with the authors’ published additive κ values, then with mean κ from the phase-calibrated model. Each optical-depth estimate comes from our simulation. Each compound has its own parcel with the same starting conditions. The laboratory study supplied the κ values. The cloud and size distribution are scenarios.

| Simulated property at 70% organic volume | C2 | C7 | C8 |
|---|---:|---:|---:|
| Activated droplets (cm⁻³) | 290 | 216 | 233 |
| Effective radius at 100 m (µm) | 5.87 | 6.44 | 6.29 |
| Liquid water path (g/m²) | 10.34 | 10.27 | 10.29 |
| Optical depth at 550 nm | 3.385 | 3.046 | 3.121 |

C2 produced the largest number response. It gave 75 more droplets/cm³ than C7 using unrounded results, raised optical depth by about 11% and changed liquid water path by less than 1%. For C8 relative to C7 the increments were 17 droplets/cm³ and 0.075 in optical depth. Running our parcel with the published additive κ instead gave 18 fewer droplets/cm³ and a 0.078 decrease in optical depth. The mean κ from the phase-calibrated model gave nine fewer droplets/cm³ and a 0.052 decrease. The smaller rebound is an especially sensitive test because otherwise similar calculations put it on opposite sides of zero.

Keep the fractional concentrations when comparing chains. In `cloud_count.csv` in the [figure tables (ZIP)](../../../../website/public/study-data/xiong-coated-salt/plot-data.zip), select `organic_fraction = 0.7` and subtract the C7 value of `activated_cm3` from each of the others. C2 gives 290.41 − 215.64 = 74.77 droplets/cm³. Rounding the two counts first would give 74 instead of 75. C8 gives 232.65 − 215.64 ≈ 17 droplets/cm³.

The parcel balances ascent, condensational vapor loss and latent heating. We count droplets that cross their Köhler maximum and integrate the dry size distribution above that activation cutoff. Effective radius and optical depth use wet radii of at least 1 µm. For optical depth, we sum Mie extinction at 550 nm and integrate it over height, treating the ascending trajectory as a steady, uniform layer. The calculations omit entrainment and precipitation. Cloud cover, illumination and radiative flux would be needed to estimate a radiative effect. [κ–Köhler activation](https://doi.org/10.5194/acp-7-1961-2007) · [Twomey’s cloud optical argument](https://journals.ametsoc.org/view/journals/atsc/34/7/1520-0469_1977_034_1149_tiopot_2_0_co_2.xml)

## What if only some particles are coated?

The organic fraction *within* a coated particle and the fraction of particles *carrying* that coating have different effects. With all particles coated, changing organic dry volume from 25% to 70% to 90% changed the C8-minus-C7 count from −6 to +17 to +20 droplets/cm³. In a separate comparison we fixed organic volume at 70% within coated particles and assigned the remaining particles κ = 0.30. Both populations competed for vapor in the same ascent. When one particle in five was coated, C8 added about 3.5 droplets/cm³ relative to C7. The optical-depth increment of 0.014–0.028 across 144, 288 and 576 dry-size bins stayed below 1% of the C7 column. The reference table uses 288 bins per population.

To vary how many particles carry the coating, switch to `cloud_optics.csv`. Keep `bins = 288` and `source = measured` fixed. Here `measured` identifies the laboratory κ input. The modeled C8 minus C7 optical depth (`delta`) falls from 0.0749 at `share = 1` to 0.0235 at `share = 0.2`. Each coated particle still has 70% organic dry volume.

Laboratory and cloud assumptions introduce different uncertainties. Moving the C7 and C8 means to opposite ends of their respective reported spreads gives +4 to +30 droplets/cm³ in the all-coated reference. Propagating two possible size trends for each compound that preserve its mean and spread gives +11 to +23. Neither construction assigns a probability to the unknown measurement covariance or size response. For the original mean inputs, updrafts of 0.15, 0.50 and 1.50 m/s give +10, +17 and +19 droplets/cm³. Carrying the independently constrained cooperative surface model through growth with its full size dependence gives fewer than one additional droplet/cm³ in the reference ascent. Translating these scenarios to a cloud therefore requires the actual coated number fraction and dry sizes near its activation cutoff. [Surface calibration](phase-and-interface.md) · [C2 size ambiguity](c2-inventory.md) · [Data, simulation source and reproduction](reproducibility.md)
