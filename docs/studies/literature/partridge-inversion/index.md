# A nitrate measurement can make a droplet prediction too confident

![With smooth salt allocation, 90% intervals cover 75% of simulated droplet changes from bulk readings and 41% with the nitrate share below 145 nm.](../../../images/partridge-inversion/toc.svg)

Measuring how much nitrate sits on small particles can make a droplet prediction look more certain than it is. [Partridge et al. (2012)](https://doi.org/10.5194/acp-12-2823-2012) showed that several particle populations can explain the same simulated droplet spectrum. We asked what happens when salt moves between particles smaller than 145 nm without changing their combined share of nitrate. In 192 simulated clouds, a model that spread salt smoothly across sizes gave 90% intervals that contained the true change in droplet number in 75% of cases. Adding the nitrate share cut coverage to **41%**. Allowing salt to move within the measured band raised coverage to 97%, largely by widening the intervals from 43 to 199 droplets per cm³. The extra measurement left a crucial question unanswered. Which particles carried the salt?

## More particles can compensate for less soluble material

Partridge and colleagues worked backwards from a simulated droplet size distribution to the particles that formed it. More particles can produce the same number of droplets if each particle takes up less water. In the authors’ fits, accumulation-mode particle number and soluble mass fraction were negatively correlated in both average marine and polluted continental air.

We recovered the negative sign in both air masses with Particula. The stronger marine correlation did **not** transfer. The apparent agreement in polluted air depended on how we handled numerical scatter in the smallest droplet channels.

| Air mass | Published correlation | Particula, initial fit | Particula, allowing for numerical scatter |
| --- | ---: | ---: | ---: |
| Average marine | −0.96 | −0.63 | −0.62 (−0.72 to −0.60) |
| Polluted continental | −0.71 | −0.82 | −0.71 (−0.81 to −0.60) |

The published values come from [Table 4](https://acp.copernicus.org/articles/12/2823/2012/acp-12-2823-2012.pdf#page=20). Particula entries are medians over one noiseless and seven noisy spectra per air mass, with the range in parentheses. We added the scatter term after seeing how few simulated populations supported the polluted fit. Omitting the three roughest channels instead gave −0.55. [How the inversions differ](replay.md#why-the-polluted-fit-changed)

A similar ambiguity appears in field data. [Ranjan et al. (2025)](https://doi.org/10.5194/acp-25-17275-2025) used five years of measurements in a Finnish boreal forest. Fitting composition separately for two particle size modes improved agreement with observed cloud condensation nuclei (CCN) counts. Yet one fit inferred lower water uptake in the smaller mode in 77% of cases and the other in 46%. The fits also treated changes in particle size distribution differently. Agreement with the counter left room for different interpretations of composition.

## The same nitrate readings allow a loss or a gain

We used the polluted dry size distribution from Partridge et al. to test what a measurement could miss within a single size band. For each simulated cloud we counted droplets wider than 2 µm after a 100 m ascent at 1 m/s. Our reference spread ammonium nitrate in proportion to dry particle volume. We then moved salt between sizes while holding dry size, total particle number and total nitrate fixed.

Three populations shared 1.86 µg of nitrate per m³, with 12.9% below 145 nm dry diameter. Moving salt toward the smallest particles left fewer droplets than the reference. Moving it toward particles near activation produced more.

| Simulated count (cm⁻³) | Salt toward smaller particles | Reference | Salt toward 110–140 nm |
| --- | ---: | ---: | ---: |
| Cloud condensation nuclei at 0.10% supersaturation | 661 | 661 | 661 |
| Cloud condensation nuclei at 0.18% | 1,184 | 1,347 | 1,476 |
| Droplets after ascent | 1,196 | 1,344 | 1,445 |
| Change from reference | **−147** | 0 | **+101** |

Why does the smaller-particle column show a loss of 147 when the displayed counts differ by 148? In the [archived comparison](replay.md#what-the-readings-constrain) (`pair.csv`, `b = 320`), the count fell from 1,343.70 to 1,196.31 cm⁻³. The loss rounds to 147 cm⁻³. Halving the number of size classes around activation gave −151 and +101 cm⁻³.

Splitting the simulated nitrate inventory at 110 nm reveals what changed. Particles below 110 nm carried **10.6%, 7.2% and 3.8%** of all nitrate, reading across the table. The rest of the 12.9% below 145 nm lay between 110 and 145 nm. As more nitrate reached that upper band, more particles formed droplets in the ascent.

The counter at 0.10% supersaturation missed the shift because the affected particles needed more water vapor to activate. At 0.18%, closer to the parcel peak of about 0.20%, the counter separated the populations.

## Narrower intervals missed 65 more clouds

After testing the flexible model, we checked what a smooth fit would miss. We hid the true droplet changes for 192 simulated populations and gave each fit the same noisy readings. The bulk readings were the fraction of the available nitrate retained and the CCN count at 0.10% supersaturation. Adding the nitrate share below 145 nm narrowed the smooth model’s mean interval from 125 to 43 cm⁻³. Of the 144 cases covered initially, 67 fell outside the new intervals. Just two previously missed cases moved inside, leaving 79 covered. The drop was 34 percentage points (paired 95% bootstrap interval, 27 to 41 points).

The middle and bottom rows of the figure isolate the effect of allowing salt to shift. Both use the same parcel solver and grid. Turning shifts off reproduced the loss of coverage. Turning them on left much wider intervals because the nitrate share could no longer pin down where the salt went.

![With the nitrate share added, coverage falls from 75% to 41% in the smooth fit and from 58% to 32% with shifts switched off. With shifts allowed it rises from 96% to 97%.](../../../images/partridge-inversion/coverage.webp)

The dotted line marks the nominal 90% coverage. Width is the distance between the 5th and 95th percentiles. [Check individual intervals](intervals.py)

**Was the flexible model better at locating the answer?** For the two fits in the bottom rows, mean widths with the nitrate share were 37 cm⁻³ with shifts off and 199 cm⁻³ with shifts on. We exchanged widths case by case. Keeping the restricted fit’s centers and giving them the flexible fit’s widths raised coverage from 61 to 187 cases. Moving the centers alone raised it to just 64. The wider intervals accounted for the recovery.

That width was useful. An [interval score](replay.md#did-the-wider-intervals-earn-their-width) that penalizes both width and the distance by which a prediction misses improved from 534 to 207 cm⁻³ when we allowed shifts. But the fit and the test cases shared four patterns for moving salt between sizes.

## What if the true salt pattern is missing?

We [removed each pattern in turn](replay.md#leaving-out-one-salt-pattern) and predicted the cases that followed it using the other three. With the nitrate share, the intervals still covered **182 of 192** droplet changes. The average score rose from 204 to 216 cm⁻³ compared with equally large libraries that included the true pattern. Even so, that was well below the score of 534 cm⁻³ with shifts switched off.

One pattern showed why coverage alone can mislead. For shifts centered near 113 nm, allowing other patterns covered 40 of 42 changes, up from 31 with shifts off. But the intervals grew from 39 to 198 cm⁻³ wide on average. Their mean score worsened from 176 to 235 cm⁻³, with too much uncertainty to tell which fit would do better on new cases. These four constructed patterns tell us little about how often such shifts occur in real clouds.

## Which measurement helps depends on the ascent

Predicting the right outcome is different from covering the exact change. We classified changes within ±20 cm⁻³ as unresolved and larger changes as a gain or a loss. The smooth model’s most probable class was correct in 44% of cases with bulk readings and 52% with the nitrate share. The Brier score compares the probabilities assigned to all three outcomes with the actual outcome. A confident mistake costs more. The mean score rose from 0.672 to 0.748 despite the gain in correct calls, but the paired 95% interval for the difference included zero (−0.015 to +0.172). The evidence for a loss of interval coverage was stronger.

With shifts allowed, a second CCN reading beat the nitrate share at a fixed ascent speed. In 192 additional clouds with unknown updrafts, both readings together gave the lowest score.

| Added to bulk readings | Brier score at 1 m/s | Brier score at hidden speeds of 0.7–1.3 m/s |
| --- | ---: | ---: |
| Nothing | 0.645 | 0.619 |
| Nitrate share | 0.598 | 0.468 |
| CCN at 0.18% | 0.458 | 0.503 |
| Both | 0.471 | 0.427 |

We chose 0.18% after screening simulated shifts. A different ascent changes the peak supersaturation and the sizes that activate. At variable speeds the difference between the individual readings was too small to rank them reliably. The two columns also use different training populations. [Paired uncertainty and the measurement model](replay.md#what-the-readings-constrain)

## With few simulations, the comparison method matters

Partridge and colleagues inferred particle properties. We asked a narrower question. Given the same number of simulations, which method best predicts the probabilities of droplet loss, little change or gain?

A neural network learned the distribution of droplet changes directly from noisy readings. A Gaussian process used the known particle properties to interpolate between simulations, then weighted the results by how closely the readings matched. The simplest method weighted the original simulations directly.

With 32 paired histories, the network beat direct weighting on all four sets of readings but lost to the Gaussian process by 0.014 to 0.042 Brier points. Look at the first pair of marks in each panel. Below zero favors the network. Above zero favors the comparison method.

![At 32 histories, all four network comparisons with direct weighting fall below zero and all four comparisons with Gaussian-process weighting lie above zero. From 128 histories onward the intervals for the Gaussian process include zero.](../../../images/partridge-inversion/budget.webp)

The bars show paired 95% bootstrap intervals over simulation libraries and 448 test cases. From 128 histories onward, the differences between the network and the Gaussian process were too small to resolve. The methods shared a [forward simulation budget](replay.md#how-the-methods-shared-a-budget). Actual computing times varied.

This test concerns the distribution of one droplet change. We evaluated the network’s fitted probabilities directly. We did not compare samplers for recovering the original particle population. [Silva et al. (2021)](https://doi.org/10.5194/gmd-14-3067-2021) studied a separate use of machine learning, predicting activation from known aerosol and atmospheric conditions.

## Test the missing size information

Split the same aerosol before ascent. Fit the smooth model using bulk readings and the nitrate share. Reserve water uptake at several dry diameters from 100 to 145 nm and CCN counts at 0.16%, 0.18% and 0.20% for independent checks. If the particles came from an evaporated cloud, treat them as the starting population for the next ascent.

Check for nitrate loss in the sampling lines and counter first. [Romakkaniemi et al. (2014)](https://doi.org/10.5194/amt-7-1377-2014) found that evaporation shifted the critical size of ammonium nitrate particles by 10–15 nm in a CCN counter. The shift for our mixed particles is unknown. If the smooth model misses both the uptake and counter readings beyond their uncertainties, test whether allowing shifts predicts those readings better. A separate ascent with a measured updraft and a volume-proportional control would test the droplet change itself.

[Download the data](../../../../website/public/study-data/partridge-inversion/figure-data.zip) · [Reproduce the calculations](replay.md)
