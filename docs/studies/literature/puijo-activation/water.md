# Competition for water left 61–70% of the simulated droplet gain at Puijo

Making the less hygroscopic particles easier to activate had a cost for their neighbors. In simulations of the 11 October 2014 cloud, newly growing droplets consumed water vapor that would otherwise have helped other particles activate. Giving every particle the water uptake of the more hygroscopic group still produced 42–58 extra droplets per cm³. The same change produced 66–84 extra droplets per cm³ when we imposed the original humidity history. Both comparisons kept the dry sizes, particle numbers and ascent speeds fixed.

## The published calculation gave a median gain of 15.5% at fixed peak supersaturation

Väisänen and colleagues asked how the less hygroscopic particles at Puijo affected cloud droplet number. They inferred the peak supersaturation of each cloud hour from the observed size dependence of activation. They then calculated what would happen at that same peak if every particle had the growth properties of the more hygroscopic group. [Väisänen et al. (2016), Sections 2–3 and Figure 5](https://acp.copernicus.org/articles/16/10385/2016/acp-16-10385-2016.pdf#page=10)

The largest changes in water uptake tended to produce the largest percentage gains. The absolute gain also depended on how many particles were available. We digitized all 26 hourly predictions from Figure 5. Their median relative gain was 15.5% and the largest was 67.4%. The median agreed with the published line to 0.06 percentage points, within our reading tolerance of 0.23 points.

![Across 26 published cloud hours, the relative droplet gain tended to increase with the change in mean growth factor. The absolute gain varied widely.](../../../images/puijo-activation/fixed_peak.webp)

*Each point represents one calculation by Väisänen et al. Dashed lines mark the medians of the digitized points. Growth factor is wet diameter divided by dry diameter at 90% relative humidity.*

The authors’ plotted hours have no time labels. For the four events with published dates, we tested whether the two group means in Table 1 could stand in for the full hourly growth distributions. On 11 October, fitting one peak to the archived size dependence gave 0.223% supersaturation. This predicted 92 droplets cm⁻³ before the change and 150 afterward. The starting count fell well short of the published 135 cm⁻³. We therefore required a parcel simulation to reproduce the original cloud before interpreting the gain. [Table 1 and data availability](https://doi.org/10.5194/acp-16-10385-2016) · [Puijo station archive](https://doi.org/10.5281/zenodo.13358529)

## Only 11 October met all three inlet checks

The tower sampled air through a heated inlet that included evaporated droplet residues and a second inlet that removed droplets. Their difference estimates how many particles entered droplets. The instruments switched inlets every six minutes for dry size distributions and every 24 minutes for hygroscopic growth. Changes in the air between samples can therefore affect both estimates.

We initialized parcels with the archived particle counts and temperature for each event. Each parcel rose 100 m from 99% relative humidity at a constant speed. We varied the proportion of air following each ascent speed to represent partial activation within a size group. The model counted particles with final wet diameters of 1–40 µm per initial cm³ of air, approximating the two inlet cuts.

First we required the count to agree within 15% and all four group fractions at 120 and 150 nm within five percentage points. We then compared the best remaining mixtures with eight archived dry-size bins between 80 and 200 nm. Only 11 October kept every bin within five points. These tolerances define the scenarios we retained. The measurements share instruments and sampling periods.

| October 2014 | Published activated number (cm⁻³) | Smallest possible error in the worst of eight bins |
| --- | ---: | ---: |
| 8 | 781 | 10.3 percentage points |
| 11 | 135 | 1.2 percentage points |
| 13 | 158 | 17.2 percentage points |
| 20 | 69 | No mixture met the first two checks |

The failure on 20 October was specific to particle type. Even after relaxing the 150 nm checks, mixtures matching the count and both 120 nm fractions activated at most 18% of the less hygroscopic 150 nm particles. The inlet estimate was 34%. The following bounds therefore describe 11 October.

## The original high-growth group lost 9–14 droplets per cm³

We assigned each low-growth particle the hygroscopicity of the high-growth group at its own dry diameter. First we replayed the entire original pressure, temperature and humidity history, allowing time for droplets to grow. Then we let condensation deplete vapor and release heat during the same ascent. The average of the parcel peak supersaturations fell by 0.036–0.046 percentage points relative to the original cloud.

The converted group gained 53–69 droplets cm⁻³. Some of the original high-growth particles now missed the activation threshold, offsetting that gain. In the right panel, the change for those particles lies entirely below zero.

![At left, modeled activation follows the observed rise with dry diameter. At right, the original high-growth group loses droplets as converted particles compete for water.](../../../images/puijo-activation/october11.webp)

*The left panel compares one mean growth factor per group with two values per group. The right panel spans compatible ascent mixtures for the refined single-mean calculation. Each bar has its own extrema, which can occur for different mixtures.*

For each mixture, we divided the net gain with water competition by the gain with that same mixture’s original vapor history. On the refined grid of 199 ascent speeds and eight subdivisions per dry-size bin, the cloud retained 61–70% of the gain.

To check the bounds, open `constraints/spectrum_mechanism.csv` in the [study archive](replay.md). Select the `dense` scenario with `spectrum_allowance` of 0.05. The `N` row reports 60.9% and 70.0% in `min_pct_retained` and `max_pct_retained`. Dividing the minimum net gain (41.9 cm⁻³) by the minimum `replay_gain` (66.4 cm⁻³) gives 63.1%. That calculation pairs two separately minimized gains and misses the lower bound.

Counting particles that exceeded their critical wet radius instead of using the inlet cuts gave a similar net increase of 42–57 cm⁻³.

## The size distribution of the low-growth group controls how many droplets can be gained

The largest uncertainty in this comparison came from assigning particle properties beyond 120 and 150 nm. In the central calculation we interpolated between those diameters and carried the nearest measured properties outward. With a common ten-point allowance on the eight inlet bins, reducing the low-growth fraction at the edges left fewer particles to convert. Lowering both growth factors increased the possible gain. The following tests changed one input at a time on a common, coarser grid.

| Assumption on 11 October | Additional droplets with water competition (cm⁻³) |
| --- | ---: |
| Central calculation on the sensitivity grid | 42–65 |
| Half the assumed low-growth fraction at 80 and 200 nm | 30–44 |
| Both growth factors reduced by 4.5% | 65–88 |
| Both growth factors increased by 4.5% | 37–49 |
| Starting pressure of 94 or 100 kPa instead of 97 kPa | 41–65 |

The original high-growth group lost droplets across these tests. Resolving the magnitude would require the growth distribution outside the two measured diameters and the ascent history of the sampled air. The [composition calculations](chemistry.md) test whether the feedback survives a change in salt chemistry. The [ascent reconstruction](ascent.md) uses the tower winds and a nearby cloud-base record to constrain the air paths.

[Study overview](index.md) · [Data and reproduction](replay.md)
