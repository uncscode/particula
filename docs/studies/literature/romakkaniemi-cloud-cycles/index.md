# Nitric acid added droplets until a much weaker updraft reversed the gain in some parcels

![In 49 simulated pairs, nitric acid reduced droplet counts by over 3% in zero cases at full or half speed, 13 at quarter speed and 29 at 15% speed.](../../../images/romakkaniemi-cloud-cycles/toc.svg)

Can nitric acid leave a later cloud with fewer droplets? [Romakkaniemi and colleagues](https://doi.org/10.5194/acp-6-1627-2006) predicted 22 fewer droplets per cm³ in a third, slower cloud. Our replay missed that loss. Counting whole size classes gave a tie, and interpolating at the cutoff gave four more droplets per cm³. We then followed 512 simulated air parcels, each with and without nitric acid. We counted droplets wider than 2 µm at cloud top per cm³ of starting air. Nitric acid increased the count through three clouds at a steady updraft. Of 305 pairs with a slower fourth cloud, 66 lost more than 3% relative to their acid-free twin. All 66 rose at less than half the earlier speed. In a separate test, averaging over four speeds erased most of the reversals.

## The published third cloud lost about one size class of droplets

During ascent, water condenses on particles. Some grow into droplets large enough to sustain further growth. Dissolved sulfur dioxide can oxidize to sulfate, which stays on the particles after evaporation. With nitric acid, more droplets can share the sulfate. Particles near the next cloud’s activation threshold may then receive less sulfate and need higher humidity to activate.

In [Table 3 and Figure 6](https://acp.copernicus.org/articles/6/1627/2006/acp-6-1627-2006.pdf#page=7), the authors placed the activation boundary one class higher with nitric acid. They also linked rising particle acidity to reduced nitric acid uptake. We repeated both updraft sequences with a closed parcel model that uses Particula’s water growth equations and adds gas exchange and aqueous chemistry. The table shows runs with sulfate production enabled. Each arrow leads to the next cloud in the same parcel.

| Updrafts (m/s) | HNO₃ (ppb) | Published droplets (cm⁻³) | Interpolated replay (cm⁻³) |
| --- | ---: | ---: | ---: |
| 0.1 → 0.2 → 1 | 0 | 118 → 133 → 337 | 128 → 145 → 371 |
| 0.1 → 0.2 → 1 | 1 | 149 → 184 → 436 | 164 → 184 → 413 |
| 1 → 0.2 → 0.1 | 0 | 337 → 337 → 267 | 385 → 373 → 265 |
| 1 → 0.2 → 0.1 | 1 | 436 → 387 → 245 | 469 → 429 → 269 |

To see when the predictions diverge, compare the last two rows **one cloud at a time**. Subtract the count at 0 ppb from the count at 1 ppb. As the updraft slowed from 1 to 0.2 to 0.1 m/s, the published differences were +99, +50 and −22 droplets per cm³. The replay gave +84, +56 and +4. The gain shrank in both sequences, but only the published difference crossed below zero in the third cloud.

The replay made 144.5 and 278.3 parts per trillion of sulfate in the first two slowing cycles without nitric acid, close to the reported 150 and 280. The sulfate total does not tell us which particles received it.

Even before the final ascent, the replay differed from the paper. Without sulfate production the second cloud formed 195 and 277 droplets per cm³ without and with nitric acid, compared with the published 166 and 245. In the third cloud, adding nitric acid raised the replay count by 37 per cm³ without sulfate production. With sulfate production, the same size classes cleared the cutoff in both runs. Counting each of those classes in full gave 264.89 per cm³ in each run. [Interpolating across the 2 µm boundary](reproducibility.md#sulfate-production-agreed-more-closely-than-droplet-counts) resolved a gain of 4.25 per cm³.

The replay did recover one part of the proposed mechanism. In the class starting at 97 nm, particles with nitric acid carried 12% less sulfate per particle after two cycles and were smaller when dry (172 versus 179 nm). Yet at the third cloud top they reached 7.17 µm wet diameter, compared with 3.06 µm without nitric acid. Both exceeded the 2 µm cutoff. The next smaller class fell below it in both runs. Smaller dry particles alone did not predict fewer droplets.

The [estimated population of the class near 98 nm](reproducibility.md) was 21–23 particles per cm³, enough to account for the size of the published difference. Moving the size boundaries changed the answer most at the coarser resolution. At roughly the paper’s class width, counting whole classes gave zero or about 23 extra droplets per cm³. Finer classes narrowed the range to about 5–9 extra droplets. Neither grid reproduced the published loss.

![Across eight grid positions, whole-class differences range from zero to plus 23 at 33 central classes and plus 5 to plus 9 at 160. The published difference is minus 22.](../../../images/romakkaniemi-cloud-cycles/edges.webp)

*Each row spans eight shifts of one eighth of a class. Squares interpolate at 2 µm wet diameter. Circles count whole classes. The dashed line marks the published difference. The similarity between one class and the reported loss cannot identify the cause of the discrepancy.*

## Only strongly weakened updrafts produced losses above 3%

We varied particle sizes, temperature, cloud depth and gas concentrations across 512 pairs. Each pair started with the same particles and gases except for nitric acid. The first three clouds rose at the same speed, between 0.1 and 2 m/s. The fourth rose at 0.05–2 m/s. We included collisions and oxidation by both peroxide and ozone.

Nitric acid increased droplet counts in all three steady cycles and in all 207 faster fourth clouds. In the 305 slower fourth clouds, 66 losses exceeded 3% of the corresponding acid-free count. The largest speed ratio among those losses was 0.466. The triangles in the top panel show the absolute losses. The lower panel shows how much the reference count varied.

![All 66 large losses lie left of the half-speed line. Acid-free counts vary from about 92 to 1,208 droplets per cubic centimetre.](../../../images/romakkaniemi-cloud-cycles/response.webp)

*Each point represents a simulated pair. The horizontal axis is logarithmic. Triangles mark losses over 3%, a working tolerance for grid sensitivity. Of the 66 pairs, the median loss was 48 droplets per cm³, or 16% when calculated pair by pair.*

The apparent speed limit depends on the definition of loss. Counting every decline gives 71 pairs, including one at 0.518 of the earlier speed. Requiring losses above 5% leaves 63 pairs, all at ratios below 0.35. Half speed describes this sample under the 3% rule. It is not a physical threshold or an estimate of atmospheric frequency.

## The peak humidity fell even when droplet counts rose

Nitric acid lowered peak supersaturation in **all 512 pairs**, including the 446 without a loss above 3%. The direction of the humidity change alone cannot identify a reversal. We also disabled collisions for 35 of the 66 reversals. All 35 persisted, so collisions were unnecessary in those cases. They could still change the size of a loss.

The fraction of particles that form droplets can fall even as droplet counts rise. In pair 71, nitric acid increased the droplet count from 174 to 204 per cm³, but the surviving population grew from 443 to 540 per cm³. The fraction therefore fell from 39.3% to 37.9%. Across the design, that fraction fell by more than 3% relative to its acid-free value in 79 pairs. Of the 13 additional pairs beyond the 66 count losses, nine had more droplets and four had count losses of 3% or less. The [paired calculation](compare.py) compares both denominators.

## A quarter-speed ascent reversed the gain in 13 of 49 histories

We screened a separate set of 1,536 simulations against ranges from the HCCT-2010 hill cloud campaign in Germany. We kept 49 whose initial screening cloud with nitric acid met all three criteria for droplet count, pH and sulfate growth. [Recomputing acidity throughout the first cloud](reproducibility.md#updating-acidity-selected-the-same-49-of-1536-parcels) selected exactly the same 49 histories. Four additional parcels passed the pH test, but all four formed too many droplets.

Using the original trajectories, we varied only the final speed within each pair. The median droplet difference turned negative at 15% of the earlier speed. Look at both the changing acid-free baseline and the number of pairs that lost droplets.

| Final speed | Median without HNO₃ (cm⁻³) | Median paired change (cm⁻³) | Median paired change (%) | Loss over 3% |
| ---: | ---: | ---: | ---: | ---: |
| 100% | 126 | +58 | +48.6 | 0/49 |
| 50% | 119 | +46 | +32.9 | 0/49 |
| 25% | 103 | +13 | +11.6 | 13/49 |
| 15% | 87 | −7 | −10.7 | 29/49 |

At fixed depth, the quarter-speed ascent also takes about four times as long. This allows more time for gas exchange, oxidation and collisions. Six of the 22 quarter-speed cases at or above 0.03 m/s still lost over 3%. The very slowest ascents were therefore unnecessary for a reversal.

## A gain can survive removal of nitrate and nitric acid gas

What did the first three clouds leave behind? We restarted the fourth ascent after selectively removing gas or particle nitrate. The same-speed gain persisted even after both removals. At quarter speed, that treatment left a median loss of 26%.

| Treatment before cloud four | Same speed | Quarter speed |
| --- | ---: | ---: |
| Keep gas and particles | +48.7% | +11.5% |
| Remove HNO₃ gas | +44.2% | −14.0% |
| Also remove particle nitrate and associated ammonium | +36.5% | −25.7% |
| Add HNO₃ only for cloud four | +4.3% | +8.6% |

*Entries are medians of paired changes relative to a restart without nitric acid. The last row starts from the acid-free history. Restarts suppress new sulfate production and collisions. Each median describes a separate distribution, so subtracting columns or rows cannot partition the gain.*

To isolate each removal step, we subtracted treatments **within each history** before taking the median. At quarter speed, keeping particle nitrate and its associated ammonium after removing HNO₃ gas added 5.0 percentage points relative to stripping both. Keeping HNO₃ gas as well added a further 13.8 points at the median, but lowered the response by more than three points in three histories. At full speed the corresponding median increments were 0.2 and 0.7 points.

All 49 full-speed restarts retained a gain above 3% after both removals. They still carried the sulfate distribution, surviving particle numbers, insoluble material and water left by earlier clouds. This comparison cannot assign the gain to sulfate alone. It does show why more droplets in a later cloud are insufficient evidence that nitrate survived.

## Averaging four speeds left one reversal in 49 histories

We gave the four tested speeds equal weight within each history. We averaged the four droplet counts with nitric acid and the four without it before comparing the two averages. Only one of 49 histories still lost over 3%, down from 13 at quarter speed alone. This calculation mixes separate ascents. It does not simulate a changing wind within a cloud or use measured frequencies.

The campaign sampled hill clouds at one site. It supplied neither repeated histories nor an acid-free twin. The modeled acid-free cloud had a median pH of 5.6, above the campaign range of 3.6–5.3. At 15% speed, 42 of 49 updrafts were below 0.03 m/s.

A useful next test would average each pair over a measured distribution of vertical velocities. If that removes the quarter-speed losses, the reversals may depend on prescribing a single weak updraft. Until then, interpreting a higher droplet count as evidence of retained nitrate requires independent measurements of sulfate by particle size and of the gases available on the next ascent.

[Methods, source data and replay instructions](reproducibility.md) · [Download all figure tables](../../../../website/public/study-data/romakkaniemi-cloud-cycles/figure-data.zip)
