# How many cloud droplets could ragweed fragments add?

![Two modeled populations of ragweed fragments with the same dry sizes and bulk water uptake raise the droplet count in clean air by 2.9% and 6.2%.](../../../images/ragweed-ccn/toc.svg)

[Matthews and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC10863449/) estimated that one giant ragweed pollen grain can release 170,000 fragments in humid air. How many would grow into cloud droplets? We gave a simulated parcel the fragments from 100 grains per cubic metre. After 100 m of steady ascent at 0.4 m/s in clean air, Particula predicted 2.91% more droplets for one population and 6.19% more for another. The two populations had identical dry sizes and the same overall capacity to take up water. They differed in which sizes carried the most water-attracting material. When the fastest ascent came first, both populations raised droplet counts by more than 5%. The chamber measurements leave open how many fragments reach a cloud.

## Two experiments count different parts of a grain

Cloud models need to know how many particles a ruptured grain supplies. [Matthews et al. (2023), Fig. 3 and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC10863449/) measured dried particles leaving a chamber. They estimated the number per grain from particle counts, flower counts, pollen production and an assumed 70% rupture fraction. [Stone et al. (2021), sections 3.2–3.3](https://doi.org/10.1007/s10453-021-09702-x) measured 147 airborne fragments by electron microscopy in a separate experiment. They asked how many pieces of those sizes would fill a grain. Small fragments could pass through their filter.

We recovered both estimates from the authors’ intermediate data. The difference between them matters because many small pieces can occupy very little of a grain.

| Fragments per grain | Published | Reconstructed |
|---|---:|---:|
| Microscopy, all sizes | 1,400 | 1,384 |
| Microscopy, above 600 nm | 380 | 377 |
| Chamber, above 95% relative humidity | 170,000 ± 130,000 | 174,071 ± 130,178 |

*The microscopy calculation fills a 17.7 µm sphere. For the chamber we report the mean and sample standard deviation of 14 estimates from [Table S5](https://ndownloader.figshare.com/files/40340702). Each of seven samples has two estimates that share the same particle count.*

## How many particles left the chamber?

The published example trace gives a much smaller inventory than the sample totals if we use the airflow from an earlier experiment. We digitized the giant ragweed trace in [Fig. 3a](https://pmc.ncbi.nlm.nih.gov/articles/PMC10863449/) and multiplied each concentration by the air volume passing during its interval. At the [earlier live oak flow](https://oaktrust.library.tamu.edu/server/api/core/bitstreams/a9b6e1b8-45c0-439b-8312-d132e8cbeb01/content#page=34) of 3.402 L/min, that gives 38.6 million particles in 18 hours. Varying the line position and filling obscured sections gives 19.5–92.5 million. Table S5 lists 1.2–3.4 trillion particles per high-humidity sample.

Outlet concentrations rose during each fan period. The optical instrument in Fig. 3d also saw larger particles. Their apparent share more than doubled from the first period to the second, so a single conversion between the instruments would miss that change.

![During three fan periods the counter concentration rises. The nominal optical share rises from 0.28% in the first period to 0.67% in the second and then falls to 0.58%.](../../../images/ragweed-ccn/chamber.webp)

*Left, the visible counter trace and a band spanning alternative readings. Right, the mean optical concentration at nominal diameters of 350–598 nm divided by the counter mean. Whiskers vary the optical color selection and the counter reading.*

No run identifier links the trace to a Table S5 sample. The flow, time weighting and fraction of released particles recovered at the outlet remain uncertain. Even the upper reading paired with the smallest inferred number of ruptured grains (5.93 million) would supply only 0.0016 counter particles/cm³ at 100 grains/m³. A 5% increase in our steady clean parcel takes 5.64 extra droplets/cm³. This [outlet calculation](methods.md) illustrates the scale of the uncertainty. We keep the authors’ reported yield for the cloud experiment.

## Two populations pass the same two activation tests

We filled a grain with the microscopy sizes and enough small fragments to give 170,000 particles in the nominal 10–1,000 nm counter range. The added particles occupy only 3.05% of the dry volume. Half the added number and half the added volume have a low capacity to take up water (κ = 0.08) and the rest a higher capacity (κ = 0.24). Both populations have an average κ of 0.16 by dry volume, based on a [birch pollen proxy](https://acp.copernicus.org/articles/25/183/2025/).

At the assumed delivery of 100 grain equivalents/m³, the counter range alone contributes 170,000 × 100 = 17 million particles/m³, or **17 particles/cm³** at the start of ascent. The model also carries larger fragments outside that range. Dividing the final droplet gain by 17 would mix two air volumes and would include the change in droplets on background particles. To estimate the fraction that grew into droplets, track the same fragment sizes in both counts and express them per unit mass of dry air.

We reassigned those materials across sizes while requiring equal counts of cloud condensation nuclei (CCN) at 0.20% and 0.50% supersaturation. Supersaturation tells us how much water vapor exceeds saturation. At 0.33%, near the maximum in the steady parcel, we chose the assignments giving the fewest (A) and most (B) CCN. B gave more than twice as many, 50% of the channel count compared with 24% for A. The CCN counts at all three settings are equilibrium predictions.

![A and B agree at 0.20% and 0.50% supersaturation. At 0.33% they yield 40,169 and 85,137 CCN per grain. Population B needs fewer delivered grains for a 5% droplet increase.](../../../images/ragweed-ccn/pair.webp)

*Left, potential CCN in the counter range. Right, CUDA simulations of steady ascent in clean air. Lines join tested amounts. One delivered grain equivalent supplies all the modeled fragments of one ruptured grain, including the larger particles. The vertical line marks 100 equivalents/m³. The 5% crossing falls between 150 and 190.5 equivalents/m³ for A and between 80 and 90 for B.*

Growing fragments also consume water that other particles could use. In a refined Particula calculation, droplets on B fragments contributed 8.54/cm³, while the count on background particles fell by 1.56/cm³. The net increase was 6.98/cm³. A added 4.17/cm³ and displaced 0.89/cm³, leaving a gain of 3.28/cm³. We counted droplets with wet radii of at least 2 µm in the final air volume.

## The same mean speed gave three answers

We chose a 5% increase as a practical comparison for designing a measurement. Both populations cleared it when the air rose fastest early. Only B cleared it during steady ascent. Neither did when the fastest ascent came last. Each parcel rose 100 m in 250 seconds. We compared each with a parcel following the same motion without fragments.

| Speed in successive thirds of the time (m/s) | Without fragments (droplets/cm³) | Gain with A | Gain with B |
|---|---:|---:|---:|
| 0.8, 0.2, 0.2 | 144.06 | 5.24% | 5.97% |
| 0.4, 0.4, 0.4 | 112.84 | 2.91% | 6.19% |
| 0.2, 0.2, 0.8 | 108.71 | 2.37% | 4.80% |

*Refined Particula calculations with 100 grain equivalents/m³. The control count changes with the motion. The 5% line is a choice for this study.*

The early burst raised peak supersaturation in A from 0.339% in the late case to 0.474%. More fragments could grow past the counting radius. A cleared 5% by only 0.24 percentage points early, and B fell short by 0.20 points late. In a separate test with a continental background, 65 of 840 runs with a pause reached 5%. All 65 assumed a very narrow range of fine sizes. The [velocity and size tests](ascent.md) show where those distinctions hold.

## Measure the delivered particles and the updraft together

First match the flow log, time-stamped particle counts and grain estimates for one rupture run. Release a known pulse of 100 nm tracer particles at the source to measure recovery at that size. Then split the dried outlet between a size spectrometer and a CCN counter. At 0.33% supersaturation, A and B predict activation of 24% and 50% of the particles in the counter range. Agreement at the two outer settings would leave that difference hidden.

A cloud experiment could use the measured outlet distribution and record vertical speed throughout the ascent. Replaying the early and late speed histories would test whether the measured population responds as strongly as the model predicts. Until the delivered dose is known, the calculations describe what a given supply could do in a parcel.

## Explore the calculation

[Calculate the net droplet gain](activation.py), [check the chamber and particle assumptions](methods.md) or [compare the ascent histories](ascent.md). The [data and replay guide](data.md) includes the figure tables, source measurements and simulation commands.
