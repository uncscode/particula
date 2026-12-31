# A guided regression missed 27 large droplet losses in simulated clouds

![Of 212 large simulated losses at saturation onset, ordinary ridge missed all, guided ridge missed 27, and a 65-class parcel missed none.](../../../images/silva-emulator/toc.svg)

Can a fast model tell us which cloud simulations to skip?
Silva et al. showed that a physical estimate improved a regression’s prediction of the fraction of aerosol particles that activate.
We reproduced that improvement and asked a different question with Particula.
Could a new regression flag cases where more particles could activate at fixed supersaturation, yet fewer droplets grew past 2 µm in rising air?
When nitrate uptake began at saturation, the regression missed 27 of 212 large decreases.
A parcel model that grouped neighboring particle sizes kept all 212.
It also kept all 63 large decreases in a later test on the same aerosol population, though six predictions were within 0.005 droplets/cm³ of zero.
With measured particle sizes and prescribed composition, the smaller model got all eight directions right. None of those eight simulations produced a large loss, so the question of safe exclusion remains open.

## Physical guidance lowered the average error in activation

[Silva et al. (2021)](https://doi.org/10.5194/gmd-14-3067-2021) sought an affordable way to represent cloud formation in large atmospheric models.
Their reference was the fraction of particles whose critical supersaturation fell at or below the peak in a Pyrcel simulation.
Ordinary ridge regression predicted that fraction directly.
Guided ridge predicted a correction to the Abdul-Razzak and Ghan (ARG) estimate using the same environmental and aerosol inputs plus ARG’s peak and activated fraction.

We repeated the linear comparison in their Figures 2 and 3 using the [archived simulations](https://doi.org/10.5281/zenodo.4319145).
Across 3,999 test cases, guidance cut mean squared error by about a factor of eleven.
The benefit depended on the comparison.
Among the 940 cases with less than 10% activation, ARG alone gave a smaller mean absolute error than the unbounded correction.

| Predictor | Published mean squared error | Recalculated | Mean absolute error below 10% activation (percentage points) |
|---|---:|---:|---:|
| Ordinary ridge | 0.046 | 0.04621 | 23.38 |
| ARG alone | 0.007 | 0.00722 | 3.57 |
| ARG-guided ridge | 0.004 | 0.00426 | 4.12 |

The last column is our analysis. Silva et al.’s Figure 4 shows neural networks.
Their more flexible models generally gained less from guidance.
[Ghosh et al. (2025)](https://doi.org/10.5194/gmd-18-4899-2025) also showed that changing ARG constants reduced bias for narrow aerosol modes.
Neither average error nor average bias tells us which paired changes a screen would miss.

## A predicted gain can hide a large droplet loss

A cloud condensation nucleus (CCN) counter holds supersaturation fixed.
In a rising parcel, growing droplets compete for water and change the supersaturation that other particles experience.
We compared each nitrate treatment with a sulfate control at the same ascent speed.
We counted droplets wider than 2 µm after 100 m of ascent.
A **large loss** meant more CCN at 0.02% supersaturation but over 100 fewer droplets per local cm³.
We chose 100 as a screening threshold.

We fitted two new regressions to 128 separate, single-mode Particula simulations.
One learned the droplet count relative to initial particle number.
The other corrected an equilibrium estimate based on a prescribed peak supersaturation.
This second model used a simpler estimate than ARG.
Both faced a population with size-dependent composition and 15,295 particles/cm³, beyond Silva et al.’s training maximum of 10,000.
Only a predicted decrease triggered a detailed calculation.

The comparison below shows where the rule failed.
In the shaded region, a point on or above the horizontal line means the screen would discard a large loss.
The smaller parcel retained competition for water and sent every such loss for checking.

![Across development cases with increased CCN, 27 crosses appear above zero in the shaded loss region for guided ridge. None appear there for the 65-class parcel.](../../../images/silva-emulator/screen.webp)

*Each point compares treatment and control. The diagonal marks exact agreement. The dashed line marks a loss of 100 droplets/cm³ in the 513-class reference.*

## Five more losses entered development before the later test

The first 660 cases varied nitrate amount, its distribution across dry sizes, and ascent speed.
All 27 misses occurred when the allocation moved one-quarter or halfway toward the chosen size preference.
The first 23 cases with earlier uptake informed our choice of resolution.
They added five large losses, so the same 27 misses count against **212 losses at saturation onset** and **217 in all of development**.

| Cases | Large losses | Missed by ordinary ridge | Missed by guided ridge | Missed by 65 classes |
|---|---:|---:|---:|---:|
| Uptake at saturation (660) | 212 | 212 | 27 | 0 |
| Earlier uptake in development (23) | 5 | 5 | 0 | 0 |
| Later cases with earlier uptake (284) | 63 | 63 | 0 | 0 |

How often would guided ridge have discarded a large loss at saturation onset?
Start with the 212 cases in the first row that the detailed parcel identified as large losses.
The regression sent 185 for further calculation and missed 27, or 12.7% of those losses.
Across all 660 saturation-onset cases, those same 27 misses account for 4.1% of the runs.
The 3,999 activation predictions above measure a different outcome and contribute no cases to either count.

We fixed the 65-class choice before running the next 284 cases.
They followed the design order and covered only part of the earlier-uptake grid.
Uptake timing and efficiency changed together relative to the saturation cases.
The aerosol population and sulfate controls stayed the same.

## The later test covered six original misses, and all six fell below the cutoff

Why did guided ridge miss no large losses in the later test?
We matched each later case to the same nominal dose, ascent speed, size preference, and redistribution weight at saturation onset.
Of the 27 original misses, 21 fell outside this subset.
The other six no longer met the large-loss definition under the changed uptake conditions.

Of 87 large losses in the matched saturation cases, 58 remained large and 29 dropped below the criterion.
Five new cases crossed into the group, giving 63 later losses.
The regression stayed fixed. The later test gave it a different set of losses to detect.

At the chosen threshold both screens caught all 63.
Counting every decrease reveals a difference.
Guided ridge requested 120 detailed treatment runs and missed six of 90 decreases, the largest 64.5 droplets/cm³.
The smaller parcel requested 118 runs and kept all 90 decreases.
Its 28 mistakes all cost extra calculations.

## Rounding can turn six warnings into zeros

The 65-class parcel flagged six later losses with predicted decreases smaller than 0.005 droplets/cm³.
The detailed model lost 109 to 163 droplets/cm³ in those cases.
A strict sign check works on the saved values, but a reader using rounded output could discard all six.

We repeated the decision after rounding only the predicted change to the nearest 0.1 droplets/cm³.
The table counts detailed treatment runs requested and large losses missed.

| Rule for the 65-class prediction | Development runs | Missed of 217 | Later runs | Missed of 63 |
|---|---:|---:|---:|---:|
| Check decreases at full precision | 284 | 0 | 118 | 0 |
| Check only rounded decreases | 224 | 2 | 64 | 6 |
| Check rounded decreases and zeros | 284 | 0 | 119 | 0 |

Sending rounded zeros for a detailed check recovered every large loss at the cost of one extra run relative to the original rule.
This retrospective test measures sensitivity to a reporting choice. It cannot tell us how accurately the smaller parcel resolves a tiny change.

## Finer size grids reduced average error but still moved losses across the cutoff

Combining adjacent sizes preserved particle number, dry volume, and volume-weighted hygroscopicity.
It also smoothed differences in composition.
Across 683 development cases, going from 33 to 65 to 129 classes reduced mean absolute error in the paired change from 143 to 71 to 50 droplets/cm³.
The number of wrong signs fell from 37 to 22 to 12.
All three resolutions kept every large loss. The 65-class screen did miss one decrease of 7.9 droplets/cm³. Even at 129 classes, the largest absolute error was 213 droplets/cm³.

A separate refinement check explains why the cutoff deserves scrutiny.
For one allocation, changing how neighboring sizes were paired moved a loss from 117 to 58 droplets/cm³.
The direction survived, but its classification changed.
In another pair, two allocations with equal CCN at 0.02% gave opposite changes across four numerical representations.
Both lost droplets when we raised the wet diameter threshold to 3 µm.
The size threshold defines the question the screen answers.

## The smaller parcel caught two losses on a new size distribution

We then built a different population with two peaks in dry particle size.
We made particles below 170 nm less hygroscopic and larger particles more hygroscopic.
This idealized change tests transfer of the grouping rule without assuming a nitrate history.

The 513-class calculation gained 57 CCN/cm³ but lost 430 droplets/cm³ at 1 m/s and 1,623 at 2 m/s.
The 65-class screen caught both losses, predicting decreases of 550 and 1,661 droplets/cm³.
At the lower speed it overstated the loss by 120 droplets/cm³, more than the screening threshold itself.
Two clear losses tell us little about performance near zero or in measured air.

## Measured size spectra gave four decreases and four increases

We applied the same change in hygroscopicity to two [Mount Helmos summit samples](../helmos-activation/index.md) and two [Williams Flats smoke transects](../williams-flats-smoke/index.md).
We chose the spectra and speeds before running the parcels.
The measured inputs describe particle sizes and counts. The imposed composition and weather let us compare models under common conditions.

The grouped parcel flagged all four simulated decreases and correctly identified four increases.
**None of the eight reference calculations lost more than 100 droplets/cm³.**
This test can tell us whether the screen got the direction right. It gives no estimate of how often the screen catches a large loss.

![At both speeds the reference and grouped model predict losses for the two summit spectra and gains for the two smoke spectra. The largest disagreement occurs in younger smoke at 1 m/s.](../../../images/silva-emulator/measured.webp)

*Circles show the detailed model and squares the grouped screen. The panels use different horizontal scales. The dashed line marks a loss of 100 droplets/cm³. Dates identify summit samples and hours indicate the estimated smoke age. Adapted from [Foskinis et al.](https://doi.org/10.16904/envidat.537), [NASA FIREX-AQ](https://doi.org/10.5067/ASDC/FIREXAQ_Aerosol_AircraftInSitu_DC8_Data_1), and Particula contributors. [Data and attribution](../../../../website/public/study-data/silva-emulator/measured.zip) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)*

The detailed model lost 34–70 droplets/cm³ for the summit spectra and gained 622–2,094 droplets/cm³ for the smoke spectra.
For the younger smoke at 1 m/s, grouping overstated the gain by 645 droplets/cm³.
The summit and smoke inputs differ in concentration, instrument, and size coverage. The comparison cannot isolate the effect of any one difference.

Skipping half the pairs saved much less than half the integration time.
At equal ascent depth the recorded times imply about 284 seconds to screen all eight pairs and recheck four, versus 332 seconds to run all eight directly.
The four summit pairs that needed rechecking were the slowest.
These estimates exclude the extra calculations used to verify the screen.

## A predicted gain still needs a check before exclusion

The original comparison depends on where we put nitrate and which droplets we count.
In [Wang et al.’s boreal parcel simulations (2026)](https://doi.org/10.5194/acp-26-1735-2026), co-condensing ammonia, nitric acid, and organics increased droplet concentrations by up to 44%.
Their calculation followed vapor uptake during ascent. Our prescribed allocations test which possible outcomes a screen could overlook.

We would retain detailed calculations for cases the regression would discard.
Whether ranking runs by its predictions saves time remains untested.
A stronger test would freeze the 65-class rule across independently measured size and composition distributions, refine both predictions near zero and reference losses near 100 droplets/cm³, and count the cost of rechecking predictions at equal ascent depth.
Keep unresolved cases for detailed checks. One discarded large loss that survives refinement would fail the rule used here.

## Data and reproducibility

[Reproduce the fits, screening counts, and resolution checks](replay.md) · [Download the numerical tables](../../../../website/public/study-data/silva-emulator/figure-data.zip)
