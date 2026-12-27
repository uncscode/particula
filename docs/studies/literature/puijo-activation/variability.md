# The two particle sizes varied together in the sulfate-rich cloud

In the sulfate-rich fit, the high-growth activation fraction varied by about ten percentage points from minute to minute, measured by its temporal standard deviation. Yet subtracting the 120 nm fraction from the 150 nm fraction gave zero in every simulated minute. Pairing the sizes preserves this shared response to the cloud. It also reveals when the two-history glycol-rich scenario produced a difference.

[Main analysis](index.md) · [Cloud histories and fitted mixing](ascent.md) · [Download the paired calculation](replay.md)

## Longer cloud episodes widen the range of the modeled rise

The glycol-rich rise came from minutes when the larger particles activated more often. At 20:25 station time the model activated 61.92% of the high-growth particles at 120 nm and 70.77% at 150 nm, a rise of 8.85 percentage points. At 21:56 both fractions were 99.16%, so that minute contributed zero to the rise. Resampling more minutes like the first increases the mean rise across sizes. Pairing different times could turn a change in cloud conditions into an apparent size effect.

We resampled consecutive runs of minutes from the 92-minute event, wrapping at the end and truncating the last block to give exactly 92 minutes per draw. We kept the same times for both sizes, both growth groups and both fitted scenarios. Each of 40,000 draws estimates an event mean from a different mix of the simulated conditions. The left panel shows when the two sizes separated. The right shows the effect of allowing longer episodes of similar conditions to enter a draw together.

![The sulfate-rich difference stays at zero. In the glycol-rich fit the minute differences shift between near zero and about nine points. Longer blocks widen the interval around the event mean.](../../../images/puijo-activation/paired.webp)

*Each symbol at right shows the original event mean. Vertical lines span the central 95% of the block-bootstrap means. The dashed line marks the published event difference. The minute series come from the fitted model.*

Ten minutes corresponds to one reporting interval of the off-site ceilometer. At that block length the glycol-rich rise ranged from 2.9 to 7.9 percentage points. With 30-minute blocks the range widened to 1.8–8.7 points, including the published eight-point difference. Preserving the share of minutes in each half of this evolving cloud narrowed the 10-minute range to 4.4–7.0 points. The block length and the assumed persistence of conditions affect how closely the rise appears to match the field estimate.

As a separate sensitivity test, we applied one uniform random optical calibration factor from 0.90 to 1.10 to all minutes in a draw. We recalculated the minute-specific mixing adjustment on a grid of 41 factors, keeping the chemical mixture, ascent weights and mixing-law parameters fixed. The unrestricted 10-minute range remained 2.9–7.9 points after rounding. These calculations describe variability conditional on the fitted scenarios. They omit uncertainty in choosing the scenarios and in the measured inlet difference.

## The low-growth 150 nm group was the most variable

The low-growth 150 nm particles switched between nearly complete activation and little or none. In the glycol-rich case the temporal standard deviation was 39.2 points. The table shows why the event mean alone gives a limited picture of that group.

| Dry size and growth group | Inlet estimate | Sulfate-rich mean [95% range] | Glycol-rich mean [95% range] |
| --- | ---: | ---: | ---: |
| 120 nm, low | 0% | 0% [0, 0] | 0% [0, 0] |
| 120 nm, high | 69% | 73.3% [68.4, 79.7] | 71.1% [64.2, 79.3] |
| 150 nm, low | 31% | 33.8% [10.6, 58.6] | 29.1% [7.8, 52.9] |
| 150 nm, high | 77% | 73.3% [68.4, 79.7] | 76.6% [71.8, 82.6] |

*All entries are percentages. Brackets describe resampled event means with 10-minute blocks. The published estimates come from alternating inlets. The paper reports negative activation estimates as zero for the low-growth group.* [Väisänen et al., Table 1](https://doi.org/10.5194/acp-16-10385-2016)

## Particle-to-particle variation challenges the fixed glycol mixture

A different question is how widely the activation threshold varies among particles at one dry size. The published event means give no distribution width. We used the campaign median high-growth distribution above 1.25 from Supplement Figure S5, shifted its mean to the event value at each diameter, and drew 100,000 growth factors per size. For each draw we varied the soluble volume while keeping the chemical proportions of the solute fixed. We used AIOMFAC water activities to calculate the equilibrium supersaturation needed for activation. [Original supplement](https://doi.org/10.5194/acp-16-10385-2016-supplement) · [Chemical assumptions](chemistry.md)

All sulfate-rich draws could reproduce their assigned growth. Almost half of the glycol-rich draws would require more soluble material than the particle’s entire dry volume. The glycol-rich ranges below therefore describe only the physically feasible subset.

| Soluble mixture and size | Feasible draws | Median critical supersaturation | Central 95% of feasible draws |
| --- | ---: | ---: | ---: |
| Sulfate, 120 nm | 100% | 0.185% | 0.153–0.250% |
| Sulfate, 150 nm | 100% | 0.133% | 0.101–0.164% |
| Glycol-rich, 120 nm | 51.7% | 0.276% | 0.252–0.348% |
| Glycol-rich, 150 nm | 56.4% | 0.197% | 0.181–0.228% |

If the event distribution was as wide as this campaign proxy, matching its mean with a single glycol-rich solute mixture would miss much of the upper tail. A narrower event distribution or different solute proportions across particles could change that inference. This separate equilibrium test supplies no additional draws to the cloud-history calculation above.
