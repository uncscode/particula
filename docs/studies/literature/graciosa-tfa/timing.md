# The short Graciosa records cannot distinguish continuing input from slow release

The [Graciosa tank archive](https://doi.org/10.17043/aggarwal-2026-pfas-1) contains seven bursts of gaseous trifluoroacetic acid (TFA) readings. Within each burst, readings are 10 s apart. Each burst lasts less than half the nominal time needed to exchange the air in the tank. Could gas already in the tank explain the final readings, or did more TFA enter the air during sampling?

## Initial gas alone cleared too fast in a well-mixed tank

With no further input, the model underestimated the final gas mixing ratio in every burst. The 25 L tank held 11.5 L of water, leaving 13.5 L of air. At a sweep of 3 L/min, the fraction of initial gas remaining after $t$ seconds in a well-mixed headspace is $\exp(-t/270)$.

We fitted nonnegative amplitudes to all but the last three readings in each burst and predicted the mean of those three. Adding either a continuing source or a slowly emptying reservoir reduced the mean absolute error from 33 to about 2.4 parts per trillion (ppt) by mole.

| Model | Mean absolute error over seven bursts (ppt) | Largest absolute error (ppt) |
| --- | ---: | ---: |
| Initial gas alone | 33.04 | 45.68 |
| Constant gas concentration | 10.02 | 15.67 |
| Initial gas plus continuing input | 2.39 | 5.27 |
| Initial gas plus an emptying reservoir | 2.36 | 5.21 |

We developed the alternatives after inspecting the records, so the tests are retrospective. For each burst, we selected a reservoir decay time using the early readings of the other six. All seven selections reached four hours, the longest time tested.

Even the longest burst could reveal much more about gas clearance than about the reservoir lifetime. In 120 s the sweep removes $1-\exp(-120/270)$, or 35.9% of the initial gas. Over those same two minutes, the supply rate from a four-hour reservoir falls by only $1-\exp(-120/14400)$, or 0.83%. The reservoir therefore acts almost like a steady source. Across the seven bursts, the two models’ predictions for the final three readings differed by less than 0.09 ppt in each [window mean](data.md).

The longer the assumed decay time, the more TFA the reservoir needs to supply the same initial flux. The fitted four-hour reservoir would need to hold 772–1,605 ng at the first reading. A 24-hour decay would require 4,619–9,605 ng, exceeding the 3,519 ng available in 11.5 L at the illustrative 306 ng/L. The fit establishes neither the lifetime nor where TFA was stored.

## At 306 ng/L, constant fractional release could reach 202 ppt only in the first 234 minutes

To test how long the water supply might last, we started with clean air above 11.5 L of water at 306 ng/L. This illustrative concentration comes from [another Atlantic site](data.md). We left the bath unrefreshed and let a fixed fraction of the remaining TFA enter the gas irreversibly each minute. This release law is independent of the [droplet transfer model](methods.md).

For initial bath mass $M$, release rate constant $k$ and air exchange rate $b=3/13.5$ per minute, the gas mass at time $t$ in minutes is

$$
M_{\mathrm{gas}}(t) = M k \frac{\exp(-kt)-\exp(-bt)}{b-k}.
$$

Even the largest predicted gas mixing ratio fell below the archived mean of 202 ppt between hours three and four. We varied $k$ up to the pump throughput divided by bath volume, choosing the most favorable rate separately for each elapsed time. After 234 minutes, every rate required a starting concentration above 306 ng/L.

| Time since jet start | Largest gas mixing ratio after dilution (ppt) | Minimum starting TFA to reach 202 ppt (ng/L) |
| --- | ---: | ---: |
| 1 hour | 837 | 74 |
| 3 hours | 264 | 234 |
| 4 hours | 197 | 314 |
| 12 hours | 64.7 | 955 |

The [paper](https://doi.org/10.5194/acp-26-18325-2026) describes roughly 12-hour experiments. The archive does not locate the bursts relative to jet start. Different release histories, replenishment or a different starting concentration would change the time limit.

## A matched gas standard could separate delayed release from slow gas clearance

In a proposed repeat, replace 10% of the water’s TFA with an isotopically distinguishable equivalent at the same total concentration. Record jet start and full-path blanks. After 60 minutes of spraying, stop the jet and continue the air sweep. Measure labeled gas just before shutoff and 15 minutes later. Repeat the timing with a gas standard that follows the same air path and has the same sorption behavior.

Detecting the label would establish a contribution from water. To test for an additional delay before the acid reaches the gas, subtract the label expected from gas clearance alone. For label concentration $L$ and gas standard response $G$, the excess label is

$$
\Delta L = L_{\mathrm{after}} -
L_{\mathrm{before}}\,\frac{G_{\mathrm{after}}}{G_{\mathrm{before}}}.
$$

Reversible gas uptake nearly halved the chance of detecting a delay in the simulations. We assumed a 2,105 s delay before TFA entered the gas, a 270 s headspace response and a 120 s detector response. These times are illustrative. We also assumed identical isotope chemistry, half the gas signal from water, 70% label recovery, 5 ppt paired scatter per reading and no systematic drift.

| Gas behavior | Excess label at 15 min (ppt) | Probability of detection with 24 pairs |
| --- | ---: | ---: |
| No additional sorption | 4.18 | 97% |
| Reversible uptake over 300 s and return over 2,105 s | 2.28 | 52% |

We resampled whole daily means and drew independent normal measurement errors in 20,000 simulated experiments per condition. Detection required the lower end of a two-sided 95% paired t interval to exceed zero. These probabilities depend on the assumed scatter, recovery and response times.

## A mismatched standard can produce a false signal of storage

A slow detector could mimic delayed release even when TFA entered the gas immediately. We repeated the simulation with no extra delay before gas entry. An inert standard missed reversible uptake, and a standard introduced at the detector missed slow clearance in the tank. Matching the full response brought all three false-positive rates close to the expected 2.5%.

| Gas or instrument behavior | False positives with mismatched standard | False positives with matched standard |
| --- | ---: | ---: |
| 900 s detector response treated as 120 s | 82.3% | 2.4% |
| 540 s gas clearance, standard at instrument only | 35.9% | 2.6% |
| Reversible gas uptake, inert standard | 25.7% | 2.4% |

For the matched standard we used a 100 ppt gas step with independent 5 ppt uncertainty at each endpoint. Calibrate response time, blank drift and isotope recovery before choosing a sample count. Excess label would support an additional delay somewhere along the water pathway. Locating that delay would require measurements at more than one point.

[Study overview](index.md) · [Data and downloads](data.md) · [Mass balance and transfer](methods.md) · [Budget calculation](budget.py)
