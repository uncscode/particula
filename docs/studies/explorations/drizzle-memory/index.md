# When does remembering a collection rate help a drizzle forecast?

![The physical forecast’s Brier gain points left of zero with immediate recovery and right of zero when slow collection lasts another hour.](../../../images/drizzle-memory/toc.svg)

After ten minutes of unusually slow droplet collection, should a drizzle forecast assume that collection will stay slow?
In synthetic clouds, the answer depended on how soon collection recovered.
We forecast the probability that a population of falling drops would carry at least 1 g/m² of water across cloud base in the next hour.
When collection recovered immediately, carrying the slow rate forward raised the physical forecast’s Brier score by 0.0365 compared with using drizzle mass and drop number alone.
A higher score means a worse forecast.
When slow collection persisted for another 25 minutes, carrying the rate forward lowered the score by 0.0115.
The improvement grew to 0.0529 when collection stayed slow for the full hour.
But when we gave each possible delay equal weight, predicting the event directly from cloud history beat both forecasts that carried the rate forward.
We imposed the recovery times, so the experiment leaves open how long slow collection persists in real clouds.

## Slow collection limits both drop growth and fall speed

A drizzle drop grows as it falls through a cloud and collects smaller droplets.
A drop that collects less water carries less mass and falls more slowly.
Both effects can reduce the amount of water that reaches cloud base in an hour.

To isolate these effects, we tracked large drops in 4,096 pairs of synthetic clouds using Particula fall speeds.
Both clouds in a pair shared the same initial drop diameter, release height distribution, water supply and background droplet concentration.
In one cloud, we reduced the collision frequency to a quarter of its usual value for the first ten minutes.
We issued the forecast at that point, before any tagged drops had crossed cloud base.
We then restored normal collection immediately or after a delay of 5 to 60 minutes in five-minute steps.
The other cloud retained normal collection throughout.
We scored forecasts across both members of every pair.

## The physical forecast sustained a Brier gain of 0.01 from 25 minutes onward

To test what the collection rate added, we trained two forecasts on different projections of the same drops.
During training, a physical fit to simulated radar spectra estimated drizzle mass, drop number and recent mass gain.
One projection used mass and number alone and assumed normal collection.
The other used the ten-minute mass gain to infer how much to reduce collection and carried that reduction forward.
We repeated the comparison with a neural network estimating the same three quantities.

For each projection, a regression learned to predict whether the drops would deliver at least 1 g/m².
At forecast time, all regressions received the same cloud conditions and noisy clues about the drops’ history.
None received test spectra or the recovery time.

The Brier score averages the squared difference between the forecast probability and the outcome, coded as zero or one.
We subtracted the score with the rate from the score without it, so a positive gain favors remembering the rate.
We chose 0.01 as a margin for this experiment.
From 25 minutes onward, the physical forecast met that margin at every tested delay.
The neural forecast did so five minutes earlier.

![Brier gains reach the dashed 0.01 line and stay above it from 25 minutes for the physical fit and 20 minutes for the neural network. Shading shows 95% intervals from resampling cloud pairs with the fits held fixed.](../../../images/drizzle-memory/memory.webp)

The physical forecast’s gain was close enough to the margin at 25 minutes that sampling different clouds could change the conclusion.
The gain of 0.0115 had a 95% paired bootstrap interval of 0.0076–0.0152.
At 30 minutes, the gain reached 0.0213 and the entire interval cleared the margin (0.0175–0.0251).

The timing varied more across fits than across samples of cloud pairs.
With the fits fixed, the central 95% of estimates from resampling cloud pairs fell between 25 and 30 minutes.
With the test clouds fixed, the central 95% across 100 fits spanned 15–40 minutes. Each fit used fresh training clouds and redrew the noise in the collection history.

The threshold also differed by background droplet concentration.
It was 30 minutes at 55–240 droplets/cm³ and 20 minutes at 300–650 droplets/cm³.
Only the lower range appeared in training.

## Direct forecasts can use the same history

A gain over mass and number alone leaves open whether a forecaster needs to estimate a collection rate at all.
We also trained a regression to predict the event directly from the same inputs for each of the 13 possible recovery times.
To compare forecasts that all lack the recovery time, we averaged those 13 probabilities with equal weights.
The informed forecast shows what changes when we select the prediction for the actual delay.

Across all 100 fits with the 13 delays weighted equally, the direct average scored **0.1419**.
The rate forecasts scored 0.1460 with the neural network and 0.1506 with the physical fit.
Knowing the recovery time lowered the direct score to 0.1404 on average.

The ranking changed for long delays.
At 25 minutes, the physical forecast improved on mass and number alone but still scored worse than the direct average (0.1480 versus 0.1363).
At 60 minutes, it beat the direct average (0.1544 versus 0.1616).
The direct forecast trained only on full-hour suppression scored 0.1537 there.

![Brier scores by recovery delay. Circles and squares show forecasts that retain the rate. Diamonds show the direct average and triangles the direct forecast given the recovery time. Lower scores are better.](../../../images/drizzle-memory/forecast.webp)

## What if collection recovers gradually?

We kept the forecasts fixed and let collection return to normal over 250 m of descent.
Faster drops then recovered sooner.
The direct average scored 0.1273.
For the physical fit, remembering the rate made the score worse (0.1331 to 0.1481).
For the neural network, it helped slightly (0.1390 to 0.1358).
Neither forecast beat the direct average.

The physical fit estimated recent growth more accurately than the neural network in training.
Its mean absolute error in log₁₀ growth was 0.053, compared with 0.195 for the network.
Even an accurate estimate of past growth leaves the future recovery time uncertain.

## Would the gain survive uncertainty in vertical air motion?

We would next repeat the paired forecasts with vertical air motion affecting both the radar signal and the drops’ descent.
We would give each forecast the same imperfect estimate of that motion.
If the gain over mass and number persisted, we could then ask whether carrying the rate forward also lowered the Brier score relative to predicting drizzle directly.
An advantage over both would support estimating the rate explicitly under those conditions.

## Study resources

[Methods, data and replay instructions](methods.md)
