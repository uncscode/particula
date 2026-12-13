---
description: Can fine ash build a large, fast-falling cluster? Compare airborne ash at Sakurajima with simulations and ground observations of particle size and speed.
---

# Sakurajima’s measured fine ash added only 1.2–1.4 µm to a 125 µm particle in simulated fallout

![Above Sakurajima, a simulated 125 µm particle collected fine ash over 500 m and reached 126.2–126.4 µm. The two circles compare its final diameter with a 400 µm test size on the same scale.](../../../images/sakurajima-ash/toc.svg)

A fine grain of volcanic ash settles slowly enough for the wind to carry it far from the volcano. If it sticks to a faster falling grain, it may land much closer to the volcano. At Sakurajima, Thivet and colleagues found that clusters carried 7% of the ash volume collected aloft and 22% at the ground. Could a falling particle collect enough fine ash in the last 500 m to explain the large clusters below? We used Particula to follow a 125 µm particle through the fine ash measured by the aircraft. With a loose coating and every collision sticking, three reconstructions of the flight gave final diameters of only 126.2–126.4 µm. A very loose coating could produce a wider particle under extreme exposure, but it fell too slowly for its size. Collisions with coarse grains supplied enough mass in some simulations. We still do not know how many large particles took that route or how many were already large aloft.

## Thivet and colleagues found larger ash clusters at the ground

Wind can carry the finest volcanic ash far beyond the area where the largest grains fall. Predicting where the fine ash lands depends in part on how often grains stick together to form clusters, called *aggregates*. At Sakurajima in Japan, Thivet et al. sampled ash from an uncrewed aircraft and at ground stations during four episodes of fallout. They found aggregates at both heights and proposed that electrical attraction helped grains stick in dry air. [Thivet et al. (2026), Figures 3–7](https://doi.org/10.1038/s41598-026-45460-x)

We focused on the dry episode of 11 November 2023, event A. The team collected ash on adhesive tapes and examined the deposits under a microscope. We repeated their calculation of the share of deposited grain volume inside aggregates. The archived measurements reproduce both published percentages to the nearest percentage point.

| Event A collection, local time | Thivet et al. | Recalculated from the grain records |
|---|---:|---:|
| Aircraft, 14:49–14:55 | 7% | 6.61% |
| Arimura ground station, 14:55–14:56 | 22% | 21.90% |

*Table 1. Each percentage uses all the grain volume deposited on that tape as its denominator. The two tapes caught different particles. [Reconstruction from supplement S6](grains.md)*

The main range of aggregate sizes on the aircraft tape was 16–125 micrometres (µm). On the ground it was 63–500 µm. Where could the large clusters have formed? The two paths in Figure 1 end with identical clusters. Only the path on the right requires smaller particles to assemble during the last 500 m.

![A cluster already large at aircraft height and grains that join during descent can leave similar deposits on the ground.](../../../../website/results/sakurajima-ash/figure-7-1.svg)

*Figure 1. Two possible histories of a falling cluster. The arrows show hypothetical paths through the final 500 m. The aircraft and ground instruments sampled different particles. [Flight positions and sampling times](power.md)*

## The measured supply gave a falling particle only a thin coating

We tested the path on the right by starting with a particle 125 µm across, near the upper end of the main aircraft range. We chose 400 µm as a test size within the larger ground deposits. Because a cluster can spread on impact, its mark on tape gives only an approximate guide to its width in flight.

To grow, the starting particle, or *seed*, must first meet other grains. As it falls, it overtakes slower grains in its path. A wider seed can intercept more grains. Two particles falling at nearly the same speed have few opportunities to catch each other. Particula calculates collision rates from the particles’ sizes and their difference in settling speed. We let every collision stick, then used the combined mass and area to update the seed’s speed before the next encounter. This isolates how much ash the seed could collect by settling through the cloud. Electrical forces that might draw more grains into its path are outside this calculation. [Settling and collection model](methods.md)

The aircraft’s optical counter measured grains from 0.35 to 40 µm across. Our largest estimate of their mass concentration came from a brief spike before the aircraft tape opened. Compare that spike with the shaded six minutes in Figure 2. A single grain in a 3.75 millilitre sample supplied 96% of the peak estimate.

![The estimated concentration peaks during ascent at 6.1 mg/m³. During the aircraft tape exposure the mean is 0.264 mg/m³.](../../../../website/results/sakurajima-ash/figure-7-2.svg)

*Figure 2. Event A counter data from supplement S4, aligned with the flight log in S3. The upper estimate assigns each grain the largest diameter in its size bin. Resampling the shaded record in one-minute blocks gave a 95% interval of 0.171–0.358 mg/m³ for its mean. That interval describes variation within one flight. [Mass conversion and uncertainty](methods.md)*

A seed that encounters that peak for only a moment collects far less ash than one that stays in it throughout the fall. We first repeated the six-minute record until the seed reached the ground. To check whether the flight had crossed a denser layer elsewhere, we assigned concentrations by height using the ascent and descent separately. All three calculations gave nearly the same diameter. The final row shows what happens if the highest concentration persists for the whole fall.

| Fine ash encountered over 500 m | Final diameter | Diameter gained |
|---|---:|---:|
| Six-minute record repeated | 126.2 µm | 1.2 µm |
| Layers measured during ascent | 126.4 µm | 1.4 µm |
| Layers measured during descent | 126.3 µm | 1.3 µm |
| Flight peak held throughout | 157.6 µm | 32.6 µm |

*Table 2. Simulated growth in still air. The compact seed has a density of 2,700 kg/m³. The captured grains form a loose coating with an assumed density of 60 kg/m³. A simpler geometric calculation gives a conditional upper bound of 44.4 µm of continuous growth at the sustained peak when every grain receives the collision area of a 40 µm grain. [Geometry and height profiles](methods.md)*

## A loose coating reached 297 µm but fell at only 0.35 m/s

The same amount of ash can occupy more space if the grains leave gaps between them. Could loose packing account for the large deposits? It also makes a prediction we can check. Spread the same mass over a wider area and the air pushes back harder at a given speed. The cluster settles more slowly.

At Arimura a laser instrument, called a disdrometer, estimated the size and speed of each particle crossing its beam. We reconstructed 121 accepted crossings from 250 µm up to, but below, 400 µm during the main burst. The beam could see individual grains as well as clusters. The 400 µm target comes from the tape size range. The main burst supplied no measured speeds at or above that target. [Ground observations, filters and timing](ground.md)

To give loose packing the greatest opportunity to explain the sizes, we held the peak concentration throughout the fall. Reducing the coating density to 10 kg/m³ brought the seed to 297 µm. In Figure 3, compare that diamond with the observed points directly above it. Even the slowest measured particle in this size class fell more than twice as fast.

![At 297 µm the fine-only model predicted 0.35 m/s. The middle 80% of measured speeds between 250 and 300 µm spanned 1.27–2.28 m/s.](../../../../website/results/sakurajima-ash/figure-7-3.svg)

*Figure 3. Each diamond is the final state of a separate simulation. From left to right the assumed coating densities are 60, 20, 10 and 5 kg/m³. The shaded band marks the size comparison. The bracket spans the 10th to 90th percentiles of 95 crossings from 250 to below 300 µm. [Plotted observations and endpoints (ZIP)](../../../../website/public/study-data/sakurajima-ash/analysis.zip)*

We then reversed the calculation. If each detected particle had started at 125 µm, how much fine ash would it need to collect to match both its size and speed? We gave each seed its final width for the entire fall to maximize collection. Under spherical drag in still air, the median of the 121 minimum required concentrations was 528 mg/m³. Some of the speed could come from moving air. A 0.3 m/s downdraft at the detector reduced the estimate to 392 mg/m³. Even the brief aircraft peak was only 6.1 mg/m³. That gap led us to look for mass beyond the counter’s 40 µm limit. [Mass inferred from the ground speeds](methods.md)

## At most 0.30% of seeds reached 400 µm at the coarse ash supply inferred from tape

A grain twice as wide as another of the same shape and density carries eight times the mass. The aircraft tape contained 170 marks at least 40 µm wide, including four wider than 250 µm. We assumed each mark preserved the airborne diameter and used the deposition rate and estimated fall speeds to infer a coarse ash concentration of about 25 mg/m³ for dense grains. This gives the collision explanation favorable conditions. [Aircraft tape images and coarse supply](plate.md)

For each simulated collision we kept the combined mass and varied how the grains fitted together. A compact cluster combines their volumes. Grains sticking side by side can retain the full projected area of both. The side-by-side arrangement made 400 µm easier to reach. For the porous seed, it raised the number reaching that size from two to 98. Table 3 separates this size test from the smaller particles for which we can also check speed.

| Starting seed and joining rule | 250 to below 400 µm with a typical speed | At least 400 µm, size alone |
|---|---:|---:|
| Compact seed, volumes add | 102 | 0 |
| Compact seed, areas add | 241 | 32 |
| Porous seed, volumes add | 562 | 2 |
| Porous seed, areas add | 923 | 98 |

*Table 3. Each row starts with 32,768 seeds of diameter 125 µm. Seed densities are 2,700 or 760 kg/m³. Coarse grains have a density of 2,700 kg/m³. Every collision sticks. Typical speeds are the middle 80% observed in each size class, 1.27–2.28 m/s below 300 µm and 1.76–2.64 m/s from 300 to below 400 µm. [Collision simulations](encounters.md) · [Rebuild the counts by case](replay.md)*

In the most favorable case, **0.30% of released seeds reached 400 µm**. That fraction describes the fate of a starting seed. If a seed sticks to a grain already 400 µm across, the seed becomes part of a large particle while the number of large particles stays the same. To estimate how many new large particles formed, we need to know how many were already entering the layer.

The largest uncertainty is how well a mark on tape represents an airborne particle. On the ground, six marks in the comparison band implied 46 crossings when scaled to the laser’s larger sampling area. The laser recorded five during that minute, or four under the alternative archive clock. Uneven fallout and instrument response could both contribute. When we halved the airborne diameters assigned to the marks, at most one seed in 65,536 matched both size and speed in each tested case. [Ground tape and beam comparison](ground-plate.md)

## The measured speeds leave both growth histories open

An earlier aircraft sample gives us a reason to consider the left side of Figure 1. The team collected it at almost the same height, about 580 m away horizontally, ending ten minutes before the main collection began. Its tape held 165 marks above 250 and up to 500 µm, the largest 476 µm. Large deposits were already possible aloft, although this earlier sample cannot tell us how many intact clusters reached Arimura. [Thivet et al. (2025), Figure 7](https://amt.copernicus.org/articles/18/2803/2025/) · [Earlier flight reconstruction](grains.md)

Could the laser tell the two histories apart? In the ground tape minute, four of the five arrivals between 250 and 400 µm had typical speeds for their size. We defined those speed ranges using the same burst, so the comparison is descriptive. Given five arrivals, the two scenarios in Table 4 give almost identical chances of seeing exactly that result. They differ sharply in how many particles they would deliver if the same stream passed through both instruments.

| Simulated source of 250 to below 400 µm arrivals | Chance of four typical speeds out of five | Expected crossings in one minute with full delivery |
|---|---:|---:|
| Small porous seeds capturing dense coarse grains | 39.2% | 1.05 |
| Dense particles already large aloft | 39.4% | 36.65 |

*Table 4. The first column of numbers gives the probability of the observed speed count under each model. The second uses the aircraft tape to set the starting flux in still air. The cases draw on some of the same deposits and cannot be added together. [Arrival times and counts](encounters.md) · [Likelihoods under both clocks](power.md)*

The aircraft sampled about 330 m horizontally from the ground station. In a calculation using the archived winds, a compact 300 µm grain reached terrain in 204 seconds but landed 466 m from the beam, about one wind-grid cell away. Without knowing how much of the same stream reached both instruments, the count difference cannot establish which history supplied most arrivals. [Wind and terrain calculation](transport.md)

Speed also varied across eruptions. Using the effective density inferred from event A to predict speeds at the observed sizes in two other dry events gave median errors of +0.98 m/s in B and +0.20 m/s in C. A single assumption about particle structure transferred poorly to the slower fallout in B. The rainy event D required separate treatment because liquid water changes both mass and drag. [Dry-event predictions and rain response](encounters.md)

## Matching the incoming and outgoing ash could reveal growth during descent

The measured fine ash could coat a falling grain. Explaining a fast particle several hundred micrometres across requires another source of mass under these conditions. The distinction matters for predicting where fine ash lands. A small grain can hitch a ride on a large particle even when the number of large particles stays the same.

To test where new large particles form, image intact particles at least 400 µm across entering one moving band of ash from above and the sides. Measure the same size range near the ground and use wind and settling speeds to align the two samples. An excess at the ground after accounting for escape, breakup and mergers between large particles would support net production in the layer. If the incoming particles can account for the ground count, substantial local production would be unnecessary.

We tested how precisely the two instruments would have to sample the same ash. For planning, we asked whether we could distinguish a layer supplying at most 20% of large arrivals from one supplying 50%. The relative error includes both calibration and uncertainty about how much incoming ash reaches the lower instrument. As that error grows, collecting more particles becomes less effective.

| Assumed bound on relative error | Independent detections across both samples for 80% power |
|---|---:|
| ±5% | 197 |
| ±10% | 363 |
| ±15% | 937 |

*Table 5. Prospective one-sided count test at a 5% false-positive limit. Particula’s experimental-design tools checked the exact thresholds against simulated campaigns. Detections within a single band of ash may be correlated. [Measurement map, assumptions and power calculation](power.md)*

At about ±23% uncertainty, both contributions can yield the same count ratio however many particles we collect. The first priority for a follow-up flight is to establish how reliably the instruments sample the same moving ash, especially where wind carries coarse particles in from the side.

## Reproduce the comparison

The calculations use Particula 0.5.0. A study-specific solver carries the same particle mass through collection, settling and arrival. We checked its collision and drag calculations against Particula and ran the discrete trajectories on an NVIDIA GeForce RTX 5060. To test another plume, replace the measured size spectrum or change the rule for joining two grains. Compare the predicted diameter, speed and arrival time for the same seed.

The [offline example](plot.py) redraws the four figures and checks the growth range on a CPU. The [analysis archive](../../../../website/public/study-data/sakurajima-ash/analysis.zip) contains the plotted values, Figure 3 digitizations from Thivet et al., and scripts to retrieve the original measurements and repeat the simulations. The [replay instructions and numerical checks](replay.md) cover the full CUDA calculation.

[Thivet et al. (2026) and supplements](https://doi.org/10.1038/s41598-026-45460-x) · [VOLDORAD laser records](https://doi.org/10.25519/VOLDORAD_SAKU_LPM23) · [Earlier aircraft data](https://doi.org/10.5194/amt-18-2803-2025-supplement)
