# Can continuous seeding sustain the polluted Π Chamber cloud?

The polluted cloud contained 1,562 cloud droplets/cm³ before dry air entered and gained another 72 under entrainment. Could a continuous feed of dry salt sustain that population while liquid water fell? Putting the same dry inflow into different parts of the modeled cloud was enough to reverse the count response. Both simulations struggled to sustain the starting cloud. [Main spectrum comparison](index.md#how-much-of-each-cloud-can-one-chamber-flow-describe)

## The same dry seed feed can give opposite count responses

Two seed-growth simulations start from the same six-hour seeded background. Both grow droplets from 130 nm NaCl with a finite vapor supply in two exchanging layers. One distributes the dry inflow through the upper layer. The other concentrates it in a moving patch. For each treatment the table compares its final-hour mean with a background branch that continued for the same time without dry inflow. [Matched simulation outputs (source ZIP)](../../../../website/public/study-data/pi-chamber-lidar/source-data.zip) · [Runnable localized-inlet example](closure.py)

| Polluted cloud | Background count (cm⁻³) | Entrained count (cm⁻³) | Count change (cm⁻³) | Water loss |
| --- | ---: | ---: | ---: | ---: |
| Counter measurement | 1,562 | 1,634 | +72 | 32.5% |
| Dry air distributed through the upper layer | 456 | 363 | −93 | 35% |
| Dry air concentrated in a patch | 456 | 529 | +73 | 33% |

Both treatments remove about a third of the water. Spreading the dry air through the upper layer costs the model 93 cloud droplets/cm³. Concentrating it in one patch gives a gain of 73/cm³. Shrinking droplets that stay above 2 µm settle more slowly, which can help keep them in the counted population.

The apparent match depends on how we express the gain. The localized inlet adds **16.0%** to the simulated background (73 / 456). The counter records **4.6%** more droplets (72 / 1,562). The model starts with just 29% of the measured count, so nearly identical absolute gains imply very different responses relative to the starting clouds.

To check the comparison in `maintained/matched-example.csv`, select the labels `Two layers` and `Local dry inlet`. Both have `polluted-B_cloud` near 455.67 cm⁻³. Divide `polluted_delta_cloud` by that background for each row. Selecting by `family=dry_patches` alone also picks up the finer size grid, whose background is about 427 cm⁻³.

Across 2,304 four-state comparisons, none met the study’s tolerances for changes in water, haze and cloud droplets at both seed loadings. The two-layer curves in the main figure come from the case selected on the combined spectrum and lidar score. That case localized both the dry-air and vapor inputs. [Maintained chamber simulations (supporting ZIP)](../../../../website/public/study-data/pi-chamber-lidar/supporting-tables.zip)

## What would distinguish longer suspension from faster delivery?

The prescribed-flow fits require a gross appearance of visible particles of 120–170 cm⁻³ s⁻¹ in polluted air. Fresh dry seeds enter at 2.12 cm⁻³ s⁻¹. The fitted rate counts entry into the modeled wet population, which can include repeated growth across the detection threshold. The two rates describe different events. The fit leaves open how much of the observed local gain comes from growth, transport to the counter, or slower fallout. [Wet-source estimates and transport budgets](https://github.com/uncscode/particula/tree/main/studies/pi-chamber-flow)

A timed pulse of tagged salt in the background and entrained clouds could separate two of those effects. Earlier arrival of tagged particles at the counter would support faster delivery. Similar arrival times followed by a longer-lived airborne population and later recovery at the floor would support longer suspension. Tracking the tag in dried residuals as well as wet droplets would help distinguish particle arrival from growth into the measured size range. [Seed-transport calculations (supporting ZIP)](../../../../website/public/study-data/pi-chamber-lidar/supporting-tables.zip)
