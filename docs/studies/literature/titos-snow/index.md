---
description: Aircraft observations over Arctic snow support directional reflection. A matched comparison over Utqiaġvik shows why tower albedo alone cannot determine how much aerosol cools.
---

# At the same snow albedo, directional reflection reduced modeled Arctic aerosol cooling

![For the March window, aerosol forcing over isotropic snow was about −0.47 W m⁻². Two angular snow models gave −0.16 and +0.02 W m⁻².](../../../images/titos-snow/toc.svg)

Two snow surfaces can reflect the same fraction of sunlight at every wavelength and still send the light back through the atmosphere along different paths. Does that matter for aerosol cooling? We used Particula to follow sunlight through humidified aerosol above Utqiaġvik, Alaska, using scattering measurements of the kind analyzed by Titos and colleagues. For ten minutes on 28 March 2013, snow that reflected equally in all directions gave **0.47 W m⁻² of modeled aerosol cooling**. Allowing reflection to depend on direction gave outcomes from **0.16 W m⁻² of cooling to 0.02 W m⁻² of warming**. Reconstructing incoming sunlight from separate direct and diffuse measurements gave cooling in both angular cases. A low-flying aircraft had seen regional snow and ice brighten by 20% in red light at oblique views, close to the modeled 22%. That supports including direction in the calculation. How much cooling it removes depends on which patch of snow represents the tower.

## Titos and colleagues found stronger cooling as aerosol took up water

Water makes many aerosol particles larger. Larger particles generally scatter more sunlight, but they can also send a greater fraction of it forward. To estimate how much sunlight returns to space, [Titos et al. (2021)](https://doi.org/10.5194/acp-21-13031-2021) examined how humidity changed both total scattering and scattering into the backward hemisphere. At 550 nm, their estimated cooling per unit of aerosol optical depth increased with humidity. Their Arctic calculation used an annual surface albedo of 0.65, the fraction of incident light reflected by the ground.

March snow presented a much brighter surface. We applied the paper’s equations 7–9 to nine days of paired aerosol and radiation measurements from Barrow, the archive name for Utqiaġvik. At 85% relative humidity, **all nine days reproduced the cooling sign** over the paper’s Arctic surface. The comparison tests the published sign on these dates. The paper’s Figure 5 summarizes a much longer record.

The distinction matters because an aerosol layer can also absorb sunlight on its way back up from bright snow. Above a critical surface albedo, that absorption outweighs the extra light scattered to space in the paper’s approximation. Treating the tower’s broadband measurement as the green albedo put eight days above that threshold. The three dates below show how far the measured brightness lay from the crossover.

| March 2013 | Tower albedo | Critical albedo at 550 nm | Effect using tower albedo at 550 nm |
| --- | ---: | ---: | --- |
| 9 March | 0.835 | 0.850 | Cooling |
| 21 March | 0.857 | 0.688 | Warming |
| 28 March | 0.865 | 0.857 | Warming |

The 9 March exception depends on extrapolating the fitted humidity response. At the 36–67% humidities actually sampled in the instrument, all 136 matched minutes implied warming in the green calculation.

On 28 March the daily tower ratio exceeded the green crossover by 0.0075 in albedo (0.8647 − 0.8572) before rounding the table entries. The warming estimate assumes we can use the broadband ratio as a stand-in for green reflectance at 85% humidity. Snow absorbs more strongly in parts of the near infrared than in green light.

The ten-minute test below asks how much energy the aerosol redirects across the whole solar spectrum. It uses a nearby balloon’s humidity profile and the ten-minute tower albedo (0.858). Comparing 0.858 with the daily green threshold would miss both the wavelength dependence and the change in humidity. [How to recover the green threshold](methods.md#nine-march-days-reproduced-the-published-cooling-sign)

## Matching the light at the snow left a 0.31–0.48 W m⁻² difference at the top of the atmosphere

On 28 March the direct beam held steady for ten minutes while the Sun stood about 22° above the horizon. We used a nearby balloon sounding to estimate how much water the aerosol took up in the lowest kilometre. We then adjusted the amount of aerosol to match the measured direct beam and the brightness of the satellite snow model to match the tower’s reflected fraction of 0.858 during that window.

To isolate direction, we gave a second surface the same reflected fraction at every wavelength under the aerosol layer. This surface had equal brightness in every viewing direction, the **isotropic** case. The **angular** surface could be brighter from one direction than another. We then removed the aerosol from each column while keeping its surface fixed. The difference in net downward sunlight at the top of the atmosphere, with aerosol minus without, measures the aerosol effect. Negative means cooling.

The two models agreed closely on the diffuse sunlight reaching the tower. They differed on how much sunlight escaped to space. Compare the final two columns below. The two rows test how the satellite model behaves for rays close to the horizon, where its reflection estimates become unreliable.

| Limit on reflection angles | Diffuse sunlight at tower, isotropic / angular | Isotropic aerosol effect | Angular aerosol effect |
| --- | ---: | ---: | ---: |
| 78° from vertical | 135.1 / 136.2 | −0.465 | +0.016 |
| 85° from vertical | 135.1 / 136.6 | −0.471 | −0.163 |

*All fluxes are in W m⁻². The tower measured 137.7 W m⁻² of diffuse sunlight from 22:42 to 22:51 UTC. The diffuse fraction helped select this window. We withheld the absolute diffuse flux from the fit. These are two model assumptions, not confidence limits.*

Aerosol redirects some of the beam into diffuse light. That changes the directions from which light reaches the snow. The snow then redistributes the returning light among paths of different lengths through the aerosol. A tower measures the combined reflected flux and loses that directional information. The [surface reflection equations](../../../theory/optics/surface-and-sensor.md#flux-and-directional-reflectance) explain why the same albedo can hide this difference.

## An aircraft saw snow and ice brighten by 20% in oblique red views

The strongest evidence for including direction came from four low-altitude circles on a single [NASA flight](https://doi.org/10.5067/SQSWDF366LDY). The aircraft viewed snow and ice near Elson Lagoon on 6 April 2008 UTC, five years earlier and 11–14 km from the tower. The Sun was at a similar angle. We compared each viewing band with the view almost straight down, averaging over compass directions.

At 677 nm the aircraft measured a 19.8% increase at 65–75° from vertical. The two angular models predicted 21.9–22.4%. An isotropic surface gives no increase. The right panel shows the limit of that agreement. At 1,032 nm, the measured increase reached 39%, while the models gave about 26%.

![Aircraft brightness increases with viewing angle at all three wavelengths. The models follow the red increase most closely and underestimate the increase at 1,032 nm.](../../../../website/results/titos-snow/figure-6-1.png)

*Points show four-circle means and bars span those circles. The two angular curves nearly coincide. The aircraft measured light through about 200 m of atmosphere near vertical. The curves describe the snow surface under a direct beam.*

The red agreement is sensitive to how light arrives and how we average it. Assigning 35% of the incident light to a diffuse sky lowered the predicted increase to about 17%. Using the median brightness in each viewing band reduced the observed increase to 11%. Both checks retained the brightening. The flight supports its direction more strongly than its precise size. [Aircraft observations and satellite quality checks](observations.md#the-aircraft-sampled-angles-the-satellites-could-not-resolve)

## Nearby snow and a different measurement of sunlight changed the cooling estimate

The station’s satellite cell gave the largest reduction in modeled cooling among four cells with complete spectral data. Averaging their reflection coefficients first gave a reduction of just **0.12–0.22 W m⁻²**. One nearby cell gave almost no change. The right panel compares the same tower brightness at the same solar angle. The left shows why the assumed reflection law matters increasingly as the Sun approaches the horizon.

![At 82 degrees solar zenith the two angular models disagree on warming versus cooling. At the reference angle the station cell has a larger shift toward warming than any of the three neighboring cells.](../../../../website/results/titos-snow/figure-6-2.png)

*These calculations use the standard spectral grid. The isotropic curves retain the station spectrum matched at 68°. The label “South\*” denotes the next grid row south and one column west. The mean includes only the four complete cells. [Footprints and numerical resolution](methods.md#four-of-nine-satellite-cells-had-complete-spectra)*

The surface choice also changed the nine daily comparisons. We held the aerosol loading fixed across dates and moved the Sun through each day. With snow adjusted to the tower, the isotropic case cooled on eight of nine dates and the angular case on four. With the darker satellite surface left unadjusted, they cooled on nine and eight dates respectively. These daily scenarios used a common loading and the 78° limit. Only the ten-minute calculations above fitted the direct beam.

The towers also gave us a way to challenge the model. We predicted the change in reflected fraction as the Sun moved between two zenith bands, 67–70° and 74–77°. On five April dates, the angular model fit the Barrow measurements better on four days when we used the global sunlight sensor. When we added the separately measured diffuse light and horizontal component of the direct beam, the isotropic model won four days. A second tower split its four dates evenly using that sum. [Why the incoming-light measurement changed the ranking](observations.md)

That choice also affected the original March window. Using the component sum to set snow brightness gave 0.03–0.19 W m⁻² of cooling in the two angular models at standard resolution. And on 21 March, matching the beam and snow brightness still left the model about 46 W m⁻² short of the observed diffuse sunlight. The March 28 result describes a particular sunlit interval. It cannot establish warming over the season.

## A measurement over the same patch of snow could narrow the cooling estimate

For a model of sunlight over bright snow, the aircraft observations give a reason to retain angular reflection. For estimating the aerosol effect at a particular tower, matching the tower’s albedo alone leaves too many paths for the light to take.

The next test would measure red and near-infrared brightness from overhead and oblique views of the snow directly beneath the tower, alongside direct and diffuse irradiance and independent aerosol optical depth. As the Sun moves from 68° to 77° from vertical, those observations would test whether the local snow sends as much light along oblique paths as the satellite model predicts. A substantially weaker response would favor continued cooling in the March calculation.

[Study inputs, calculations and replay instructions](methods.md) · [Aircraft and tower evidence](observations.md)
