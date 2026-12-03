# One more carbon reverses the cloud activation trend in coated sulfate

![Four-size mean κ at 70% organic volume on ammonium sulfate falls from 0.46 for C2 to 0.24 for C7 and rises to 0.28 for C8. C2 and C7 entered the AIOMFAC inventory fit. Both AIOMFAC and the published mixing rule predict a further decline for the withheld C8 mixture.](../../../images/xiong-coated-salt/toc.svg)

Lengthening a sulfonate coating from two carbons to seven made sulfate particles harder to activate as cloud droplets. Adding an eighth carbon recovered some of that lost activity. In our reanalysis of Xiong et al.’s measurements, an activity-coefficient model improved predictions across mixtures but missed this reversal, as did the published mixing rule. In an idealized cloud parcel, that difference changed whether replacing C7 with C8 increased or decreased the droplet count.

## Introduction

An organic coating can act in two places as a salt particle takes up water. At the surface, it can lower the tension of a growing droplet, making activation easier. Around a salt-rich core, it can also limit how much salt participates in water uptake. Xiong et al. (2025) asked which effect governs cloud droplet activation in mixtures of inorganic salts and sulfur-containing organics. They measured activation for particles containing ammonium sulfate or sodium chloride (NaCl) and examined the phase state, morphology and surface tension of particles above 99.5% relative humidity. A volume-weighted mixing rule worked well for organics with four or fewer carbons. For seven- and eight-carbon organics, it overpredicted activation-derived hygroscopicity (κ) by an average of 17% on sulfate and 35% on NaCl. The authors attributed the discrepancy to an organic-rich shell that limited water uptake even as surface tension fell. [Xiong et al., original study](https://doi.org/10.1029/2024JD041920)

The authors’ workbook lets us ask a narrower question. At the same dry size, higher κ means a particle can activate at lower supersaturation. On ammonium sulfate at 70% organic dry volume, mean κ was 0.46 ± 0.05 for sodium ethanesulfonate (C2), 0.24 ± 0.02 for sodium heptanesulfonate (C7) and 0.28 ± 0.01 for sodium octanesulfonate (C8). Those spreads summarize measurements pooled over four nominal dry diameters (40, 60, 80 and 100 nm). Can a model explain the drop from C2 to C7 and predict the rise at C8 when the salt and coating fraction stay fixed? [Xiong et al., activation data](https://doi.org/10.5281/zenodo.13922548)

We first test whether fitting the interaction between water and the C7 chain improves predictions for C2. We then fit the amounts of organic material and salt participating in water uptake using C2 and C7, reserving all six mixed-C8 activation means for comparison with the published mixing rule. Independent observations of phase separation during drying and surface tension near saturation constrain two possible explanations for the C8 rebound. Finally, we use identical rising parcels to ask how the choice of κ changes droplet number and cloud optical depth.

## C2 tests whether a C7 activity correction transfers

We used AIOMFAC to calculate the water activity of the dissolved compounds, representing the longer sulfonates by adding methylene groups to methanesulfonate. Fitting the water–alkyl interaction to the C7 mean at 70% organic volume on sulfate moved predicted κ from 0.332 to the measured 0.240. With that interaction frozen, C2 moved only from 0.419 to 0.416. Across the six C2 mixtures excluded from this calibration, mean absolute κ error edged up from 0.0681 to 0.0700. The C7 fit offered little help with the shorter molecule.

![Residuals after fitting the C7 water–alkyl interaction and carrying it to six C2 mixtures on both salts](../../../images/xiong-coated-salt/native-transfer.png)

*Figure 1. Triangles show the fit to the single C7 sulfate mean at 70% organic volume. Diamonds show a separate fit to all six C7 means. Both fits exclude every C2 point. The vertical axes have independent scales. The shaded band spans ±1 reported standard deviation about each measured mean.*

Fitting both compounds exposed a larger uncertainty in the particle inventory. When each coating fraction was withheld in turn, fitting a separate interaction coefficient to each compound gave mean absolute κ error of 0.100. Fitting effective organic inventories and a common accessible salt fraction reduced that error to 0.022. A common dry-diameter correction gave the same error. Even these fits overpredicted pure C2. [C2 inventory, dry size and pure-compound tests](c2-inventory.md)

## Both models predict a further decline at C8

At a fixed dry size, a higher κ means that less supersaturation is needed for activation. The authors’ volume-weighted mixing rule gave κ of 0.43, 0.34 and 0.29 for C2, C7 and C8 at 70% organic volume on sulfate. The C8 value came within 0.01 of the measured mean, yet the rule missed the rise from C7. AIOMFAC with the phase interaction fitted below predicted 0.458, 0.244 and 0.224. C2 and C7 activation entered the inventory calibration. The six C8 mixture means were held out. Five of the six matched host and coating fractions showed a rise in the measured mean from C7 to C8. The exception was the salt-rich sulfate mixture. [Source activation data](https://doi.org/10.5281/zenodo.13922548)

![Activation-derived κ for C2, C7 and C8 at 70% organic volume on sulfate and the six matched differences between measured C8 and C7 means](../../../images/xiong-coated-salt/activation.png)

*Figure 2. Left, each observed mean summarizes measurements at 40, 60, 80 and 100 nm, with the authors’ standard deviation. Right, each point compares chain means at one salt and organic fraction. The workbook provides neither individual size thresholds nor the covariance needed to assign error bars to those differences.*

## Seeing two liquids tests the chemistry during drying

In a separate microscopy experiment, two liquid phases became visible as roughly micrometre-sized C8–ammonium sulfate particles containing 70% organic volume dried through 62.2 ± 2.6% relative humidity (RH). We fitted an organic–salt interaction to the separation. A constant interaction reached the chosen free-energy threshold at the measured humidity but favored separation on the wetter side. Four of nine concentration-dependent variants recovered the observed drying direction there. All four missed the corresponding tests at 50% and 90% organic volume. C8 activation κ remained near 0.224. A transition in a concentrated drying particle did not determine how a much smaller particle activated while taking up water. [Xiong et al., microscopy and Figure 6](https://acp.copernicus.org/articles/23/8979/2023/) · [Humidity and phase diagnostics](phase-and-interface.md)

![Observed separation humidities at three organic fractions and calculated changes in the energetic advantage of separation around the sulfate observation at 70% organic volume](../../../images/xiong-coated-salt/separation.png)

*Figure 3. The left panel shows visible separation during drying. The compound assignments follow the published figure, which reverses two labels in the archived worksheet. The authors saw no separation at the two lower NaCl fractions. On the right, follow humidity from wet to dry. The dotted line marks the free-energy threshold chosen to represent visibility.*

## How much of the C8 rebound can the wet surface explain?

Surface adsorption can help a droplet activate by lowering its tension, but an adsorbed molecule is also unavailable to draw water into the bulk. Xiong et al. measured near-saturation tensions of 37.0 ± 0.1 mN/m for pure C7 and 36.5 ± 1.0 mN/m for pure C8. Our Gibbs adsorption model, calibrated in phosphate buffer with free monomer capped at the buffer’s critical micelle concentration, could reach only 45.0 and 42.8 mN/m, respectively. A cooperative adsorption fit constrained by the wet-particle tensions and pure-C8 activation recovered a small positive contrast on sulfate. The illustrated fit gave +0.002 in κ. The largest rise in the tested smooth surface models was +0.011, against +0.040 observed. [Interface calibration and transfer](phase-and-interface.md)

![Pure C7 and C8 surface tensions and the lower limits of the phosphate-calibrated model, beside the activation contrasts predicted by two surface models](../../../images/xiong-coated-salt/interface.png)

*Figure 4. The left-hand triangles mark the lowest tension attainable under the buffer-calibrated model. On the right, lines connect predictions for two distinct compounds. The cooperative fit used pure C8. All six mixed-C8 activation means remained outside the calibration.*

Across those six mixtures, mean absolute κ error fell from 0.052 for a fitted additive reference to 0.039 for AIOMFAC and 0.035 with association and Gibbs adsorption. All three models had the same freedom to adjust inventories using C2 and C7. Across 512 paired perturbations of the measured means, the middle 90% of the C8 error reduction from adding association and adsorption spanned 0.002–0.008. When a C2/C7 coating fraction was withheld, the error change ranged from −0.010 to +0.007. The remaining question is whether the organic-rich surface persists during rehumidification and changes how much salt dissolves before activation. [Calibration boundaries and the next test](phase-and-interface.md)

## The rebound changes how many cloud droplets share the water

We carried the measured κ means into separate idealized 100 m ascents. Each started with 600 particles/cm³, a median dry diameter of 75 nm and an updraft of 0.50 m/s. With every particle coated at 70% organic dry volume and each compound’s mean κ applied at every size, particles as small as about 76 nm activated for C2, 87 nm for C7 and 84 nm for C8. Relative to C7, that produced 75 more droplets/cm³ for C2 and 17 more for C8. With similar liquid water paths, the extra droplets were smaller and the simulated layer was optically thicker. [Parcel assumptions, radii and optical depths](cloud-response.md)

![Simulated droplet numbers at three coating fractions, effective radii through ascent, and changes in optical depth as the coated fraction of the population varies](../../../images/xiong-coated-salt/cloud-impact.png)

*Figure 5. Left, all particles carry the indicated sulfonate on sulfate. Center, modeled effective radii during ascent at 70% organic dry volume. Right, the coated share of the population varies and the remaining particles have κ = 0.30. Counts use the activation threshold. Effective radius and 550 nm optical depth include droplets with wet radii of at least 1 µm. The bars at 20% coated span three grid resolutions.*

With all particles coated, changing from C7 to C8 raised optical depth by 0.075 (2.5%) using the measured means. Using the published mixing-rule κ values in our parcel gave a decrease of 0.078. With one particle in five coated, the measured-mean increase was only 0.014–0.028 across numerical refinements. Relating this sign reversal to a real cloud requires the abundance of these coatings on particles near the activation cutoff. [Cloud sensitivity and abundance](cloud-response.md) · [Data, simulation source and reproduction](reproducibility.md)

## Conclusion

A model can improve the average activation prediction and still get the effect of one more carbon backwards. Fitting the water–chain interaction to C7 scarcely changed the C2 prediction. Fitting both compounds with AIOMFAC reduced the average error across the six withheld C8 mixtures, yet on 70%-organic sulfate the measured κ rose by 0.040 from C7 to C8 while the phase-calibrated model predicted a fall of 0.020. Even the surface models that recovered the direction produced at most a 0.011 rise. The drying and surface measurements support a role for the coating but leave open how it changes as the particle takes up water. In the fully coated parcel, the discrepancy was large enough to reverse the predicted change in droplet number.

A retrospective test can use the existing measurements. Follow the particle from drying through rehumidification, conserving salt and organic material while tracking surface coverage and dissolved salt. Fit the drying response at 50% and 90% organic volume on sulfate, then freeze the parameters. A model in which the shell persists and limits salt dissolution would gain support if it predicted the drying direction at 70% and recovered the observed C7 and C8 means in the right order. The six C8 mixtures and the C2 and salt-rich controls then test whether that explanation transfers. [Forecast design and calibration boundaries](phase-and-interface.md)
