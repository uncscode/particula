---
description: Nitric acid export, ammonia uptake and a possible change in the glycine pool can give similar Raman ratios. Early rate fits and late process fits constrain different parts of the explanation.
---

# Which reaction pathways can account for the glycine response?

Releasing nitric acid or taking up ammonia can both draw protons from glycine in an acidic droplet. They leave different inventories behind. Nitric acid export also removes nitrate. Ammonia uptake adds ammonium. The starting nitrate inventory determines how much of the measured shift in protonation an acid-export pathway can explain. [Droplet measurements](https://doi.org/10.1039/D2SC06994F) · [Starting-inventory reconstruction](inventory.md)

## Fitting early rates and checking the later spectra

We compared two effective nitric acid loss laws. One is first order in the remaining nitrate and the other uses the product of hydrogen and nitrate activities. The optional base pathway captures ammonia as ammonium. Glycinium and bisulfate redistribute protons at equilibrium as those reservoirs change. At an assumed 298.15 K and 80% relative humidity, AIOMFAC supplies activities for water and the inorganic ions. The available parameterization lacks interactions for both glycine forms in this mixture. The central calculation uses ammonium’s activity coefficient for glycinium and a unit coefficient for the neutral zwitterion. The model counts ammonia captured from the gas separately from the ammonium used to represent glycinium activity. [AIOMFAC parameterization](https://acp.copernicus.org/articles/11/9155/2011/)

The rate fits start with the first simultaneous four-band observation at 4.8 minutes, use the next nine timestamps before 40 minutes and continue forward to 15 later observations. The early nitrate channel gives a first-order loss coefficient of 1.34 × 10⁻⁴ s⁻¹, close to the authors’ five-experiment average of (1.3 ± 0.4) × 10⁻⁴ s⁻¹. The glycine response distinguishes fits that agree on this nitrate timescale. At the feed inventory, activity-driven acid export alone gives a median late glycine-ratio error of 196%. Adding base uptake with first-order nitrate loss reduces that error to 3.8%, with 0.290 mol ammonia captured per initial mole of glycine by 73 minutes. Starting at the higher calibration-derived nitrate inventory allows acid export alone to reach a 4.4% late glycine-ratio error.

![Nitrate, sulfate and protonated-to-zwitterionic glycine signal ratios in the observed droplet and three simulated chemical histories.](../../../images/angle-glycine/chem-reaction-trajectories.webp)

*Figure 1. Each ratio is normalized to its first matched Figure 4b observation. The shaded interval contains the later observations excluded from the fit. All three histories give a relatively flat sulfate-to-glycine signal and miss the timing or size of its excursion.*

A separate glycine–sulfate droplet tests how well the fitted base exposure transfers. After 113 minutes its measured glycinium-to-zwitterion ratio remained at 72% of its initial value. The feed-stock base law transferred at the same initial uptake per glycine predicts 20%. This control weighs against a common ammonia exposure across the two runs. Its sulfate content differs, and the study did not measure gas-phase ammonia. [Nitrate-free control, Figure 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC10266444/)

## What must change between 64 and 82 minutes?

The last two averaged spectra constrain the optical geometry from narrow resonance positions in the chemical record itself. The measured nitrate-to-sulfate ratio fell 8.0%. The central optical calculation gives an 8.1% decline at fixed ion inventories. The sulfate-to-total-glycine signal nevertheless rose 10.0%, while glycinium relative to zwitterion fell 32.3%. Only 0.16–0.30% more sulfate dianion could form by dissociating all remaining bisulfate in the two starting baths. These observations motivate a test of the glycine response or a change in its chemical form. [Optical prediction and band extraction](optics.md)

We fitted net process amounts over those 18 minutes to three ratios sharing glycine bands. The fourth ratio, 1740/878 cm⁻¹, compares two bands from the same glycinium ion and checks the result after fitting. The table gives amounts per mole of initial glycine. Its final column is the largest relative error across the four measured fold changes. Both times come from the same droplet, so these fits cannot identify a rate law.

| Central optical geometry and fitted pathway | Ammonium gain | Nitric acid export | Other required change | Largest error |
| --- | ---: | ---: | --- | ---: |
| Feed inventory, ammonia uptake | 0.132 | 0 | Fixed molecular response | 19.1% |
| Feed inventory, ammonia uptake and altered band response | 0.123 | 0 | Glycine response falls 19.4% | 0.2% |
| Feed inventory, ammonia uptake and condensation | 0.112 | 0 | 0.097 mol diglycine forms | 0.2% |
| Higher nitrate inventory, acid export and condensation | 0 | 0.107 | 0.129 mol diglycine forms | 7.8% |

![Changes in four Raman ratios beside the fitted ammonium gain, nitrate export and diglycine formation for three alternative processes.](../../../images/angle-glycine/chem-process-comparison.webp)

*Figure 2. Two feed-stock fits nearly coincide in signal space. On a chemical basis, one retains free glycine and weakens its molecular response. The other converts two monomers per molecule of diglycine and predicts a product pool of 0.097 mol per mole of initial glycine. The spectra alone do not identify that pool.*

The two feed-inventory fits with 0.2% error leave nearly the same signal for different reasons. Start with one mole of free glycine. In the weaker-response fit the whole mole remains, with 0.806 times the original Raman response per molecule. In the condensation fit, forming 0.097 mol of diglycine consumes 0.194 mol of glycine and leaves 0.806 mol of free monomer. If the product contributes no signal in these bands, either change removes about a fifth of the monomer signal before accounting for protonation and optics.

The condensation calculation allows both monomer and glycylglycine, or diglycine, to carry a proton. It uses a product carboxyl pKₐ of 3.14 and initially assumes negligible product intensity in the fitted peaks. If a diglycine terminal group contributes half the analogous glycine intensity, the feed-stock fit needs 26% monomer conversion. If it contributes equally, the required conversion rises to 39%. Independent Raman standards therefore matter as much as the closeness of the fitted ratios. At an alternative optical geometry, ammonia uptake alone comes within 8.9% of all four folds while predicting only a 0.8% sulfate-to-glycine rise. The chemistry comparison leaves several feasible explanations for the late observations. [Diglycine protonation measurement](https://doi.org/10.1021/ja01580a013) · [Raman tests of a gas switch and peptide visibility](raman-tests.md) · [Study overview](index.md) · [Data and calculation sources](resources.md)
