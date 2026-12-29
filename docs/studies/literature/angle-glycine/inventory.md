---
description: Raman spectra show a rise in pH, but the feed solution contains too little nitrate to explain it by nitric acid loss alone. A drying calculation tests whether the droplet could have acquired a different starting composition.
---

# Does the trapped droplet contain enough nitrate to explain the pH rise?

Each nitric acid molecule that leaves a droplet takes one nitrate ion and one proton equivalent with it. Angle and Grassian measured nitrate depletion while the Raman spectrum of glycine shifted toward its less protonated form. If the trapped droplet inherited its feed composition, the nitrate loss supplies only **2.8% of the proton equivalents** required by an ideal acid–base calculation. The authors’ calibration spectra admit a substantially larger starting nitrate inventory, but estimating it requires the bands to respond similarly in different salt mixtures. [Original paper, Figures 2 and 4](https://doi.org/10.1039/D2SC06994F)

## Reconstructing the chemical record

The feed contained 2 mol glycine and 0.1 mol sodium nitrate per kilogram of water, acidified with sulfuric acid. The authors trapped a droplet in a 532 nm laser and followed it for 82 minutes at nominally 80% relative humidity. Peaks near 878 and 898 cm⁻¹ report the protonated and zwitterionic forms of glycine. Peaks near 980 and 1050 cm⁻¹ report sulfate dianion and nitrate. The authors reported a pH rise from 1.8 to 2.4 and a 33% drop in nitrate intensity. [Experiment and calibration](https://pmc.ncbi.nlm.nih.gov/articles/PMC10266444/)

The two panels of Figure 4 supply different views of that same droplet. In Figure 4b the authors excluded individual band measurements when narrow optical resonances interfered. Matching the remaining timestamps gives 28 glycine peak pairs, 25 of which also have nitrate and sulfate peaks. Applying the published calibration to the glycine pairs and grouping the results into 10-minute windows gives a rise from pH 1.89 to 2.51. Independently fitting the five averaged spectra in Figure 4a gives pH 1.80 to 2.48. These records share the droplet and calibration, and their first and last observations occur at different times. [Supporting information and embedded workbook](https://www.rsc.org/suppdata/d2/sc/d2sc06994f/d2sc06994f1.pdf)

![Comparison of the inferred pH with the feed-inventory limit, a prediction of the late glycinium signal under two nitrate assumptions, and nitrate inventories consistent with the calibration.](../../../images/angle-glycine/chem-proton-inventory.webp)

*Figure 1. The first panel compares the measured glycine response with the pH attainable by exhausting the feed nitrate. The middle panel uses nitrate, sulfate and zwitterion to predict the later glycinium band. The final panel compares conditional nitrate estimates obtained by varying standards and peak heights. All three panels draw on measurements of the same droplet.*

## Counting the protons that nitrate could remove

The reference calculation tracks free hydrogen ion and both the glycine and sulfate acid–base pairs, using ideal pK values of 2.35 for glycinium and 1.99 for bisulfate. At the feed nitrate-to-glycine mole ratio of 0.050, the observed decline in nitrate corresponds to an export of 0.0283 mol acid equivalents per kilogram of initial feed water. The inferred pH change would release 0.669 mol from glycine, 0.340 mol from bisulfate and 0.010 mol from free hydrogen ion on the same basis. Together these terms give a demand of 1.019 mol of proton equivalents per kilogram of initial water.

If all the observed decline came from nitric acid loss, it would consume about 28% of the feed nitrate (0.0283 out of 0.100 mol), yet cover only 2.8% of the proton demand (0.0283 out of 1.019 mol). Even exporting all 0.100 mol as nitric acid would cover just 9.8% of that demand and raise the calculated pH only to 1.95. Because pH is logarithmic, these fractions of the acid budget cannot be applied directly to the pH rise.

The paper’s glycine standards and neutral nitrate–sulfate control allow a second estimate. Transferring their relative Raman responses to the 1.3-minute spectrum gives **1.06 mol nitrate per mol glycine**, about 21 times the feed ratio. With this calibration, allowing each peak height to vary by 10% admits charge-balanced paths starting at 0.87–1.16 mol/mol across the five averaged spectra. Using only the most acidic standard shifts that range to 0.50–0.59. Independent composition measurements would be needed to establish enrichment at capture. The relative response of different bands within the same shrinking droplet adds another uncertainty. [Optical test on the same droplet](optics.md)

## What could happen between nebulization and trapping?

A larger droplet can concentrate both solutes within a second. In a scenario beginning at the reported bulk pH, a 5.25 µm radius droplet approaches a 3.5 µm trapped radius at 80% relative humidity. It completes 95% of its modeled water adjustment in 0.42 s. Nitrate and glycine each concentrate 5.4-fold per kilogram of water. Their molar ratio remains 0.050 during water-only drying.

![Water-driven radius adjustment in the first second and subsequent nitrate-to-glycine trajectories under three assumed gas-phase nitric acid concentrations.](../../../images/angle-glycine/chem-parent-drying.webp)

*Figure 2. The model exchanges water and nitric acid with specified gas reservoirs and re-equilibrates the well-mixed liquid. The parent radius was selected to give a 3.5 µm endpoint. Elapsed time begins at first gas exposure in the calculation. The experiment did not measure the time from droplet generation to capture.*

Gas exchange changes the ratio more slowly. With imposed nitric acid concentrations of 0, 1 and 10 ppbv, the model gives 0.045, 0.0505 and 0.0975 nitrate per glycine after 288 s. The experiment measured neither parent radius nor nitric acid exposure for this droplet. Alternatively, raising the ratio from 0.050 to 1.064 by removing only glycine would require at least 95.3% glycine loss. Conserving sodium, nitrate and sulfur during that loss gives more than 99.8% of the remaining glycine protonated across four modeled matrices, compared with the optical estimate of 71.4%. These tests leave the starting inventory open and motivate fitting acid export and proton uptake separately. [Reaction paths and process fits](process-fits.md) · [Study overview](index.md) · [Data and calculation sources](resources.md)
