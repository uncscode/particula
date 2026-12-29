# Three tests using the existing Raman bands

Would reducing the supply of gas-phase ammonia change the Raman signal of a trapped droplet? In simulations where ammonia uptake drives the change in glycine protonation, switching the carrier gas reduced the predicted late decline of the 878/898 cm⁻¹ ratio from 32.3% to 7.5–10.2%. Models driven by nitric acid export gave the same trajectory in both arms when the switch left acid exchange unchanged. Two optical tests qualify how such a result could be interpreted. A passing resonance can imitate a treatment effect. A real diglycine signal can also be difficult to recognize in the measured backgrounds. All three tests here are simulations of possible measurements. [Fitted chemical pathways](process-fits.md) · [Original experimental setup](https://pmc.ncbi.nlm.nih.gov/articles/PMC10266444/)

## Switch the gas and compare matched droplets

Starting from the fitted 64-minute state, we compared 18 further minutes on bypass with a switch to cleaner nitrogen. In this example the upstream scrubber removes 90% of the ammonia, one quarter of the original gas concentration comes from downstream of the scrubber, and gas at the droplet takes three minutes to respond on an exponential time scale. Even after complete flushing, the ammonia concentration at the droplet would stay at 32.5% of the bypass value. The downstream source still supplies 25%, and a tenth of the upstream 75% gets through.

The droplet starts the switch at the full bypass concentration. After $t$ minutes the fraction remaining is $0.325 + 0.675\exp(-t/3)$. Averaging over the 18 minutes gives $0.325 + 0.675(3/18)(1-\exp(-6))$, or 43.7% of the bypass exposure. These gas-delivery parameters are design assumptions. The original experiment reported a flow of 30 sccm.

For the same integrated exposure, the two uptake laws give slightly different Raman signals. Compare each switched droplet with its own bypass prediction.

| Fitted explanation | Change in 878/898 on bypass | Change after simulated switch |
| --- | ---: | ---: |
| Ammonia uptake and weaker glycine bands | −32.3% | −10.2% to −8.3% |
| Ammonia uptake and diglycine formation | −32.3% | −9.3% to −7.5% |
| Acid export with weaker glycine bands or diglycine formation | −30.9% to −30.5% | Same as bypass for each fit |

The central ammonia models predict a switch-minus-bypass contrast of 22–25 percentage points across two uptake laws. That contrast assumes the same endpoint optics in both arms and fixed acid export, peptide formation and intrinsic Raman response within each fitted scenario. The experiment would need to verify the change in ammonia delivery after humidification.

![Switch-minus-bypass glycine-ratio change as a function of flushing time and of the difference in endpoint radius.](../../../images/angle-glycine/opt-switch.webp)

*Figure 1. A longer flush reduces the expected treatment contrast. At a narrow resonance even a small difference in endpoint radius can reverse the apparent signal.*

A bypass-to-bypass switch is an important control. At fixed chemistry and central damping, changing only the endpoint radius by up to 0.5 nm gave apparent treatment contrasts as large as 10.6 percentage points. At the sharpest damping, a mismatch of just 0.25 nm gave 29.8 points even with nitrate/sulfate and 1740/878 matching between arms within 2%. Measuring the range of sham contrasts across independent droplets, while keeping flow and humidity matched and tracking resonance positions and widths, would show what size of treatment effect the apparatus can resolve.

## Observe a resonance crossing at fixed chemistry

The public archive includes five averaged full chemistry spectra from the droplet. To test the proposed frame-by-frame analysis, we generated 181 one-second spectra on a prescribed three-minute radius and index trajectory. In one calculation we added narrow lines at their measured strengths to the 64-minute background and tracked their passage through the glycine bands. With molecular band strengths fixed, the fitted 878/898 ratio ranged from 14.8% below to 19.2% above its value without the added lines.

![Simulated one-second traces of glycine and ion ratios during a resonance crossing, with and without screening narrow peaks.](../../../images/angle-glycine/opt-crossing.webp)

*Figure 2. The upper panels add narrow emission lines to a measured spectrum. The lower panels calculate how the sphere changes the molecular emission itself. Both calculations hold the chemistry fixed.*

Keeping frames where the tracked lines cleared both glycine bands by at least 12 cm⁻¹ reduced the maximum additive bias to 2.8%, retaining 72 of 181 frames. A second calculation let the droplet amplify the molecular bands themselves. At the sharpest resonance setting, it produced a local decline of 33.2% before peak screening and up to 12.6% after screening. The 12 cm⁻¹ clearance is specific to the simulated trajectory. Retaining individual spectra would allow a comparison of the same band on both sides of an observed crossing. [Same-droplet optical comparison](optics.md)

## Would the fitted peptide inventory be visible?

We simulated replacing 20 of every 100 free glycine molecules by ten diglycine molecules. The calculation used the measured aqueous glycine and diglycine traces from the supplement to Logozzo and colleagues, normalized the two reference shapes separately, and added their mixture-minus-monomer difference to the archived 82-minute spectrum. A detection statistic compared this perturbed spectrum with the 64-minute spectrum. The per-molecule Raman intensity of diglycine relative to glycine in the acidic salt mixture remains unknown. [Reference experiment](https://doi.org/10.1002/anie.202409788) · [Measured aqueous reference spectra](https://www.cambridge.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/6537d2ebc3693ca99304383d/original/supporting-information.pdf)

![Simulated mixture and monomer-loss spectra beside the recovery fraction as peptide peak strength and band alignment change.](../../../images/angle-glycine/opt-peptide.webp)

*Figure 3. The response multiplier is the assumed ratio of the two per-molecule peak maxima in the 1180–1490 cm⁻¹ window. Each recovery point uses noise realizations on the same pair of measured backgrounds.*

After masking narrow resonances, the 20% conversion crossed the decision threshold in 62 of 320 simulated noise draws at equal per-molecule response with aligned peaks. A 25% stronger peptide response raised this to 320 of 320. With zero added signal, this pair stayed below threshold in all 320 draws. Another pair of background spectra crossed the threshold even with zero added signal. The original droplet’s peptide inventory is unknown. A bulk Raman standard containing authentic glycine and diglycine at the relevant acidity and salt concentrations would measure the relative peak response and position shifts that govern recovery.

The gas switch offers the stronger test of ammonia uptake. A reproducibly smaller late glycine-ratio decline in scrubbed gas, beyond the measured sham range and with comparable resonance evolution, would support a role for a gas-borne base. Peptide identification would still depend on a calibrated spectral signature. [Study overview](index.md)
