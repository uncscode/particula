# How droplet area sets the Π Chamber extinction reference

Yeom et al. measured how much light returned to the lidar at each height. To infer extinction, the amount of light removed from the beam per metre, they used the counter to set the scale at one height. In the polluted background, assigning one area to every droplet gave a reference of 0.220 m⁻¹. Summing droplet area by size gave 0.106 m⁻¹ with the same optical efficiency. That difference is why the main study compares the chamber models with the measured returns in Figure 2a. [Main lidar comparison](index.md#why-does-the-polluted-lidar-return-weaken) · [Yeom et al., Fig. 2](https://doi.org/10.1029/2026GL123212)

## Reconstructing the counter reference at 0.65 m

Supporting Text S1 assigns every counted particle the area of a droplet at the effective radius and uses an extinction efficiency near two, cited at 532 nm. We repeated that approximation, then summed the area of each measured size bin. Finally we allowed the optical efficiency to vary with size at the chamber laser’s wavelength of 515 nm.

| Extinction at the counter (m⁻¹) | Fig. 2b reference | Effective radius, efficiency 2 | Per-bin area, efficiency 2 | Per-bin Mie optics, 515 nm |
| --- | ---: | ---: | ---: | ---: |
| Clean background | 0.0477 | 0.0481 | 0.0289 | 0.0305 |
| Clean entrained | 0.0370 | 0.0373 | 0.0208 | 0.0221 |
| Polluted background | 0.2195 | 0.2200 | 0.1059 | 0.1146 |
| Polluted entrained | 0.1831 | 0.1873 | 0.0828 | 0.0905 |

Allowing the optical efficiency to vary with size changed the polluted background estimate from 0.106 to 0.115 m⁻¹. The larger difference comes from how the droplet area is calculated. All three calculations still give lower extinction under dry-air injection. The ratio of extinction to backscatter from the four counter spectra ranges from 19.17 to 19.26 sr, close to the authors’ assumed 19.2 sr. [Calculation and figure references](https://github.com/uncscode/particula/blob/main/studies/pi-chamber-flow/results/extinction_anchor.csv)

The supplement checks the retrieval against a synthetic column with a known reference extinction. That test establishes that the inversion can recover its input profile. An independent extinction measurement in the chamber would help distinguish the absolute scales. The WELAS inlet was offset from the central beam by an unreported distance, so the counter and lidar may also have sampled different populations at the reference height. [Supporting Text S1 and Figs. S1–S2](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026GL123212#support-information-section) · [Instrument positions and retrieval](https://github.com/uncscode/particula/blob/main/studies/pi-chamber-flow/measurement-locations.md)
